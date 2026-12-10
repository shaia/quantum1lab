/**
 * Pure model of the MeasurementSim figure (lessons 3.1, 3.2): everything testable that is not in the engine.
 * Physics comes only from `~/physics/linalg`: spin states `spinState`, the analyser σ·n̂ (`sigmaAlong`), the
 * eigen-decomposition `eigHermitian`, `expectation`, `uncertainty`, `apply`, `outer`.
 *
 * Postulates used (course conventions):
 *   Born rule      P(a) = ⟨ψ|P_a|ψ⟩, P_a the projector onto the eigenspace of the eigenvalue a.
 *   Collapse       |ψ⟩ → P_a|ψ⟩ / ‖P_a|ψ⟩‖ (for a degenerate a: the projection onto the whole eigenspace).
 *   Spin state     cos(θ/2)|+⟩ + e^{iφ} sin(θ/2)|−⟩ in the S_z basis, the +1 eigenvector of σ·n̂(θ, φ).
 * Spin observables are σ·n̂, eigenvalues ±1 (units of ħ/2). Outcomes are ordered by DESCENDING eigenvalue
 * (+1 first), so the "+" detector is index 0.
 *
 * Randomness: a seeded generator (mulberry32), so a figure and its e2e spec are reproducible.
 * Every run starts from the same prepared state ("identically prepared systems"); the figure never evolves one state
 * through several runs, except inside a chain, where each analyser measures what the previous one passed.
 *
 * Statistics: `mean` and `std` of the recorded eigenvalues are the running sample mean and the POPULATION standard
 * deviation (divide by N), the quantities that converge to ⟨Â⟩ and ΔA.
 */

import { cvec, cvecNorm2, type CVec } from '~/physics/complex';
import {
  apply,
  eigHermitian,
  expectation,
  fromRows,
  outer,
  scaleMatrix,
  sigmaAlong,
  spinState,
  uncertainty,
  add,
  type CMatrix,
} from '~/physics/linalg';
import { complex } from '~/physics/complex';
import { formatPhasor } from './core/phasor';

export type Mode = 'single' | 'sequence' | 'stats';
export const MODES: Mode[] = ['single', 'sequence', 'stats'];
export type System = 'spin' | 'three';
export type Obs3Id = 'diag' | 'degenerate' | 'offdiag';
export const OBS3: Obs3Id[] = ['diag', 'degenerate', 'offdiag'];
export const MAX_CHAIN = 3;
export const MAX_RUNS = 100000;

export const TAU = 2 * Math.PI;
export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
export const wrapPhi = (phi: number) => ((phi % TAU) + TAU) % TAU;
export const deg = (r: number) => (r * 180) / Math.PI;
export const rad = (d: number) => (d * Math.PI) / 180;

/** fixed decimals with a true minus sign */
export const fmt = (x: number, d = 3): string => {
  const s = Math.abs(x) < 0.5 * 10 ** -d ? (0).toFixed(d) : x.toFixed(d);
  return s.replace('-', '−');
};

// ------------------------------------------------------------------------------------------------- random

/** mulberry32: a small seeded generator, uniform in [0, 1) */
export function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ------------------------------------------------------------------------------------------- observables

export interface Observable {
  matrix: CMatrix;
  /** distinct eigenvalues, descending */
  values: number[];
  /** projector onto each eigenspace */
  projectors: CMatrix[];
  /** dimension of each eigenspace */
  ranks: number[];
}

/** Spectral decomposition A = Σ a P_a of a Hermitian matrix; eigenvalues closer than 1e-9 share a projector. */
export function observableFromMatrix(a: CMatrix): Observable {
  const e = eigHermitian(a);
  const n = a.rows;
  const order = Array.from({ length: n }, (_, i) => n - 1 - i);
  const values: number[] = [];
  const projectors: CMatrix[] = [];
  const ranks: number[] = [];
  for (const j of order) {
    const lam = e.values[j]!;
    const col = cvec(n);
    for (let i = 0; i < n; i++) {
      col.re[i] = e.vectors.re[i * n + j]!;
      col.im[i] = e.vectors.im[i * n + j]!;
    }
    const proj = outer(col, col);
    const last = values.length - 1;
    if (last >= 0 && Math.abs(values[last]! - lam) < 1e-9) {
      projectors[last] = add(projectors[last]!, proj);
      ranks[last] = ranks[last]! + 1;
    } else {
      values.push(lam);
      projectors.push(proj);
      ranks.push(1);
    }
  }
  return { matrix: a, values, projectors, ranks };
}

/** the spin analyser σ·n̂ */
export const spinObservable = (theta: number, phi: number): Observable => observableFromMatrix(sigmaAlong(theta, phi));

const S2 = Math.SQRT1_2;
/** the three-level presets: diag(1, 0, −1), the degenerate diag(1, 1, −1), and a non-diagonal one */
export function threeMatrix(id: Obs3Id): CMatrix {
  if (id === 'diag') return fromRows([[1, 0, 0], [0, 0, 0], [0, 0, -1]]);
  if (id === 'degenerate') return fromRows([[1, 0, 0], [0, 1, 0], [0, 0, -1]]);
  return fromRows([[0, S2, 0], [S2, 0, S2], [0, S2, 0]]);
}
export const threeObservable = (id: Obs3Id): Observable => observableFromMatrix(threeMatrix(id));

/** detector labels: the eigenvalue, with the dimension of its eigenspace when it is degenerate */
export function detectorLabels(obs: Observable): string[] {
  return obs.values.map((v, k) => {
    const s = Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v)) : fmt(v, 2);
    return `${s.replace('-', '−')}${obs.ranks[k]! > 1 ? ` (×${obs.ranks[k]})` : ''}`;
  });
}

// ---------------------------------------------------------------------------------------------- states

/** a three-level state from [[re, im] × 3], normalised; the zero vector becomes |1⟩ */
export function threeState(c: number[][]): CVec {
  const v = cvec(3);
  for (let k = 0; k < 3; k++) {
    v.re[k] = c[k]?.[0] ?? 0;
    v.im[k] = c[k]?.[1] ?? 0;
  }
  const n = Math.sqrt(cvecNorm2(v));
  if (n < 1e-12) {
    v.re[0] = 1;
    return v;
  }
  for (let k = 0; k < 3; k++) {
    v.re[k] = v.re[k]! / n;
    v.im[k] = v.im[k]! / n;
  }
  return v;
}
export const spinPrepared = spinState;

/** "|+⟩: 0.71 · |−⟩: 0.71, π/2" (modulus and phase of every component) */
export function stateText(psi: CVec, labels: string[]): string {
  return labels.map((l, k) => `|${l}⟩: ${formatPhasor(psi.re[k]!, psi.im[k]!)}`).join(' · ');
}
export const spinLabels = ['+', '−'];
export const threeLabels = ['1', '2', '3'];

// -------------------------------------------------------------------------------------- Born and collapse

/** P(a) = ⟨ψ|P_a|ψ⟩ for every eigenvalue a of the observable */
export function bornProbs(psi: CVec, obs: Observable): number[] {
  return obs.projectors.map((p) => Math.max(0, expectation(p, psi).re));
}

/** P_a|ψ⟩ / ‖P_a|ψ⟩‖ and the probability ‖P_a|ψ⟩‖²; the zero state when the outcome is impossible */
export function collapse(psi: CVec, proj: CMatrix): { state: CVec; prob: number } {
  const w = apply(proj, psi);
  const p = cvecNorm2(w);
  if (p < 1e-24) return { state: cvec(psi.re.length), prob: 0 };
  const s = 1 / Math.sqrt(p);
  for (let k = 0; k < w.re.length; k++) {
    w.re[k] = w.re[k]! * s;
    w.im[k] = w.im[k]! * s;
  }
  return { state: w, prob: p };
}

/** index of the outcome selected by u ∈ [0, 1) from the probabilities p (the last possible one absorbs rounding) */
export function pick(p: number[], u: number): number {
  let cum = 0;
  let lastPossible = 0;
  for (let k = 0; k < p.length; k++) {
    if (p[k]! > 1e-12) lastPossible = k;
    cum += p[k]!;
    if (u < cum) return k;
  }
  return lastPossible;
}

/** one measurement: the outcome index, the collapsed state and its Born probability */
export function measureOnce(psi: CVec, obs: Observable, u: number): { k: number; state: CVec; prob: number } {
  const k = pick(bornProbs(psi, obs), u);
  const c = collapse(psi, obs.projectors[k]!);
  return { k, state: c.state, prob: c.prob };
}

/** ⟨Â⟩ and ΔA of the observable in ψ */
export const expectOf = (psi: CVec, obs: Observable) => expectation(obs.matrix, psi).re;
export const uncertOf = (psi: CVec, obs: Observable) => uncertainty(obs.matrix, psi);

// ---------------------------------------------------------------------------------------------- chain

export interface Analyser {
  theta: number;
  phi: number;
  /** the channel that is kept: 0 = +n̂, 1 = −n̂ */
  keep: 0 | 1;
}

/** the projector of an analyser's kept channel, (1 ± σ·n̂)/2 */
export function keptProjector(a: Analyser): CMatrix {
  const sn = sigmaAlong(a.theta, a.phi);
  const id = fromRows([[1, 0], [0, 1]]);
  return scaleMatrix(add(id, scaleMatrix(sn, complex(a.keep === 0 ? 1 : -1, 0))), complex(0.5, 0));
}

/** the direction of the kept channel as a unit vector: +n̂ or −n̂ */
export function channelDir(a: Analyser): [number, number, number] {
  const s = a.keep === 0 ? 1 : -1;
  return [s * Math.sin(a.theta) * Math.cos(a.phi), s * Math.sin(a.theta) * Math.sin(a.phi), s * Math.cos(a.theta)];
}

/** the chance to get through the first i + 1 analysers: ‖P_i … P_1 ψ‖², for every i */
export function chainProbs(psi: CVec, chain: Analyser[]): number[] {
  const out: number[] = [];
  let cur = psi;
  let p = 1;
  for (const a of chain) {
    const c = collapse(cur, keptProjector(a));
    p *= c.prob;
    out.push(p);
    cur = c.state;
    if (c.prob === 0) {
      while (out.length < chain.length) out.push(0);
      break;
    }
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ runs

export interface HistPoint {
  n: number;
  mean: number;
  std: number;
}

/** the counters of one experiment (mutated in place by `runSingle` and `runChain`) */
export interface Run {
  n: number;
  counts: number[];
  mean: number;
  m2: number;
  hist: HistPoint[];
  nextRec: number;
  /** the last single measurement: the outcome and the state before and after it */
  last: { k: number; before: CVec; after: CVec } | null;
  /** how many runs got through the first i + 1 analysers of a chain */
  survive: number[];
}

export const newRun = (nOutcomes: number, nStages = 0): Run => ({
  n: 0,
  counts: new Array<number>(nOutcomes).fill(0),
  mean: 0,
  m2: 0,
  hist: [],
  nextRec: 1,
  last: null,
  survive: new Array<number>(nStages).fill(0),
});

/** the running population standard deviation of the recorded values */
export const runStd = (r: Run) => (r.n > 0 ? Math.sqrt(Math.max(0, r.m2 / r.n)) : 0);
export const freqOf = (r: Run) => r.counts.map((c) => (r.n > 0 ? c / r.n : 0));

/** `times` single measurements of identically prepared copies of ψ */
export function runSingle(run: Run, psi: CVec, obs: Observable, rng: () => number, times: number): void {
  const p = bornProbs(psi, obs);
  for (let i = 0; i < times; i++) {
    const k = pick(p, rng());
    run.counts[k] = run.counts[k]! + 1;
    run.n++;
    const x = obs.values[k]!;
    const d = x - run.mean;
    run.mean += d / run.n;
    run.m2 += d * (x - run.mean);
    if (run.n < 30 || run.n >= run.nextRec) {
      run.hist.push({ n: run.n, mean: run.mean, std: runStd(run) });
      run.nextRec = Math.ceil(run.n * 1.04);
    }
    if (i === times - 1) {
      const c = collapse(psi, obs.projectors[k]!);
      run.last = { k, before: psi, after: c.state };
    }
  }
}

/** `times` runs through a chain: each analyser passes its kept channel and blocks the other */
export function runChain(run: Run, psi: CVec, chain: Analyser[], rng: () => number, times: number): void {
  const projs = chain.map(keptProjector);
  for (let i = 0; i < times; i++) {
    run.n++;
    let cur = psi;
    for (let s = 0; s < projs.length; s++) {
      const c = collapse(cur, projs[s]!);
      if (!(rng() < c.prob)) break;
      run.survive[s] = run.survive[s]! + 1;
      cur = c.state;
    }
  }
}

export const passed = (r: Run) => (r.survive.length > 0 ? r.survive[r.survive.length - 1]! : 0);
export const fracChain = (r: Run) => (r.n > 0 ? passed(r) / r.n : 0);

/** largest |freq − Born| over the outcomes */
export function maxDeviation(freq: number[], born: number[]): number {
  return freq.reduce((m, f, k) => Math.max(m, Math.abs(f - born[k]!)), 0);
}

// ------------------------------------------------------------------------------------------------ tasks

export interface TaskCtx {
  mode: Mode;
  system: System;
  observable: Obs3Id;
  run: Run;
  born: number[];
  ranks: number[];
  chain: Analyser[];
}

const isAlongZ = (d: [number, number, number], sign: 1 | -1) => d[2] * sign > 0.999;

/**
 * converge            N ≥ 1000 and every frequency within 0.03 of its Born probability
 * chain-revival       sequence: a chain z(+) … z(−) with a non-z analyser between, N ≥ 200, fracChain > 0.2
 * sharp               N ≥ 100 runs whose standard deviation is 0 (every outcome the same)
 * degenerate-collapse three-level degenerate preset, the last single measurement gave the degenerate outcome and
 *                     the collapse changed the state (so the projection is on show)
 */
export function taskDone(id: string, c: TaskCtx): boolean {
  const r = c.run;
  if (id === 'converge') return r.n >= 1000 && maxDeviation(freqOf(r), c.born) <= 0.03;
  if (id === 'sharp') return c.mode !== 'sequence' && r.n >= 100 && runStd(r) <= 1e-9;
  if (id === 'chain-revival') {
    if (c.mode !== 'sequence' || c.system !== 'spin' || c.chain.length < 3 || r.n < 200) return false;
    const first = channelDir(c.chain[0]!);
    const last = channelDir(c.chain[c.chain.length - 1]!);
    const mid = c.chain.slice(1, -1).some((a) => Math.abs(channelDir(a)[2]) < 0.99);
    const opposite = (isAlongZ(first, 1) && isAlongZ(last, -1)) || (isAlongZ(first, -1) && isAlongZ(last, 1));
    return opposite && mid && fracChain(r) > 0.2;
  }
  if (id === 'degenerate-collapse') {
    if (c.mode !== 'single' || c.system !== 'three' || c.observable !== 'degenerate' || !r.last) return false;
    if (c.ranks[r.last.k]! < 2) return false;
    let d = 0;
    for (let k = 0; k < 3; k++) d += (r.last.after.re[k]! - r.last.before.re[k]!) ** 2 + (r.last.after.im[k]! - r.last.before.im[k]!) ** 2;
    return Math.sqrt(d) > 0.05;
  }
  return false;
}
