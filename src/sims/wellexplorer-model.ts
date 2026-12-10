/**
 * Pure model of the WellExplorer figure (no DOM, no canvas): the five wells of lessons 5.1-5.4 built from src/physics,
 * the layout of their levels and eigenfunctions, the superposition that evolves in time, and the task predicates.
 *
 * UNITS. The engine's: ħ = m = 1, lengths in an arbitrary L₀ (x, L, a, d, 1/κ, 1/α), energies in ħ²/(mL₀²), times in
 * mL₀²/ħ. The oscillator is ħ = m = ω = 1: ξ = x/√(ħ/mω), E in ħω, t in 1/ω. The infinite well is on [0, L]; the
 * finite well is V = −V₀ on |x| < a and 0 outside (bound energies negative); V = −αδ(x) (α in ħ²/(mL₀)) is the δ well;
 * the double δ well has its wells at ±d/2.
 *
 * EXACT vs ROOT-FOUND. The infinite-well, δ and oscillator levels are closed forms; the finite-well and double-δ levels
 * are roots of the matching conditions found by bisection in src/physics/wells.ts (`exact = false`): the figure says so.
 * Every number on screen that is not a level (a node count, a probability inside the well, a norm, ⟨x⟩) is computed from
 * the drawn eigenfunctions, so it checks the picture against the engine.
 */

import {
  boundStateCount,
  deltaWellEnergy,
  deltaWellPsi,
  doubleDeltaPsi,
  doubleDeltaStates,
  finiteWellPsi,
  finiteWellStates,
  infiniteWellEnergy,
  infiniteWellPsi,
  wellStrength,
} from '~/physics/wells';
import { hermiteFunction, oscillatorEnergy } from '~/physics/oscillator';

export type PresetId = 'infinite' | 'finite' | 'delta' | 'double-delta' | 'oscillator';
export const PRESET_IDS: PresetId[] = ['infinite', 'finite', 'delta', 'double-delta', 'oscillator'];
export const PRESET_LABEL: Record<PresetId, string> = {
  infinite: 'בור אינסופי',
  finite: 'בור סופי',
  delta: 'בור δ',
  'double-delta': 'שני בורות δ',
  oscillator: 'אוסצילטור',
};
export type ShowId = 'psi' | 'density' | 'both';
export type ModeId = 'levels' | 'evolve';
/** [n, Re c, Im c] with n 1-based for the wells and 0-based for the oscillator */
export type CoeffInput = [number, number, number];

/** ranges of the parameters (the props are clamped to them) */
export const RANGES = {
  L: [0.5, 2],
  a: [0.5, 2],
  z0: [0.5, 12],
  alpha: [0.2, 4],
  d: [0.2, 6],
  maxLevels: [1, 10],
} as const;

export const DEFAULTS = { L: 1, V0: 40, a: 1, alpha: 1, d: 2 } as const;

/** samples of a drawn curve across the window (≤ 1024 grid points) */
export const NX = 801;

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

export interface WellParams {
  preset: PresetId;
  L: number;
  V0: number;
  a: number;
  alpha: number;
  d: number;
  /** undefined: 6 for the infinite well and the oscillator, all the bound states for the others */
  maxLevels?: number;
}

export const z0Of = (V0: number, a: number) => wellStrength(V0, a);
export const V0Of = (z0: number, a: number) => (z0 * z0) / (2 * a * a);

/** every parameter inside its range; V₀ so that z₀ = a√(2V₀) stays in [0.5, 12] */
export function clampParams(p: WellParams): WellParams {
  const a = clamp(p.a, RANGES.a[0], RANGES.a[1]);
  const V0 = clamp(p.V0, V0Of(RANGES.z0[0], a), V0Of(RANGES.z0[1], a));
  return {
    preset: p.preset,
    L: clamp(p.L, RANGES.L[0], RANGES.L[1]),
    V0,
    a,
    alpha: clamp(p.alpha, RANGES.alpha[0], RANGES.alpha[1]),
    d: clamp(p.d, RANGES.d[0], RANGES.d[1]),
    maxLevels: p.maxLevels === undefined ? undefined : Math.round(clamp(p.maxLevels, RANGES.maxLevels[0], RANGES.maxLevels[1])),
  };
}

export interface Well {
  preset: PresetId;
  /** the quantum number of the lowest level: 1 for the wells, 0 for the oscillator */
  nFirst: 0 | 1;
  /** number of levels offered (all bound states of a finite or δ well; maxLevels of the others) */
  count: number;
  /** false for the infinite well and the oscillator, which have infinitely many levels */
  finiteSpectrum: boolean;
  /** ascending */
  energies: number[];
  /** true: the levels are closed forms; false: roots of the matching condition (wells.ts) */
  exact: boolean;
  psi: (i: number, x: number) => number;
  /** decay constant κ of level i outside the well, or null */
  kappa: (i: number) => number | null;
  /** the potential as a polyline (x, V) inside the window; the walls of the infinite well reach the top of the window */
  potential: [number, number][];
  /** positions of δ wells */
  spikes: number[];
  /** the plotted V(x), the upper edge of the forbidden hatching */
  vAt: (x: number) => number;
  /** x intervals inside the window where E_i < V(x) */
  forbidden: (i: number) => [number, number][];
  /** the x interval across which the level line is drawn bold */
  levelSpan: (i: number) => [number, number];
  /** the region "inside the well" of the read-out Pin */
  pinRange: (i: number) => [number, number];
  /** edges of the well, drawn faint in the lower panel */
  edges: number[];
  /** window of the figure */
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  /** vertical room for an eigenfunction drawn on level i: about 0.45 of the distance to the nearest level */
  gap: (i: number) => number;
  /** a bound on the wavenumber of every eigenfunction (sets the integration step of the norm) */
  kmax: number;
  /** the interval on which ∫|Ψ|² is integrated for the components `idx` (the tails are negligible beyond it) */
  normRange: (idx: number[]) => [number, number];
  /** revival time: 4L²/π for the infinite well, the period 2π for the oscillator, null otherwise */
  T: number | null;
  /** total bound states of a finite/δ well (uncapped), null for the infinite spectra */
  total: number | null;
  z0: number | null;
  key: string;
}

const memo = new Map<string, Well>();

export function buildWell(raw: WellParams): Well {
  const p = clampParams(raw);
  const key = `${p.preset}|${p.L}|${p.V0}|${p.a}|${p.alpha}|${p.d}|${p.maxLevels ?? ''}`;
  const hit = memo.get(key);
  if (hit) return hit;
  const w = make(p, key);
  if (memo.size > 64) memo.clear();
  memo.set(key, w);
  return w;
}

function gapFn(E: number[], fallback: number) {
  return (i: number) => {
    const g: number[] = [];
    if (i > 0) g.push(E[i] - E[i - 1]);
    if (i + 1 < E.length) g.push(E[i + 1] - E[i]);
    return 0.45 * (g.length ? Math.min(...g) : fallback);
  };
}

function make(p: WellParams, key: string): Well {
  switch (p.preset) {
    case 'infinite': {
      const count = p.maxLevels ?? 6;
      const energies = Array.from({ length: count }, (_, k) => infiniteWellEnergy(k + 1, p.L));
      const top = energies[count - 1]!;
      const y1 = top * 1.12;
      return {
        preset: 'infinite',
        nFirst: 1,
        count,
        finiteSpectrum: false,
        energies,
        exact: true,
        psi: (i, x) => infiniteWellPsi(i + 1, x, p.L),
        kappa: () => null,
        potential: [
          [0, y1],
          [0, 0],
          [p.L, 0],
          [p.L, y1],
        ],
        spikes: [],
        vAt: (x) => (x >= 0 && x <= p.L ? 0 : y1),
        forbidden: () => [],
        levelSpan: () => [0, p.L],
        pinRange: () => [0, p.L],
        edges: [0, p.L],
        x0: -0.15 * p.L,
        x1: 1.15 * p.L,
        y0: -0.06 * top,
        y1,
        gap: gapFn(energies, top),
        kmax: (count * Math.PI) / p.L,
        normRange: () => [0, p.L],
        T: (4 * p.L * p.L) / Math.PI,
        total: null,
        z0: null,
        key,
      };
    }
    case 'finite': {
      const all = finiteWellStates(p.V0, p.a);
      const states = p.maxLevels === undefined ? all : all.slice(0, p.maxLevels);
      const energies = states.map((s) => s.E);
      const kmin = Math.min(...states.map((s) => s.kappa));
      const xw = p.a + clamp(3 / kmin, 2 * p.a, 6 * p.a);
      const y0 = -p.V0 * 1.1;
      const y1 = 0.14 * p.V0;
      return {
        preset: 'finite',
        nFirst: 1,
        count: states.length,
        finiteSpectrum: true,
        energies,
        exact: false,
        psi: (i, x) => finiteWellPsi(states[i]!, p.a, x),
        kappa: (i) => states[i]!.kappa,
        potential: [
          [-xw, 0],
          [-p.a, 0],
          [-p.a, -p.V0],
          [p.a, -p.V0],
          [p.a, 0],
          [xw, 0],
        ],
        spikes: [],
        vAt: (x) => (Math.abs(x) < p.a ? -p.V0 : 0),
        forbidden: () => [
          [-xw, -p.a],
          [p.a, xw],
        ],
        levelSpan: () => [-p.a, p.a],
        pinRange: () => [-p.a, p.a],
        edges: [-p.a, p.a],
        x0: -xw,
        x1: xw,
        y0,
        y1,
        gap: gapFn(energies, p.V0),
        kmax: Math.sqrt(2 * p.V0),
        normRange: (idx) => {
          const km = Math.min(...idx.map((i) => states[i]!.kappa));
          const X = Math.max(xw, p.a + Math.min(18 / km, 300));
          return [-X, X];
        },
        T: null,
        total: all.length,
        z0: wellStrength(p.V0, p.a),
        key,
      };
    }
    case 'delta': {
      const E = deltaWellEnergy(p.alpha);
      const xw = 4 / p.alpha;
      const y0 = -p.alpha * p.alpha * 1.05;
      const y1 = p.alpha * p.alpha * 0.25;
      return {
        preset: 'delta',
        nFirst: 1,
        count: 1,
        finiteSpectrum: true,
        energies: [E],
        exact: true,
        psi: (_i, x) => deltaWellPsi(p.alpha, x),
        kappa: () => p.alpha,
        potential: [
          [-xw, 0],
          [xw, 0],
        ],
        spikes: [0],
        vAt: () => 0,
        forbidden: () => [[-xw, xw]],
        levelSpan: () => [-xw, xw],
        pinRange: () => [-1 / p.alpha, 1 / p.alpha],
        edges: [0],
        x0: -xw,
        x1: xw,
        y0,
        y1,
        gap: () => 0.22 * (y1 - y0),
        kmax: p.alpha,
        normRange: () => {
          const X = Math.max(xw, Math.min(18 / p.alpha, 300));
          return [-X, X];
        },
        T: null,
        total: 1,
        z0: null,
        key,
      };
    }
    case 'double-delta': {
      const states = doubleDeltaStates(p.alpha, p.d);
      const energies = states.map((s) => s.E);
      const kmin = Math.min(...states.map((s) => s.kappa));
      const xw = p.d / 2 + clamp(3 / kmin, 2 / p.alpha, 8 / p.alpha);
      const Emin = energies[0]!;
      const y0 = Emin * 1.12;
      const y1 = -Emin * 0.18;
      return {
        preset: 'double-delta',
        nFirst: 1,
        count: states.length,
        finiteSpectrum: true,
        energies,
        exact: false,
        psi: (i, x) => doubleDeltaPsi(states[i]!, p.d, x),
        kappa: (i) => states[i]!.kappa,
        potential: [
          [-xw, 0],
          [xw, 0],
        ],
        spikes: [-p.d / 2, p.d / 2],
        vAt: () => 0,
        forbidden: () => [[-xw, xw]],
        levelSpan: () => [-xw, xw],
        pinRange: () => [-p.d / 2, p.d / 2],
        edges: [-p.d / 2, p.d / 2],
        x0: -xw,
        x1: xw,
        y0,
        y1,
        gap: gapFn(energies, y1 - y0),
        kmax: Math.max(...states.map((s) => s.kappa)),
        normRange: (idx) => {
          const km = Math.min(...idx.map((i) => states[i]!.kappa));
          const X = Math.max(xw, p.d / 2 + Math.min(18 / km, 300));
          return [-X, X];
        },
        T: null,
        total: states.length,
        z0: null,
        key,
      };
    }
    case 'oscillator': {
      const count = p.maxLevels ?? 6;
      const energies = Array.from({ length: count }, (_, k) => oscillatorEnergy(k));
      const top = energies[count - 1]!;
      const y1 = (top + 0.5) * 1.1;
      const xw = Math.sqrt(2 * y1);
      const potential: [number, number][] = [];
      for (let k = 0; k <= 120; k++) {
        const x = -xw + (2 * xw * k) / 120;
        potential.push([x, (x * x) / 2]);
      }
      return {
        preset: 'oscillator',
        nFirst: 0,
        count,
        finiteSpectrum: false,
        energies,
        exact: true,
        psi: (i, x) => hermiteFunction(i, x),
        kappa: () => null,
        potential,
        spikes: [],
        vAt: (x) => Math.min((x * x) / 2, y1),
        forbidden: (i) => {
          const r = Math.sqrt(2 * energies[i]!);
          return [
            [-xw, -r],
            [r, xw],
          ];
        },
        levelSpan: (i) => {
          const r = Math.sqrt(2 * energies[i]!);
          return [-r, r];
        },
        pinRange: (i) => {
          const r = Math.sqrt(2 * energies[i]!);
          return [-r, r];
        },
        edges: [],
        x0: -xw,
        x1: xw,
        y0: -0.04 * (top + 0.5),
        y1,
        gap: gapFn(energies, 1),
        kmax: Math.sqrt(2 * top) + 1,
        normRange: (idx) => {
          const X = Math.sqrt(2 * oscillatorEnergy(Math.max(...idx))) + 9;
          return [-X, X];
        },
        T: 2 * Math.PI,
        total: null,
        z0: null,
        key,
      };
    }
  }
}

// ----------------------------------------------------------------------------------------------- samples

export function windowXs(w: Well, n = NX): Float64Array {
  const xs = new Float64Array(n);
  for (let k = 0; k < n; k++) xs[k] = w.x0 + ((w.x1 - w.x0) * k) / (n - 1);
  return xs;
}

const gridCache = new Map<string, Float64Array>();
function cached(key: string, make: () => Float64Array): Float64Array {
  let v = gridCache.get(key);
  if (!v) {
    if (gridCache.size > 300) gridCache.clear();
    v = make();
    gridCache.set(key, v);
  }
  return v;
}

/** ψᵢ on the window grid of NX points (cached) */
export function psiWindow(w: Well, i: number, n = NX): Float64Array {
  return cached(`${w.key}|w|${i}|${n}`, () => {
    const xs = windowXs(w, n);
    const out = new Float64Array(n);
    for (let k = 0; k < n; k++) out[k] = w.psi(i, xs[k]!);
    return out;
  });
}

/** positions of the sign changes of ψ on the window grid: the nodes of the drawn function */
export function nodePositions(psi: ArrayLike<number>, xs: ArrayLike<number>): number[] {
  let peak = 0;
  for (let k = 0; k < psi.length; k++) peak = Math.max(peak, Math.abs(psi[k]!));
  const eps = 1e-9 * peak;
  const out: number[] = [];
  let prevK = -1;
  for (let k = 0; k < psi.length; k++) {
    const v = psi[k]!;
    if (Math.abs(v) <= eps) continue;
    if (prevK >= 0 && Math.sign(psi[prevK]!) !== Math.sign(v)) {
      const a = psi[prevK]!;
      const t = Math.abs(a) / (Math.abs(a) + Math.abs(v));
      out.push(xs[prevK]! + t * (xs[k]! - xs[prevK]!));
    }
    prevK = k;
  }
  return out;
}

function simpson(f: (x: number) => number, lo: number, hi: number, n = 2000): number {
  const h = (hi - lo) / n;
  let s = f(lo) + f(hi);
  for (let k = 1; k < n; k++) s += f(lo + k * h) * (k % 2 ? 4 : 2);
  return (s * h) / 3;
}

/** probability inside the well's region (Simpson on the engine's normalised ψ) */
export function pinOf(w: Well, i: number): number {
  const [lo, hi] = w.pinRange(i);
  return simpson((x) => w.psi(i, x) ** 2, lo, hi, 2000);
}

export interface LevelInfo {
  E: number;
  nodes: number;
  nodeXs: number[];
  Pin: number;
  Pout: number;
  kappa: number | null;
  decay: number | null;
}

export function levelInfo(w: Well, i: number): LevelInfo {
  const xs = windowXs(w);
  const nodeXs = nodePositions(psiWindow(w, i), xs);
  const Pin = Math.min(1, pinOf(w, i));
  const kappa = w.kappa(i);
  return { E: w.energies[i]!, nodes: nodeXs.length, nodeXs, Pin, Pout: Math.max(0, 1 - Pin), kappa, decay: kappa === null ? null : 1 / kappa };
}

/** the index of the selected level from the quantum number n (clamped) */
export const indexOf = (w: Well, n: number) => clamp(Math.round(n) - w.nFirst, 0, w.count - 1);

// ---------------------------------------------------------------------------------------------- evolution

export interface Comp {
  i: number;
  n: number;
  cr: number;
  ci: number;
}

/** the default superposition: the two lowest levels in equal weight */
export function defaultCoeffs(w: Well): CoeffInput[] {
  return w.count > 1
    ? [
        [w.nFirst, 1, 0],
        [w.nFirst + 1, 1, 0],
      ]
    : [[w.nFirst, 1, 0]];
}

/** the components of the superposition: n in range only, repeated n summed, Σ|c|² = 1; empty or null → the default */
export function components(w: Well, coeffs: readonly CoeffInput[] | null | undefined): Comp[] {
  const sum = new Map<number, [number, number]>();
  for (const c of coeffs ?? []) {
    const n = Math.round(c[0]);
    if (!Number.isFinite(c[1]) || !Number.isFinite(c[2])) continue;
    if (n < w.nFirst || n >= w.nFirst + w.count) continue;
    const cur = sum.get(n) ?? [0, 0];
    sum.set(n, [cur[0] + c[1], cur[1] + c[2]]);
  }
  const list = [...sum.entries()].sort((p, q) => p[0] - q[0]);
  let tot = list.reduce((s, [, [r, im]]) => s + r * r + im * im, 0);
  if (!(tot > 1e-24)) {
    return components(w, defaultCoeffs(w));
  }
  tot = Math.sqrt(tot);
  return list.map(([n, [r, im]]) => ({ i: n - w.nFirst, n, cr: r / tot, ci: im / tot }));
}

/** the natural period of the time axis: the revival time (infinite well), 2π (oscillator), else 2π over the smallest energy gap */
export function periodOf(w: Well, comps: Comp[]): number {
  if (w.T !== null) return w.T;
  let gap = Infinity;
  for (let a = 0; a < comps.length; a++)
    for (let b = a + 1; b < comps.length; b++) gap = Math.min(gap, Math.abs(w.energies[comps[a]!.i]! - w.energies[comps[b]!.i]!));
  if (!Number.isFinite(gap) || gap < 1e-9) gap = Math.max(Math.abs(w.energies[comps[0]?.i ?? 0]!), 0.2);
  return clamp((2 * Math.PI) / gap, 0.2, 400);
}

/** the time axis runs to 1.5 periods */
export const tMaxOf = (period: number) => 1.5 * period;

export interface Field {
  re: Float64Array;
  im: Float64Array;
  d: Float64Array;
}

/** Ψ(x, t) = Σ cᵢ e^{−iEᵢt} ψᵢ(x) on the window grid */
export function fieldAt(w: Well, comps: Comp[], t: number, n = NX): Field {
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  const d = new Float64Array(n);
  for (const c of comps) {
    const ph = w.energies[c.i]! * t;
    const co = Math.cos(ph);
    const si = Math.sin(ph);
    // (cr + i ci)(cos − i sin) = (cr cos + ci sin) + i (ci cos − cr sin)
    const ar = c.cr * co + c.ci * si;
    const ai = c.ci * co - c.cr * si;
    const psi = psiWindow(w, c.i, n);
    for (let k = 0; k < n; k++) {
      re[k] = re[k]! + ar * psi[k]!;
      im[k] = im[k]! + ai * psi[k]!;
    }
  }
  for (let k = 0; k < n; k++) d[k] = re[k]! * re[k]! + im[k]! * im[k]!;
  return { re, im, d };
}

export interface EvolveStats {
  /** ∫|Ψ|² dx on the integration interval of `normRange` */
  norm: number;
  /** ⟨x⟩(t) */
  ex: number;
  /** Δx(t) = √(⟨x²⟩ − ⟨x⟩²) */
  dx: number;
  /** ⟨H⟩ = Σ |cᵢ|² Eᵢ (constant) */
  eh: number;
}

function normGrid(w: Well, comps: Comp[]) {
  const [lo, hi] = w.normRange(comps.map((c) => c.i));
  // the step also resolves the kinks of ψ at the edges of the well and at a δ (error ~ dx²)
  const dxTarget = Math.min(0.1 / Math.max(w.kmax, 1), 0.005);
  let n = Math.ceil((hi - lo) / dxTarget);
  n = clamp(n, 800, 60000);
  if (n % 2) n += 1;
  return { lo, hi, n };
}

/** ∫|Ψ|², ⟨x⟩ and ⟨H⟩ of the superposition at time t, by Simpson on a grid wide enough for the tails */
export function evolveStats(w: Well, comps: Comp[], t: number): EvolveStats {
  const { lo, hi, n } = normGrid(w, comps);
  const h = (hi - lo) / n;
  const arrays = comps.map((c) =>
    cached(`${w.key}|n|${c.i}|${n}|${lo}`, () => {
      const out = new Float64Array(n + 1);
      for (let k = 0; k <= n; k++) out[k] = w.psi(c.i, lo + k * h);
      return out;
    }),
  );
  const ar: number[] = [];
  const ai: number[] = [];
  for (const c of comps) {
    const ph = w.energies[c.i]! * t;
    ar.push(c.cr * Math.cos(ph) + c.ci * Math.sin(ph));
    ai.push(c.ci * Math.cos(ph) - c.cr * Math.sin(ph));
  }
  let s0 = 0;
  let s1 = 0;
  let s2 = 0;
  for (let k = 0; k <= n; k++) {
    let r = 0;
    let m = 0;
    for (let j = 0; j < comps.length; j++) {
      const v = arrays[j]![k]!;
      r += ar[j]! * v;
      m += ai[j]! * v;
    }
    const dens = r * r + m * m;
    const wgt = k === 0 || k === n ? 1 : k % 2 ? 4 : 2;
    s0 += wgt * dens;
    s1 += wgt * dens * (lo + k * h);
    s2 += wgt * dens * (lo + k * h) ** 2;
  }
  const eh = comps.reduce((s, c) => s + (c.cr * c.cr + c.ci * c.ci) * w.energies[c.i]!, 0);
  const nrm = (s0 * h) / 3;
  const ex = (s1 * h) / 3;
  const x2 = (s2 * h) / 3;
  return { norm: nrm, ex, dx: Math.sqrt(Math.max(0, x2 / nrm - (ex / nrm) ** 2)), eh };
}

export interface Peaks {
  /** the largest |Re Ψ| or |Im Ψ| over x and one period */
  amp: number;
  /** the largest |Ψ|² */
  dens: number;
}

const peakCache = new Map<string, Peaks>();

/** the extent the lower panel must show over a whole period, so that its axis does not move while time runs */
export function peaksOf(w: Well, comps: Comp[]): Peaks {
  const key = `${w.key}|${comps.map((c) => `${c.i}:${c.cr.toFixed(5)}:${c.ci.toFixed(5)}`).join(',')}`;
  const hit = peakCache.get(key);
  if (hit) return hit;
  const P = periodOf(w, comps);
  let amp = 0;
  let dens = 0;
  const steps = 48;
  for (let s = 0; s < steps; s++) {
    const f = fieldAt(w, comps, (P * s) / steps, 201);
    for (let k = 0; k < 201; k++) {
      amp = Math.max(amp, Math.abs(f.re[k]!), Math.abs(f.im[k]!));
      dens = Math.max(dens, f.d[k]!);
    }
  }
  const out = { amp, dens };
  if (peakCache.size > 64) peakCache.clear();
  peakCache.set(key, out);
  return out;
}

// ------------------------------------------------------------------------------------------------- tasks

/** what the task predicates read from the figure's state */
export interface TaskFacts {
  preset: PresetId;
  mode: ModeId;
  /** nodes of the drawn selected eigenfunction */
  nodes: number;
  /** probability outside the well of the selected level */
  Pout: number;
  /** z₀ = a√(2V₀), finite well only */
  z0: number;
  alpha: number;
  d: number;
  t: number;
  /** revival time, or null */
  T: number | null;
  components: number;
}

export const TASK_IDS = ['nodes-3', 'finite-three', 'shallow-one', 'double-odd', 'revival', 'forbidden-prob'] as const;

export function taskHolds(id: string, f: TaskFacts): boolean {
  switch (id) {
    case 'nodes-3':
      return f.nodes === 3;
    case 'finite-three':
      return f.preset === 'finite' && boundStateCount(f.z0) === 3;
    case 'shallow-one':
      return f.preset === 'finite' && f.z0 < Math.PI / 2;
    case 'double-odd':
      return f.preset === 'double-delta' && f.alpha * f.d > 1;
    case 'revival':
      return f.preset === 'infinite' && f.mode === 'evolve' && f.components >= 2 && f.T !== null && Math.abs(f.t - f.T) <= 0.01 * f.T;
    case 'forbidden-prob':
      return f.preset === 'finite' && f.Pout > 0.2;
    default:
      return false;
  }
}

// ---------------------------------------------------------------------------------------------- formatting

const MINUS = '−';

/** a short decimal: up to `d` places, trailing zeros trimmed, minus sign U+2212 */
export function decimal(v: number, d = 3): string {
  if (!Number.isFinite(v)) return '∞';
  const t = v.toFixed(d);
  const trimmed = t.includes('.') ? t.replace(/\.?0+$/, '') : t;
  return (trimmed === '-0' ? '0' : trimmed).replace('-', MINUS);
}

/** fixed places, no trimming (a norm "1.000") */
export const fixed = (v: number, d = 3) => v.toFixed(d).replace('-', MINUS);
