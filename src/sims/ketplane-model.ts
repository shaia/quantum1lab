/**
 * Pure model of the KetPlane figure (lessons 2.1, 2.2): kets of ℂ² drawn as two phasor dials, the inner product
 * ⟨φ|ψ⟩ = Σ φᵢ* ψᵢ, the Cauchy–Schwarz bound ‖φ‖‖ψ‖, and a second orthonormal basis
 *   |1′⟩ = cosβ |1⟩ + e^{iγ} sinβ |2⟩,   |2′⟩ = −e^{−iγ} sinβ |1⟩ + cosβ |2⟩.
 * Complex arithmetic comes from `~/physics/complex`; this module adds only the bookkeeping of the figure. Chapter 2 has
 * no probabilities: Σ|c|² is the squared norm and nothing else.
 *
 * Angles are radians in props and here. A ket is a pair of components `[re, im]`.
 */

import { abs, abs2, add, arg, complex, conj, fromPolar, mul, scale, type Complex } from '~/physics/complex';

export type C = [number, number];
export type Ket = [C, C];
export type Mode = 'state' | 'basis';
export const MODES: Mode[] = ['state', 'basis'];

export const TAU = 2 * Math.PI;
export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
/** the largest modulus of a component (the dial's unit circle) */
export const MOD_MAX = 1;

/** everything the physics of one frame depends on */
export interface KetState {
  mode: Mode;
  /** the base components of ψ and φ: ψ itself is `effectivePsi` (the sliders α and δ act on top) */
  psi: Ket;
  phi: Ket;
  beta: number;
  gamma: number;
  /** global phase: ψ → e^{iα}ψ */
  alpha: number;
  /** relative phase: the second component of ψ times e^{iδ} (prop `relPhase`) */
  delta: number;
}

export const toC = (c: Complex): C => [c.re, c.im];
export const fromC = (c: C): Complex => complex(c[0], c[1]);
export const ket = (a: Complex, b: Complex): Ket => [toC(a), toC(b)];

/** ⟨a|b⟩ = Σ aᵢ* bᵢ */
export function inner(a: Ket, b: Ket): Complex {
  return add(mul(conj(fromC(a[0])), fromC(b[0])), mul(conj(fromC(a[1])), fromC(b[1])));
}
export const normOf = (a: Ket) => Math.sqrt(abs2(fromC(a[0])) + abs2(fromC(a[1])));
export const sumSq = (a: Ket) => abs2(fromC(a[0])) + abs2(fromC(a[1]));

/** ψ as the figure shows it: e^{iα}(ψ₁, e^{iδ}ψ₂) */
export function effectivePsi(s: Pick<KetState, 'psi' | 'alpha' | 'delta'>): Ket {
  const g = fromPolar(1, s.alpha);
  const d = fromPolar(1, s.alpha + s.delta);
  return ket(mul(g, fromC(s.psi[0])), mul(d, fromC(s.psi[1])));
}

/** the base component of ψ that makes the effective component `i` equal `target` (a drag lands on what is drawn) */
export function setPsiComponent(s: KetState, i: 0 | 1, target: C): KetState {
  const back = fromPolar(1, -(s.alpha + (i === 1 ? s.delta : 0)));
  const base = toC(mul(back, fromC(target)));
  const psi: Ket = i === 0 ? [base, s.psi[1]] : [s.psi[0], base];
  return { ...s, psi };
}

export function setPhiComponent(s: KetState, i: 0 | 1, target: C): KetState {
  const phi: Ket = i === 0 ? [target, s.phi[1]] : [s.phi[0], target];
  return { ...s, phi };
}

/** limits the modulus of a component to the dial */
export function clampC(c: C): C {
  const m = Math.hypot(c[0], c[1]);
  return m > MOD_MAX ? [(c[0] / m) * MOD_MAX, (c[1] / m) * MOD_MAX] : c;
}

export function withPolar(mod: number, phase: number): C {
  const z = fromPolar(clamp(mod, 0, MOD_MAX), phase);
  return [z.re, z.im];
}

export const modOf = (c: C) => Math.hypot(c[0], c[1]);
export const phaseOfC = (c: C) => (modOf(c) < 1e-9 ? 0 : arg(fromC(c)));

/** both kets scaled to unit norm; a zero ket stays zero */
export function normalise(s: KetState): KetState {
  const unit = (k: Ket): Ket => {
    const n = normOf(k);
    return n < 1e-9 ? k : [toC(scale(fromC(k[0]), 1 / n)), toC(scale(fromC(k[1]), 1 / n))];
  };
  return { ...s, psi: unit(s.psi), phi: unit(s.phi) };
}

/** the primed basis: [|1′⟩, |2′⟩] in components of the unprimed one */
export function primedBasis(beta: number, gamma: number): [Ket, Ket] {
  const c = Math.cos(beta);
  const sn = Math.sin(beta);
  const one: Ket = [[c, 0], toC(fromPolar(sn, gamma))];
  const two: Ket = [toC(fromPolar(-sn, -gamma)), [c, 0]];
  return [one, two];
}

/** the components of a ket in the primed basis: cᵢ′ = ⟨i′|ψ⟩ */
export function primedComponents(psi: Ket, beta: number, gamma: number): Ket {
  const [b1, b2] = primedBasis(beta, gamma);
  return ket(inner(b1, psi), inner(b2, psi));
}

export interface Readouts {
  psi: Ket;
  normPsi: number;
  normPhi: number;
  ip: Complex;
  ipRe: number;
  ipIm: number;
  ipAbs: number;
  csBound: number;
  globalPhase: number;
  relPhase: number;
  c1: number;
  c2: number;
  c1p: number;
  c2p: number;
  primed: Ket;
  sumSq: number;
  sumSqPrimed: number;
  orthoCheck: number;
}

export function readouts(s: KetState): Readouts {
  const psi = effectivePsi(s);
  const ip = inner(s.phi, psi);
  const primed = primedComponents(psi, s.beta, s.gamma);
  const [b1, b2] = primedBasis(s.beta, s.gamma);
  return {
    psi,
    normPsi: normOf(psi),
    normPhi: normOf(s.phi),
    ip,
    ipRe: ip.re,
    ipIm: ip.im,
    ipAbs: abs(ip),
    csBound: normOf(s.phi) * normOf(psi),
    globalPhase: s.alpha,
    relPhase: s.delta,
    c1: modOf(psi[0]),
    c2: modOf(psi[1]),
    c1p: modOf(primed[0]),
    c2p: modOf(primed[1]),
    primed,
    sumSq: sumSq(psi),
    sumSqPrimed: sumSq(primed),
    orthoCheck: abs(inner(b1, b2)),
  };
}

/** the primed basis kets are orthonormal: the Gram matrix is 1 within `tol` */
export function isOrthonormal(b: [Ket, Ket], tol = 1e-12): boolean {
  return (
    Math.abs(normOf(b[0]) - 1) < tol && Math.abs(normOf(b[1]) - 1) < tol && abs(inner(b[0], b[1])) < tol
  );
}

// ----- tasks

/** Anchor for `phase-invariant`: α when the state was last set by a step, a reset or the props. */
export interface TaskContext {
  alphaAnchor: number;
}

const NONZERO = 0.1;

/** A task's condition on the present state. The figure ticks it only for the learner's own change (see KetPlane.tsx). */
export function taskDone(id: string, s: KetState, ctx: TaskContext): boolean {
  const r = readouts(s);
  switch (id) {
    case 'orthogonal':
      return s.mode === 'state' && r.normPsi > NONZERO && r.normPhi > NONZERO && r.ipAbs < 0.01;
    case 'cs-equality':
      return s.mode === 'state' && r.normPsi > NONZERO && r.normPhi > NONZERO && r.ipAbs >= 0.99 * r.csBound;
    case 'phase-invariant':
      return s.mode === 'state' && r.ipAbs > 0.05 && Math.abs(s.alpha - ctx.alphaAnchor) > Math.PI / 2;
    case 'basis-zero':
      return s.mode === 'basis' && r.normPsi > NONZERO && Math.min(r.c1p, r.c2p) <= 0.02 * r.normPsi;
    default:
      return false;
  }
}

/** the same ids, listed for validation of the `tasks` prop */
export const TASK_IDS = ['orthogonal', 'cs-equality', 'phase-invariant', 'basis-zero'];

// ----- text

/** a number with `d` decimals and the true minus sign */
export const fmt = (x: number, d = 3) => {
  const s = (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x).toFixed(d);
  return s.replace('-', '−');
};
export const deg = (r: number) => (r * 180) / Math.PI;
export const rad = (d: number) => (d * Math.PI) / 180;
/** an angle wrapped to (−π, π] */
export function wrapPi(a: number): number {
  const w = ((((a + Math.PI) % TAU) + TAU) % TAU) - Math.PI;
  return w <= -Math.PI + 1e-12 ? Math.PI : w;
}
