/**
 * Pure model of the PhasorClock figure (no DOM, no canvas): lesson 3.4, the time evolution in the energy basis.
 *
 * UNITS. ħ = 1; energies in an arbitrary ε, times in ħ/ε. The Hamiltonian is diagonal, H = diag(E₁, E₂, E₃) + shift·1,
 * the coefficients are c_k(t) = c_k e^{−iE_k t}, so for E_k > 0 the phasor turns CLOCKWISE on the screen (the canvas has
 * y downwards and the phasor dial draws Im c upwards: `screenAngle` below is the angle the eye sees, measured clockwise).
 * ⟨A⟩(t) comes from `expectation` of src/physics/linalg.ts on the evolved vector; nothing here re-implements it.
 *
 * Observables, written in the energy basis: 'diag' is diagonal (diag(1, −1) or diag(1, 0, −1): constant in time),
 * 'offdiag' has A₁₂ = A₂₁ = 1 (σₓ on the first two levels: ⟨A⟩ = 2|c₁||c₂|cos(φ₂−φ₁−(E₂−E₁)t), period 2π/(E₂−E₁)),
 * 'offdiag-y' has A₁₂ = −i, A₂₁ = i (σ_y: the same with a sine).
 */

import { complex, cvec, fromPolar, mul, type CVec } from '~/physics/complex';
import { expectation, fromRows, type CMatrix } from '~/physics/linalg';

export type LevelCount = 2 | 3;
export type ObservableId = 'diag' | 'offdiag' | 'offdiag-y';
export const OBSERVABLE_IDS: ObservableId[] = ['diag', 'offdiag', 'offdiag-y'];
export const OBSERVABLE_LABEL: Record<ObservableId, string> = {
  diag: 'אלכסוני בבסיס האנרגיה',
  offdiag: 'עם איברים מחוץ לאלכסון (x)',
  'offdiag-y': 'עם איברים מחוץ לאלכסון (y)',
};

/** smallest allowed gap between neighbouring energies, in ε */
export const GAP = 0.25;
export const E_MIN = 0;
export const E_MAX = 8;
export const SHIFT_RANGE: [number, number] = [-5, 5];
export const DEFAULT_E = [1, 3, 5];
/** time axis length in periods 2π/(E₂−E₁) */
export const PERIODS_SHOWN = 2.5;

export type Amp = [number, number];

export interface ClockParams {
  levels: LevelCount;
  E: number[];
  /** raw amplitudes, [re, im] each, length 3; normalised by `normalised` */
  c: Amp[];
  globalShift: number;
}

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

/** three energies in [E_MIN, E_MAX] with every gap at least GAP, ascending (higher ones are pushed up) */
export function normalizeEnergies(E: number[]): number[] {
  const out = [0, 1, 2].map((k) => (Number.isFinite(E[k]) ? (E[k] as number) : DEFAULT_E[k]!));
  out[0] = clamp(out[0]!, E_MIN, E_MAX - 2 * GAP);
  out[1] = clamp(Math.max(out[1]!, out[0] + GAP), E_MIN, E_MAX - GAP);
  out[2] = clamp(Math.max(out[2]!, out[1]! + GAP), E_MIN, E_MAX);
  return out;
}

/** the amplitudes of the first `levels` levels scaled to norm 1, the rest zero; an all-zero input becomes |1⟩ */
export function normalised(c: Amp[], levels: LevelCount): Amp[] {
  const raw: Amp[] = [0, 1, 2].map((k) => (k < levels && c[k] ? [Number(c[k]![0]) || 0, Number(c[k]![1]) || 0] : [0, 0]) as Amp);
  const n = Math.sqrt(raw.reduce((s, a) => s + a[0] * a[0] + a[1] * a[1], 0));
  if (n < 1e-12) return [[1, 0], [0, 0], [0, 0]];
  return raw.map((a) => [a[0] / n, a[1] / n] as Amp);
}

/** the Hamiltonian energies actually in force: the sliders plus the global shift */
export const effectiveEnergies = (p: ClockParams): number[] => p.E.map((e) => e + p.globalShift);

/** |c_k|² of the normalised state, the first `levels` entries (constant in time) */
export function probabilities(p: ClockParams): number[] {
  return normalised(p.c, p.levels)
    .slice(0, p.levels)
    .map((a) => a[0] * a[0] + a[1] * a[1]);
}

/** the evolved coefficients c_k e^{−i(E_k+shift)t} as a state vector of length `levels` */
export function amplitudesAt(p: ClockParams, t: number): CVec {
  const c = normalised(p.c, p.levels);
  const E = effectiveEnergies(p);
  const v = cvec(p.levels);
  for (let k = 0; k < p.levels; k++) {
    const z = mul(complex(c[k]![0], c[k]![1]), fromPolar(1, -E[k]! * t));
    v.re[k] = z.re;
    v.im[k] = z.im;
  }
  return v;
}

/** the observable as a matrix in the energy basis */
export function observableMatrix(id: ObservableId, levels: LevelCount): CMatrix {
  const re = levels === 2 ? [[1, 0], [0, -1]] : [[1, 0, 0], [0, 0, 0], [0, 0, -1]];
  if (id === 'diag') return fromRows(re);
  const n = levels;
  const zr = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  const zi = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  if (id === 'offdiag') {
    zr[0]![1] = 1;
    zr[1]![0] = 1;
  } else {
    zi[0]![1] = -1;
    zi[1]![0] = 1;
  }
  return fromRows(zr, zi);
}

/** ⟨A⟩(t) */
export function expectAt(p: ClockParams, id: ObservableId, t: number): number {
  return expectation(observableMatrix(id, p.levels), amplitudesAt(p, t)).re;
}

/** the period 2πħ/(E₂−E₁) of ⟨A⟩ for an off-diagonal observable; independent of the global shift */
export const periodOf = (E: number[]): number => (2 * Math.PI) / Math.max(E[1]! - E[0]!, 1e-9);

/** length of the time axis, in ħ/ε */
export const tMaxOf = (period: number): number => PERIODS_SHOWN * period;

/** the phase of c₂(t)/c₁(t) in (−π, π]; 0 when either coefficient is zero */
export function relPhaseAt(p: ClockParams, t: number): number {
  const v = amplitudesAt(p, t);
  if (p.levels < 2) return 0;
  const a = { re: v.re[0]!, im: v.im[0]! };
  const b = { re: v.re[1]!, im: v.im[1]! };
  if (Math.hypot(a.re, a.im) < 1e-9 || Math.hypot(b.re, b.im) < 1e-9) return 0;
  const re = b.re * a.re + b.im * a.im;
  const im = b.im * a.re - b.re * a.im;
  return Math.atan2(im, re);
}

/** the norm Σ|c_k(t)|² */
export function normAt(p: ClockParams, t: number): number {
  const v = amplitudesAt(p, t);
  let s = 0;
  for (let k = 0; k < v.re.length; k++) s += v.re[k]! * v.re[k]! + v.im[k]! * v.im[k]!;
  return s;
}

/**
 * The angle at which the eye sees the phasor (re, im): measured on the screen from the positive x axis, with y pointing
 * DOWN, so it grows clockwise. A phasor of e^{−iEt} with E > 0 has an increasing screen angle.
 */
export const screenAngle = (re: number, im: number): number => Math.atan2(-im, re);

/** a wrapped difference of two angles, in (−π, π] */
export const angleDiff = (b: number, a: number): number => {
  let d = b - a;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d <= -Math.PI) d += 2 * Math.PI;
  return d;
};

/** max − min of ⟨A⟩ over one period (32 samples): zero for a stationary state or a diagonal observable */
export function expectSpread(p: ClockParams, id: ObservableId): number {
  const T = periodOf(p.E);
  let lo = Infinity;
  let hi = -Infinity;
  for (let k = 0; k < 32; k++) {
    const e = expectAt(p, id, (T * k) / 32);
    lo = Math.min(lo, e);
    hi = Math.max(hi, e);
  }
  return hi - lo;
}

// ----------------------------------------------------------------------------------------------- tasks

export interface TaskFacts {
  observable: ObservableId;
  t: number;
  period: number;
  spread: number;
  /** |c₁||c₂| of the normalised state: the amplitude of the beat */
  beat: number;
  globalShift: number;
  /** |⟨A⟩(t) with the shift − ⟨A⟩(t) without it| */
  shiftEffect: number;
}

export function factsOf(p: ClockParams, observable: ObservableId, t: number): TaskFacts {
  const c = normalised(p.c, p.levels);
  const noShift = { ...p, globalShift: 0 };
  return {
    observable,
    t,
    period: periodOf(p.E),
    spread: expectSpread(p, observable),
    beat: Math.hypot(c[0]![0], c[0]![1]) * Math.hypot(c[1]![0], c[1]![1]),
    globalShift: p.globalShift,
    shiftEffect: Math.abs(expectAt(p, observable, t) - expectAt(noShift, observable, t)),
  };
}

/** the condition of each task in a given state (the figure ticks it on a false → true change the learner caused) */
export function taskHolds(id: string, f: TaskFacts): boolean {
  switch (id) {
    case 'stationary':
      return f.observable !== 'diag' && f.spread < 1e-9;
    case 'beat-period':
      return f.observable !== 'diag' && f.beat > 0.1 && f.t > 0 && Math.abs(f.t - f.period) <= 0.02 * f.period;
    case 'shift-invariant':
      return Math.abs(f.globalShift) >= 1 && f.t >= 0.5 && f.shiftEffect < 1e-9;
    default:
      return false;
  }
}
