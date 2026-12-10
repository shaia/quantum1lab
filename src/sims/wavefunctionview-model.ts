/**
 * Pure model of the WaveFunctionView figure (lesson 4.1): a wave function ψ(x) on a window, its Re ψ, Im ψ and |ψ|²,
 * the probability ∫ₐᵇ|ψ|² of an interval, the norm ∫|ψ|², ⟨x⟩, Δx and ⟨f(x)⟩.
 *
 * Every preset is a closed form, drawn unnormalised (peak amplitude 1) and optionally divided by √N, N = ∫|ψ|²dx.
 * Lengths are in an arbitrary unit L₀ (ħ = m = 1 elsewhere in the course; no time or momentum scale enters here).
 * All integrals are Gauss–Legendre quadrature over the whole line [−LIM, LIM] with the kinks and jumps as break points,
 * which is exact to rounding for these closed forms (checked against the analytic values in the unit test).
 *
 *   gaussian     e^{−(x−x₀)²/4σ²}                      |ψ|² has mean x₀ and std σ;  N = σ√(2π)
 *   two-bumps    e^{−(x−c₁)²/4σ²} + e^{−(x−c₂)²/4σ²},  c = x₀ ∓ sep/2   (in phase: the bumps interfere where they overlap)
 *   box          1 on |x−x₀| < σ√3                      std σ;  N = 2σ√3
 *   exp-abs      e^{−|x−x₀|/b}, b = σ√2                 std σ;  N = b
 *   phase-twist  e^{−(x−x₀)²/4σ²} e^{ik₀x}              |ψ|² equal to the gaussian's; Re and Im oscillate
 */

export type Preset = 'gaussian' | 'two-bumps' | 'box' | 'exp-abs' | 'phase-twist';
export const PRESETS: Preset[] = ['gaussian', 'two-bumps', 'box', 'exp-abs', 'phase-twist'];
export type Show = 'reim' | 'density' | 'both';
export const SHOWS: Show[] = ['reim', 'density', 'both'];
export type FKind = 'x2' | 'abs' | 'x3';
export const FKINDS: FKind[] = ['x2', 'abs', 'x3'];
export const F_OF: Record<FKind, (x: number) => number> = {
  x2: (x) => x * x,
  abs: (x) => Math.abs(x),
  x3: (x) => x * x * x,
};

export const isPreset = (v: unknown): v is Preset => typeof v === 'string' && (PRESETS as string[]).includes(v);
export const isShow = (v: unknown): v is Show => typeof v === 'string' && (SHOWS as string[]).includes(v);
export const isFKind = (v: unknown): v is FKind => typeof v === 'string' && (FKINDS as string[]).includes(v);

/** the drawn window is [−VIEW, VIEW] in L₀ */
export const VIEW = 8;
/** the integrals run over [−LIM, LIM], far past every tail */
export const LIM = 60;

export const SIGMA = { min: 0.3, max: 2, step: 0.05, def: 1 };
export const X0 = { min: -3, max: 3, step: 0.1, def: 0 };
export const K0 = { min: -6, max: 6, step: 0.1, def: 2 };
export const SEP = { min: 0, max: 6, step: 0.1, def: 4 };
/** the least width of [a, b] */
export const MIN_GAP = 0.05;
export const AB = { step: 0.05 };

export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

export interface Params {
  preset: Preset;
  sigma: number;
  x0: number;
  k0: number;
  sep: number;
}

/** everything the figure shows */
export interface State extends Params {
  a: number;
  b: number;
  show: Show;
  normalise: boolean;
  f: FKind;
}

export function clampParams(p: Params): Params {
  return {
    preset: p.preset,
    sigma: clamp(p.sigma, SIGMA.min, SIGMA.max),
    x0: clamp(p.x0, X0.min, X0.max),
    k0: clamp(p.k0, K0.min, K0.max),
    sep: clamp(p.sep, SEP.min, SEP.max),
  };
}

/** a and b inside the window, a < b by at least MIN_GAP; `keep` is the handle that stays put when they collide */
export function clampInterval(a: number, b: number, keep: 'a' | 'b' | null = null): [number, number] {
  let lo = clamp(a, -VIEW, VIEW);
  let hi = clamp(b, -VIEW, VIEW);
  if (hi - lo < MIN_GAP) {
    if (keep === 'a') hi = Math.min(VIEW, lo + MIN_GAP);
    else if (keep === 'b') lo = Math.max(-VIEW, hi - MIN_GAP);
    else {
      const mid = (lo + hi) / 2;
      lo = mid - MIN_GAP / 2;
      hi = mid + MIN_GAP / 2;
    }
    if (hi > VIEW) {
      hi = VIEW;
      lo = VIEW - MIN_GAP;
    }
    if (lo < -VIEW) {
      lo = -VIEW;
      hi = -VIEW + MIN_GAP;
    }
  }
  return [lo, hi];
}

export function clampState(s: State): State {
  const [a, b] = clampInterval(s.a, s.b);
  return { ...s, ...clampParams(s), a, b };
}

// ----- the wave function

const gauss = (x: number, c: number, sigma: number) => Math.exp(-((x - c) * (x - c)) / (4 * sigma * sigma));

/** the unnormalised ψ(x) = [Re, Im] */
export function psiRaw(p: Params, x: number): [number, number] {
  const { sigma, x0 } = p;
  switch (p.preset) {
    case 'gaussian':
      return [gauss(x, x0, sigma), 0];
    case 'two-bumps':
      return [gauss(x, x0 - p.sep / 2, sigma) + gauss(x, x0 + p.sep / 2, sigma), 0];
    case 'box':
      return [Math.abs(x - x0) < sigma * Math.sqrt(3) ? 1 : 0, 0];
    case 'exp-abs':
      return [Math.exp(-Math.abs(x - x0) / (sigma * Math.SQRT2)), 0];
    case 'phase-twist': {
      const g = gauss(x, x0, sigma);
      return [g * Math.cos(p.k0 * x), g * Math.sin(p.k0 * x)];
    }
  }
}

export const densityRaw = (p: Params, x: number) => {
  const [re, im] = psiRaw(p, x);
  return re * re + im * im;
};

/** x where |ψ|² has a kink or a jump: the quadrature splits there */
export function breakPoints(p: Params): number[] {
  if (p.preset === 'box') return [p.x0 - p.sigma * Math.sqrt(3), p.x0 + p.sigma * Math.sqrt(3)];
  if (p.preset === 'exp-abs') return [p.x0];
  return [];
}

// ----- quadrature

const GL5_X = [0, 0.5384693101056831, -0.5384693101056831, 0.906179845938664, -0.906179845938664];
const GL5_W = [0.5688888888888889, 0.47862867049936647, 0.47862867049936647, 0.23692688505618908, 0.23692688505618908];
const PANEL = 0.2;

/** ∫ₗₒ^ₕᵢ f dx by 5-point Gauss–Legendre on panels of at most PANEL, split at `breaks` */
export function integrate(f: (x: number) => number, lo: number, hi: number, breaks: number[] = []): number {
  if (!(hi > lo)) return 0;
  const pts = [lo, ...breaks.filter((x) => x > lo && x < hi).sort((u, v) => u - v), hi];
  let sum = 0;
  for (let s = 0; s + 1 < pts.length; s++) {
    const u = pts[s]!;
    const v = pts[s + 1]!;
    const n = Math.max(1, Math.ceil((v - u) / PANEL));
    const h = (v - u) / n;
    for (let i = 0; i < n; i++) {
      const mid = u + (i + 0.5) * h;
      let acc = 0;
      for (let q = 0; q < 5; q++) acc += GL5_W[q]! * f(mid + 0.5 * h * GL5_X[q]!);
      sum += 0.5 * h * acc;
    }
  }
  return sum;
}

/** the quantities that do not depend on [a, b] (computed once per shape) */
export interface Moments {
  /** N = ∫|ψ|² of the unnormalised ψ */
  N: number;
  mean: number;
  dx: number;
  /** ⟨f(x)⟩ for each f, with the weight |ψ|²/N */
  f: Record<FKind, number>;
}

export function moments(p: Params): Moments {
  const br = breakPoints(p);
  const w = (x: number) => densityRaw(p, x);
  const N = integrate(w, -LIM, LIM, br);
  const m1 = integrate((x) => x * w(x), -LIM, LIM, br) / N;
  const m2 = integrate((x) => x * x * w(x), -LIM, LIM, br) / N;
  const f = {} as Record<FKind, number>;
  for (const k of FKINDS) f[k] = integrate((x) => F_OF[k](x) * w(x), -LIM, LIM, br) / N;
  return { N, mean: m1, dx: Math.sqrt(Math.max(0, m2 - m1 * m1)), f };
}

/** ∫ₐᵇ|ψ|² of the unnormalised ψ */
export function rawProb(p: Params, a: number, b: number): number {
  return integrate((x) => densityRaw(p, x), a, b, breakPoints(p));
}

export interface Readouts {
  /** ∫ₐᵇ|ψ|² of the ψ on screen (a probability only when normalised) */
  prob: number;
  /** ∫ₐᵇ|ψ|² / N: the probability of the normalised state, whatever is drawn */
  probNormalised: number;
  /** ∫|ψ|² of the ψ on screen: 1 when normalised */
  norm: number;
  /** the constant 1/√N that normalises ψ */
  nconst: number;
  mean: number;
  dx: number;
  meanf: number;
}

export function readouts(s: State, m: Moments): Readouts {
  const raw = rawProb(s, s.a, s.b);
  const scale = s.normalise ? 1 / m.N : 1;
  return {
    prob: raw * scale,
    probNormalised: raw / m.N,
    norm: s.normalise ? 1 : m.N,
    nconst: 1 / Math.sqrt(m.N),
    mean: m.mean,
    dx: m.dx,
    meanf: m.f[s.f],
  };
}

// ----- tasks

export const TASK_IDS = ['half', 'same-density', 'normalise'];

/** the tolerance of `half` */
export const HALF_TOL = 0.01;
/** how far the learner must move k₀ in `same-density` */
export const K0_MOVE = 1;

export interface TaskContext {
  /** k₀ when the state was last set by the props, a step or a reset */
  k0Anchor: number;
  /** the state before the learner's move */
  prev: State;
}

/** A task's condition after the learner's move. The figure ticks it only through `TaskGate` (below). */
export function taskDone(id: string, s: State, r: Readouts, ctx: TaskContext): boolean {
  switch (id) {
    case 'half':
      return s.preset === 'two-bumps' && s.normalise && Math.abs(r.probNormalised - 0.5) <= HALF_TOL;
    case 'same-density':
      return s.preset === 'phase-twist' && Math.abs(s.k0 - ctx.k0Anchor) >= K0_MOVE - 1e-9;
    case 'normalise':
      // the move itself: from the unnormalised ψ to the normalised one
      return !ctx.prev.normalise && s.normalise;
    default:
      return false;
  }
}

/**
 * Which parameters a task is about. A task may tick only after the learner changed one of them, and only while its
 * value differs from the one the last text step set: a step, a reset and the initial props never tick a task.
 * (The same rule as `TaskGate` in `bloch-model.ts`, over this figure's state.)
 */
export type TaskGroup = 'interval' | 'k0' | 'normalise';
const GROUP_OF: Record<string, TaskGroup> = { half: 'interval', 'same-density': 'k0', normalise: 'normalise' };
const GROUPS: TaskGroup[] = ['interval', 'k0', 'normalise'];
export const taskGroup = (id: string): TaskGroup | null => GROUP_OF[id] ?? null;

export function groupKey(s: State, g: TaskGroup): string {
  if (g === 'interval') return `${s.a.toFixed(6)}|${s.b.toFixed(6)}`;
  if (g === 'k0') return s.k0.toFixed(6);
  return String(s.normalise);
}

export class TaskGate {
  private touched = new Set<TaskGroup>();
  private base: State | null = null;
  /** a text step set this state: nothing the learner did before counts any more */
  step(s: State) {
    this.touched.clear();
    this.base = s;
  }
  reset() {
    this.touched.clear();
    this.base = null;
  }
  /** the learner moved from `prev` to `next` */
  learner(prev: State, next: State) {
    for (const g of GROUPS) if (groupKey(prev, g) !== groupKey(next, g)) this.touched.add(g);
  }
  /** may task `id` tick in state `s`? */
  allows(id: string, s: State): boolean {
    const g = taskGroup(id);
    if (!g || !this.touched.has(g)) return false;
    return !this.base || groupKey(s, g) !== groupKey(this.base, g);
  }
}

// ----- text

/** a number with `d` decimals and the true minus sign */
export const fmt = (x: number, d = 3) => {
  const s = (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x).toFixed(d);
  return s.replace('-', '−');
};
