/**
 * PacketLab model (lessons 4.3-4.5): a Gaussian wave packet evolved by the split-operator propagator of
 * src/physics/packet.ts in a chosen potential, with the classical trajectory of the same initial ⟨x⟩, ⟨p⟩ beside it.
 * Nothing here re-implements the propagator, the moments or the Gaussian: they come from the engine.
 *
 * UNITS. ħ = m = 1 and an arbitrary length L₀ (the engine's): x in L₀, p in ħ/L₀, t in mL₀²/ħ, V and E in ħ²/mL₀².
 * Potentials: free V = 0; force V = −F·x; harmonic V = ½ω²x²; quartic V = ½ω²x² + ¼λx⁴ (an anharmonic oscillator);
 * double well V = −½ω²x² + ¼λx⁴ (minima at ±ω/√λ). The classical trajectory is the Newton equation x'' = −V'(x) from
 * x(0) = ⟨x⟩(0), p(0) = ⟨p⟩(0), integrated by RK4 at a step much finer than the sampling.
 *
 * GRID AND FRAME BUDGET. N = 512 points (≤ 1024) on [−16, 16), dx = 1/16, so the engine's k_max = π/dx ≈ 50 lies far
 * above every packet this figure can make (|p₀| + 5/(2σ) ≤ 4 + 6.3). The time step is dt = 0.01, and the figure records
 * one sample (⟨x⟩, ⟨p⟩, Δx, Δp, norm and a snapshot of ψ) every SAMPLE_STEPS = 2 steps, i.e. every SAMPLE_DT = 0.02. One
 * split-operator step is two 512-point FFTs and a few phase products (about 0.05-0.1 ms on a current machine), a sample
 * adds the FFT of `moments`. A running animation therefore integrates STEPS_PER_FRAME ≤ 8 small steps per frame
 * (the play speed is tMax/10 per second, which is 2-4 steps at 60 Hz) and the work of one frame, whatever the learner
 * did (a jump of the t slider included), is capped by a wall-clock budget (`Run.ensure`), so a frame stays well within
 * 16 ms; if the budget ends before the requested time is reached, the figure shows the last computed sample and
 * continues on the next frame. The edges absorb (W up to 4 over the 3 L₀ at each end, applied by the engine), so no packet wraps
 * around the periodic grid; the norm read-out says so when the packet reaches them.
 *
 * RANGES. σ ∈ [0.4, 1.5]: the time slider has a resolution of 0.02, and the task window ±2% of √3τ (τ = 2σ²) holds a
 * multiple of 0.02 for every σ ≥ 0.38.
 */

import {
  createPropagator,
  gaussianPacket,
  makePeriodicGrid,
  moments,
  freeWidth,
  type PeriodicGrid,
  type Propagator,
  type Wavefunction,
} from '~/physics/packet';

// ----- constants

export const N = 512;
export const XMIN = -16;
export const XMAX = 16;
export const DT = 0.01;
export const SAMPLE_STEPS = 2;
export const SAMPLE_DT = DT * SAMPLE_STEPS;
export const STEPS_PER_FRAME = 8;
/** the part of x the figure draws */
export const VIEW: [number, number] = [-10, 10];
const ABSORBER = { width: 3, strength: 4 };
const MAX_T = 30;

export const MODE_IDS = ['free', 'ehrenfest'] as const;
export type ModeId = (typeof MODE_IDS)[number];
export const POTENTIAL_IDS = ['free', 'force', 'harmonic', 'quartic', 'double-well'] as const;
export type PotentialId = (typeof POTENTIAL_IDS)[number];
export const BOTTOM_IDS = ['x', 'p', 'dx'] as const;
export type BottomId = (typeof BOTTOM_IDS)[number];

export const POTENTIAL_LABEL: Record<PotentialId, string> = {
  free: 'חלקיק חופשי',
  force: 'כוח קבוע',
  harmonic: 'אוסצילטור הרמוני',
  quartic: 'אוסצילטור עם איבר רביעי',
  'double-well': 'בור כפול',
};

export interface Params {
  potential: PotentialId;
  sigma: number;
  x0: number;
  p0: number;
  F: number;
  omega: number;
  lambda: number;
}

export const RANGES = {
  sigma: [0.4, 1.5],
  x0: [-6, 6],
  p0: [-4, 4],
  F: [-1.5, 1.5],
  omega: [0.3, 2],
  lambda: [0.02, 0.6],
} as const;

export const DEFAULTS: Record<PotentialId, Params> = {
  free: { potential: 'free', sigma: 0.8, x0: -4, p0: 2, F: 1, omega: 1, lambda: 0.3 },
  force: { potential: 'force', sigma: 0.6, x0: 0, p0: 0, F: 1, omega: 1, lambda: 0.3 },
  harmonic: { potential: 'harmonic', sigma: 0.7, x0: 2, p0: 0, F: 1, omega: 1, lambda: 0.3 },
  quartic: { potential: 'quartic', sigma: 0.5, x0: 2, p0: 0, F: 1, omega: 1, lambda: 0.3 },
  'double-well': { potential: 'double-well', sigma: 0.5, x0: -1.5, p0: 0, F: 1, omega: 1, lambda: 0.25 },
};

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

export function clampParams(p: Params): Params {
  return {
    potential: p.potential,
    sigma: clamp(p.sigma, ...RANGES.sigma),
    x0: clamp(p.x0, ...RANGES.x0),
    p0: clamp(p.p0, ...RANGES.p0),
    F: clamp(p.F, ...RANGES.F),
    omega: clamp(p.omega, ...RANGES.omega),
    lambda: clamp(p.lambda, ...RANGES.lambda),
  };
}

/** the potential belonging to a mode: `free` mode is the free potential, `ehrenfest` any of the others */
export function potentialFor(mode: ModeId, potential: PotentialId): PotentialId {
  if (mode === 'free') return 'free';
  return potential === 'free' ? 'harmonic' : potential;
}

// ----- potentials and classical motion

export interface Field {
  V: (x: number) => number;
  /** force −V'(x) */
  force: (x: number) => number;
}

export function fieldOf(p: Params): Field {
  const { F, omega: w, lambda: l } = p;
  switch (p.potential) {
    case 'free':
      return { V: () => 0, force: () => 0 };
    case 'force':
      return { V: (x) => -F * x, force: () => F };
    case 'harmonic':
      return { V: (x) => 0.5 * w * w * x * x, force: (x) => -w * w * x };
    case 'quartic':
      return { V: (x) => 0.5 * w * w * x * x + 0.25 * l * x ** 4, force: (x) => -w * w * x - l * x ** 3 };
    case 'double-well':
      return { V: (x) => -0.5 * w * w * x * x + 0.25 * l * x ** 4, force: (x) => w * w * x - l * x ** 3 };
  }
}

/** x_cl and p_cl at t = i·SAMPLE_DT, i = 0…count−1, by RK4 with 4 sub-steps per sample */
export function classicalTrajectory(p: Params, count: number): { x: Float64Array; p: Float64Array } {
  const f = fieldOf(p).force;
  const xs = new Float64Array(count);
  const ps = new Float64Array(count);
  let x = p.x0;
  let q = p.p0;
  const h = SAMPLE_DT / 4;
  for (let i = 0; i < count; i++) {
    xs[i] = x;
    ps[i] = q;
    for (let s = 0; s < 4; s++) {
      const k1x = q;
      const k1p = f(x);
      const k2x = q + 0.5 * h * k1p;
      const k2p = f(x + 0.5 * h * k1x);
      const k3x = q + 0.5 * h * k2p;
      const k3p = f(x + 0.5 * h * k2x);
      const k4x = q + h * k3p;
      const k4p = f(x + h * k3x);
      x += (h / 6) * (k1x + 2 * k2x + 2 * k3x + k4x);
      q += (h / 6) * (k1p + 2 * k2p + 2 * k3p + k4p);
    }
  }
  return { x: xs, p: ps };
}

/** free-packet spreading time τ = 2mσ²/ħ */
export const tauOf = (sigma: number) => 2 * sigma * sigma;

/** the length of the time axis: a multiple of SAMPLE_DT */
export function tMaxOf(p: Params): number {
  let t: number;
  switch (p.potential) {
    case 'free':
      t = clamp(2.5 * tauOf(p.sigma), 5, 25);
      break;
    case 'force': {
      // until the classical centre is 9 from the middle (the absorbing layer starts at 13), at least 3, at most 12
      const n = Math.round(12 / SAMPLE_DT);
      const c = classicalTrajectory(p, n + 1);
      let i = 0;
      while (i < n && Math.abs(c.x[i]!) < 9) i++;
      t = clamp(i * SAMPLE_DT, 3, 12);
      break;
    }
    default:
      t = clamp((1.5 * 2 * Math.PI) / p.omega, 4, MAX_T);
  }
  return Math.round(t / SAMPLE_DT) * SAMPLE_DT;
}

export const sampleCount = (p: Params) => Math.round(tMaxOf(p) / SAMPLE_DT) + 1;
/** index of the sample at time t (nearest, within the axis) */
export const indexOfT = (t: number, tMax: number) => Math.round(clamp(t, 0, tMax) / SAMPLE_DT + 1e-9);
/** the period of the harmonic oscillator, the natural length of "one period" in the other bound potentials */
export const periodOf = (p: Params) => (2 * Math.PI) / p.omega;

// ----- the run: a lazily extended evolution with its history

export interface Sample {
  t: number;
  x: number;
  p: number;
  dx: number;
  dp: number;
  norm: number;
}

export class Run {
  readonly params: Params;
  readonly grid: PeriodicGrid;
  readonly tMax: number;
  readonly count: number;
  readonly xcl: Float64Array;
  readonly pcl: Float64Array;
  /** ⟨H⟩ at t = 0 */
  readonly energy0: number;
  private readonly prop: Propagator;
  private readonly psi: Wavefunction;
  private readonly sx: Float64Array;
  private readonly sp: Float64Array;
  private readonly sdx: Float64Array;
  private readonly sdp: Float64Array;
  private readonly snorm: Float64Array;
  private readonly snapRe: Float32Array[] = [];
  private readonly snapIm: Float32Array[] = [];
  /** index of the last recorded sample */
  reached = -1;

  constructor(p: Params) {
    this.params = p;
    this.tMax = tMaxOf(p);
    this.count = sampleCount(p);
    this.grid = makePeriodicGrid(XMIN, XMAX, N);
    const field = fieldOf(p);
    this.prop = createPropagator(this.grid, field.V, DT, { absorber: ABSORBER });
    this.psi = gaussianPacket(this.grid, { x0: p.x0, p0: p.p0, sigma: p.sigma });
    const c = classicalTrajectory(p, this.count);
    this.xcl = c.x;
    this.pcl = c.p;
    this.sx = new Float64Array(this.count);
    this.sp = new Float64Array(this.count);
    this.sdx = new Float64Array(this.count);
    this.sdp = new Float64Array(this.count);
    this.snorm = new Float64Array(this.count);
    this.record();
    this.energy0 = this.meanEnergy(field);
  }

  private meanEnergy(field: Field): number {
    // ⟨H⟩ = ⟨p²⟩/2 + ⟨V⟩ from the moments of the t = 0 state: ⟨p²⟩ = Δp² + ⟨p⟩², ⟨V⟩ on the grid
    const m = moments(this.grid, this.psi);
    let v = 0;
    let w = 0;
    for (let j = 0; j < this.grid.n; j++) {
      const d = this.psi.re[j]! ** 2 + this.psi.im[j]! ** 2;
      v += d * field.V(this.grid.x[j]!);
      w += d;
    }
    return (m.dp * m.dp + m.p * m.p) / 2 + v / w;
  }

  private record() {
    const i = this.reached + 1;
    const m = moments(this.grid, this.psi);
    this.sx[i] = m.x;
    this.sp[i] = m.p;
    this.sdx[i] = m.dx;
    this.sdp[i] = m.dp;
    this.snorm[i] = m.norm;
    this.snapRe[i] = Float32Array.from(this.psi.re);
    this.snapIm[i] = Float32Array.from(this.psi.im);
    this.reached = i;
  }

  /** advance one sample (SAMPLE_STEPS steps of the engine); false at the end of the axis */
  advanceSample(): boolean {
    if (this.reached >= this.count - 1) return false;
    this.prop.evolve(this.psi, SAMPLE_STEPS);
    this.record();
    return true;
  }

  /** extend the history to sample `i`, stopping when `budgetMs` of wall-clock time is spent; returns the last sample */
  ensure(i: number, budgetMs: number, now: () => number = () => performance.now()): number {
    const target = Math.min(i, this.count - 1);
    const t0 = now();
    while (this.reached < target) {
      this.advanceSample();
      if (now() - t0 > budgetMs) break;
    }
    return this.reached;
  }

  /** evolve to sample `i` with no time limit (tests) */
  runTo(i: number) {
    while (this.reached < Math.min(i, this.count - 1)) this.advanceSample();
  }

  sample(i: number): Sample {
    return { t: i * SAMPLE_DT, x: this.sx[i]!, p: this.sp[i]!, dx: this.sdx[i]!, dp: this.sdp[i]!, norm: this.snorm[i]! };
  }

  /** |⟨x⟩ − x_cl| at sample i */
  gap(i: number): number {
    return Math.abs(this.sx[i]! - this.xcl[i]!);
  }

  /** the largest gap over samples 0…i */
  maxGap(i: number): number {
    let g = 0;
    for (let k = 0; k <= i; k++) g = Math.max(g, this.gap(k));
    return g;
  }

  snapshot(i: number): { re: Float32Array; im: Float32Array } {
    return { re: this.snapRe[i]!, im: this.snapIm[i]! };
  }

  /** series of recorded samples 0…reached (views, no copy) */
  series() {
    return { x: this.sx, p: this.sp, dx: this.sdx, dp: this.sdp, n: this.reached + 1 };
  }
}

/** the free width the figure compares with: σ√(1 + (t/τ)²), from the engine */
export const widthAt = (sigma: number, t: number) => freeWidth(sigma, t);

// ----- state of the figure

export interface State extends Params {
  mode: ModeId;
  bottom: BottomId;
  showRe: boolean;
  t: number;
  playing: boolean;
}

/** every field in its range and the potential matched to the mode; t on the axis of the (new) potential */
export function normState(s: State): State {
  const c = clampParams({ ...s, potential: potentialFor(s.mode, s.potential) });
  const tMax = tMaxOf(c);
  return { ...s, ...c, t: clamp(s.t, 0, tMax) };
}

export const physKey = (p: Params) => [p.potential, p.sigma, p.x0, p.p0, p.F, p.omega, p.lambda].join('|');

/** the run needs recomputing when this differs (a parameter or the potential changed) */
export const sameRun = (a: Params, b: Params) => physKey(a) === physKey(b);

// ----- tasks

export const TASK_IDS = ['spread-double', 'narrow-fast', 'ehrenfest-exact', 'ehrenfest-fails', 'force-drift'] as const;
export type TaskId = (typeof TASK_IDS)[number];

/** what a task is about: it may tick only after the learner changed one of these */
export type TaskGroup = 'sigma' | 'start' | 'force';
const GROUP_OF: Record<string, TaskGroup> = {
  'spread-double': 'sigma',
  'narrow-fast': 'sigma',
  'ehrenfest-exact': 'start',
  'ehrenfest-fails': 'sigma',
  'force-drift': 'force',
};
const GROUPS: TaskGroup[] = ['sigma', 'start', 'force'];
export const taskGroup = (id: string): TaskGroup | null => GROUP_OF[id] ?? null;

export function groupKey(p: Params, g: TaskGroup): string {
  if (g === 'sigma') return p.sigma.toFixed(4);
  if (g === 'start') return `${p.x0.toFixed(4)}|${p.p0.toFixed(4)}`;
  return p.F.toFixed(4);
}

/**
 * The same rule as `TaskGate` of bloch-model.ts (a task ticks only after the learner changed a parameter it is about, to
 * a value different from the one the last step, the reset or the first state set; ▶ and time advancing never count),
 * over this figure's parameters: the BlochSphere class is typed on that figure's state and its groups.
 */
export class PacketGate {
  private touched = new Set<TaskGroup>();
  private base: Params | null = null;
  /** a text step, a change of potential or the initial state: nothing the learner did before counts any more */
  step(p: Params) {
    this.touched.clear();
    this.base = p;
  }
  reset() {
    this.touched.clear();
    this.base = null;
  }
  baseline(): Params | null {
    return this.base;
  }
  /** the learner moved from `prev` to `next` */
  learner(prev: Params, next: Params) {
    for (const g of GROUPS) if (groupKey(prev, g) !== groupKey(next, g)) this.touched.add(g);
  }
  allows(id: string, p: Params): boolean {
    const g = taskGroup(id);
    if (!g || !this.touched.has(g)) return false;
    return !this.base || groupKey(p, g) !== groupKey(this.base, g);
  }
}

export interface TaskFacts {
  potential: PotentialId;
  sigma: number;
  /** σ of the baseline the gate holds (null: none yet) */
  baseSigma: number | null;
  F: number;
  omega: number;
  t: number;
  playing: boolean;
  /** the largest |⟨x⟩ − x_cl| over the samples up to t */
  maxGap: number;
}

export function taskHolds(id: string, f: TaskFacts): boolean {
  switch (id) {
    case 'spread-double': {
      const t2 = Math.sqrt(3) * tauOf(f.sigma);
      return f.potential === 'free' && !f.playing && f.t >= 0.98 * t2 && f.t <= 1.02 * t2;
    }
    case 'narrow-fast':
      return f.potential === 'free' && f.baseSigma !== null && f.sigma < f.baseSigma && f.t >= 2 * tauOf(f.sigma);
    case 'ehrenfest-exact':
      return f.potential === 'harmonic' && f.t >= (2 * Math.PI) / f.omega - 1e-9 && f.maxGap < 1e-3;
    case 'ehrenfest-fails':
      return (f.potential === 'quartic' || f.potential === 'double-well') && f.baseSigma !== null && f.sigma > f.baseSigma && f.maxGap > 0.2;
    case 'force-drift':
      return f.potential === 'force' && f.F !== 0 && f.t > 2;
    default:
      return false;
  }
}

// ----- formatting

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
