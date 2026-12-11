/**
 * PacketTunnel model (lesson 6.3): a Gaussian wave packet colliding with a rectangular potential barrier
 * V(x) = V₀ on [0, a] (0 outside), evolved by the split-operator propagator of src/physics/packet.ts,
 * compared against the exact monochromatic plane-wave transmission T(⟨H⟩) of src/physics/scatter.ts.
 * Nothing here re-implements the propagator, the energy or the transfer matrix: they come from the engine.
 *
 * UNITS. ħ = m = 1 and an arbitrary length L₀ (the engine's): x, a, σ in L₀; p₀ in ħ/L₀; E, V₀ in ħ²/(mL₀²);
 * t in mL₀²/ħ.
 *
 * GRID AND FRAME BUDGET. N = 512 points (≤ 1024) on [−16, 16), dx = 1/16, so k_max = π/dx ≈ 50 lies far above every
 * packet this figure makes (p₀ + 5/(2σ) ≤ 3.5 + 4.2). The time step is dt = 0.01, recording one sample (P_left, P_in,
 * P_right, norm, and a Float32 snapshot of ψ) every SAMPLE_STEPS = 2 steps (SAMPLE_DT = 0.02). Each cell [xⱼ − dx/2,
 * xⱼ + dx/2] is fractionally weighted across (−∞, 0), [0, a] and (a, ∞) so that the discrete barrier has exact area
 * V₀·a centred at a/2 and P_left + P_in + P_right = norm identically to round-off. Absorbing layers at |x| > 13
 * (width 3, strength 4) prevent periodic wrap-around; the norm read-out flags absorption once norm < 0.9995.
 */

import {
  createPropagator,
  energy,
  gaussianPacket,
  makePeriodicGrid,
  type PeriodicGrid,
  type Propagator,
  type Wavefunction,
} from '~/physics/packet';
import { RT, rectProfile } from '~/physics/scatter';

// ----- constants

export const N = 512;
export const XMIN = -16;
export const XMAX = 16;
export const DX = (XMAX - XMIN) / N;
export const DT = 0.01;
export const SAMPLE_STEPS = 2;
export const SAMPLE_DT = DT * SAMPLE_STEPS;
export const STEPS_PER_FRAME = 8;
/** the part of x the figure draws (strictly inside the non-absorbing region |x| < 13) */
export const VIEW: [number, number] = [-12, 12];
const ABSORBER = { width: 3, strength: 4 };

export interface Params {
  V0: number;
  a: number;
  p0: number;
  sigma: number;
  x0: number;
}

export const RANGES = {
  V0: [0.5, 8.0],
  a: [0.2, 3.0],
  p0: [0.8, 3.5],
  sigma: [0.6, 2.5],
  x0: [-9.0, -3.0],
} as const;

export const DEFAULTS: Params = {
  V0: 3.0,
  a: 1.0,
  p0: 2.0,
  sigma: 1.2,
  x0: -6.0,
};

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

export function clampParams(p: Params): Params {
  return {
    V0: clamp(p.V0, ...RANGES.V0),
    a: clamp(p.a, ...RANGES.a),
    p0: clamp(p.p0, ...RANGES.p0),
    sigma: clamp(p.sigma, ...RANGES.sigma),
    x0: clamp(p.x0, ...RANGES.x0),
  };
}

// ----- barrier geometry and kinematics

/** fraction of the cell [x − dx/2, x + dx/2] lying inside [lo, hi] */
export function cellOverlap(x: number, dx: number, lo: number, hi: number): number {
  const left = Math.max(x - 0.5 * dx, lo);
  const right = Math.min(x + 0.5 * dx, hi);
  return right > left ? (right - left) / dx : 0;
}

/** cell-averaged rectangular barrier V₀ on [0, a] so the discrete barrier has exact area V₀·a and centre a/2 */
export function barrierV(V0: number, a: number, dx = DX): (x: number) => number {
  return (x: number) => (V0 === 0 ? 0 : V0 * cellOverlap(x, dx, 0, a));
}

/** collision completion time (|x₀| + a + 2) / p₀ */
export function tCollideOf(p: Params): number {
  return (Math.abs(p.x0) + p.a + 2) / Math.max(p.p0, 0.8);
}

/** length of the time axis (multiple of SAMPLE_DT), always past tCollide for every point in RANGES */
export function tMaxOf(p: Params): number {
  const raw = (Math.abs(p.x0) + p.a + 4.5) / Math.max(p.p0, 0.8);
  const rounded = Math.round(raw / SAMPLE_DT) * SAMPLE_DT;
  return clamp(rounded, 4, 20);
}

export const sampleCount = (p: Params) => Math.round(tMaxOf(p) / SAMPLE_DT) + 1;
/** index of the sample at time t (nearest, within the axis) */
export const indexOfT = (t: number, tMax: number) => Math.round(clamp(t, 0, tMax) / SAMPLE_DT + 1e-9);

// ----- the run: lazily extended evolution with its history

export interface Sample {
  t: number;
  Pleft: number;
  Pin: number;
  Pright: number;
  norm: number;
}

export class Run {
  readonly params: Params;
  readonly grid: PeriodicGrid;
  readonly tMax: number;
  readonly tCollide: number;
  readonly count: number;
  /** ⟨H⟩ at t = 0 from the engine */
  readonly energy0: number;
  /** exact monochromatic plane-wave transmission and reflection at E = ⟨H⟩ from src/physics/scatter.ts */
  readonly Tmono: number;
  readonly Rmono: number;
  private readonly prop: Propagator;
  private readonly psi: Wavefunction;
  private readonly wLeft: Float64Array;
  private readonly wIn: Float64Array;
  private readonly wRight: Float64Array;
  private readonly sLeft: Float64Array;
  private readonly sIn: Float64Array;
  private readonly sRight: Float64Array;
  private readonly sNorm: Float64Array;
  private readonly snapRe: Float32Array[] = [];
  private readonly snapIm: Float32Array[] = [];
  /** index of the last recorded sample */
  reached = -1;

  constructor(p: Params) {
    this.params = p;
    this.tMax = tMaxOf(p);
    this.tCollide = tCollideOf(p);
    this.count = sampleCount(p);
    this.grid = makePeriodicGrid(XMIN, XMAX, N);
    const V = barrierV(p.V0, p.a, this.grid.dx);
    this.prop = createPropagator(this.grid, V, DT, { absorber: ABSORBER });
    this.psi = gaussianPacket(this.grid, { x0: p.x0, p0: p.p0, sigma: p.sigma });
    this.energy0 = energy(this.grid, this.psi, V);
    const mono = RT(rectProfile(p.V0, p.a), this.energy0);
    this.Tmono = mono.T;
    this.Rmono = mono.R;

    this.wLeft = new Float64Array(this.grid.n);
    this.wIn = new Float64Array(this.grid.n);
    this.wRight = new Float64Array(this.grid.n);
    for (let j = 0; j < this.grid.n; j++) {
      const x = this.grid.x[j]!;
      const wl = cellOverlap(x, this.grid.dx, -Infinity, 0);
      const wi = cellOverlap(x, this.grid.dx, 0, p.a);
      this.wLeft[j] = wl;
      this.wIn[j] = wi;
      this.wRight[j] = Math.max(0, 1 - wl - wi);
    }

    this.sLeft = new Float64Array(this.count);
    this.sIn = new Float64Array(this.count);
    this.sRight = new Float64Array(this.count);
    this.sNorm = new Float64Array(this.count);
    this.record();
  }

  private record() {
    const i = this.reached + 1;
    let pl = 0;
    let pi = 0;
    let pr = 0;
    const re = this.psi.re;
    const im = this.psi.im;
    const dx = this.grid.dx;
    for (let j = 0; j < this.grid.n; j++) {
      const d = re[j]! * re[j]! + im[j]! * im[j]!;
      pl += d * this.wLeft[j]!;
      pi += d * this.wIn[j]!;
      pr += d * this.wRight[j]!;
    }
    this.sLeft[i] = pl * dx;
    this.sIn[i] = pi * dx;
    this.sRight[i] = pr * dx;
    this.sNorm[i] = (pl + pi + pr) * dx;
    this.snapRe[i] = Float32Array.from(re);
    this.snapIm[i] = Float32Array.from(im);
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
    return {
      t: i * SAMPLE_DT,
      Pleft: this.sLeft[i]!,
      Pin: this.sIn[i]!,
      Pright: this.sRight[i]!,
      norm: this.sNorm[i]!,
    };
  }

  snapshot(i: number): { re: Float32Array; im: Float32Array } {
    return { re: this.snapRe[i]!, im: this.snapIm[i]! };
  }

  /** series of recorded samples 0…reached (views, no copy) */
  series() {
    return { Pleft: this.sLeft, Pin: this.sIn, Pright: this.sRight, norm: this.sNorm, n: this.reached + 1 };
  }
}

// ----- state of the figure

export interface State extends Params {
  showRe: boolean;
  t: number;
  playing: boolean;
}

export function normState(s: State): State {
  const c = clampParams(s);
  const tMax = tMaxOf(c);
  return { ...s, ...c, t: clamp(s.t, 0, tMax) };
}

export const physKey = (p: Params) => [p.V0, p.a, p.p0, p.sigma, p.x0].join('|');
export const sameRun = (a: Params, b: Params) => physKey(a) === physKey(b);

// ----- tasks

export const TASK_IDS = ['tunnel-through', 'suppress-tunnel', 'above-barrier-reflect'] as const;
export type TaskId = (typeof TASK_IDS)[number];

/** parameter groups: a task may tick only after the learner changes one of its relevant parameters */
export type TaskGroup = 'barrier' | 'suppress' | 'energy';

const GROUP_OF: Record<string, TaskGroup> = {
  'tunnel-through': 'barrier',
  'suppress-tunnel': 'suppress',
  'above-barrier-reflect': 'energy',
};
const GROUPS: TaskGroup[] = ['barrier', 'suppress', 'energy'];
export const taskGroup = (id: string): TaskGroup | null => GROUP_OF[id] ?? null;

export function groupKey(p: Params, g: TaskGroup): string {
  if (g === 'barrier') return `${p.a.toFixed(4)}|${p.V0.toFixed(4)}|${p.p0.toFixed(4)}`;
  if (g === 'suppress') return `${p.a.toFixed(4)}|${p.V0.toFixed(4)}`;
  return `${p.p0.toFixed(4)}|${p.V0.toFixed(4)}`;
}

/**
 * Same task-gating rule as PacketGate: a task ticks only after the learner changed a relevant parameter to a value
 * different from the one the last step, reset or initial state set; ▶ and time advancing alone never count.
 */
export class PacketTunnelGate {
  private touched = new Set<TaskGroup>();
  private base: Params | null = null;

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
  V0: number;
  a: number;
  p0: number;
  E: number;
  t: number;
  tCollide: number;
  Pleft: number;
  Pright: number;
  base: Params | null;
}

export function taskHolds(id: string, f: TaskFacts): boolean {
  if (f.t < f.tCollide - 1e-9) return false;
  switch (id) {
    case 'tunnel-through':
      return f.E < f.V0 && f.Pright > 0.02;
    case 'suppress-tunnel':
      return f.base !== null && (f.a > f.base.a || f.V0 > f.base.V0) && f.E < f.V0 && f.Pright < 0.005;
    case 'above-barrier-reflect':
      return f.base !== null && (f.p0 > f.base.p0 || f.V0 < f.base.V0) && f.E > f.V0 && f.Pleft > 0.02;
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

/** fixed places, no trimming (e.g. norm "1.000", probabilities "0.207") */
export const fixed = (v: number, d = 3) => v.toFixed(d).replace('-', MINUS);
