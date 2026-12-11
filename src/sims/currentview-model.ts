/**
 * Pure model of the CurrentView figure (lesson 6.1): a 1D wave function ψ(x, t) and its probability current
 * j(x) = (ħ/m) Im(ψ* ψ') in engine units ħ = m = 1 (x in L₀, k and κ in 1/L₀, t in mL₀²/ħ, j in ħ/(mL₀²)).
 *
 * Presets (exact closed forms, verified numerically against `probabilityCurrent` in `src/physics/scatter.ts`):
 *   plane       ψ(x, t) = A e^{i(kx − ωt)},                  ω = k²/2,  j = kA²,          |ψ|² = A²
 *   standing    ψ(x, t) = A e^{i(φ − ωt)} cos(kx),           ω = k²/2,  j = 0,            |ψ|² = A² cos²(kx)
 *   counter     ψ(x, t) = (A e^{ikx} + B e^{−ikx}) e^{−iωt}, ω = k²/2,  j = k(A² − B²),   |ψ|² = A² + B² + 2AB cos(2kx)
 *   evanescent  ψ(x)    = C e^{−κx} + D e^{iθ} e^{κx},       static,    j = 2κCD sin(θ),  |ψ|² = C²e^{−2κx} + D²e^{2κx} + 2CD cos(θ)
 */

export type Preset = 'plane' | 'standing' | 'counter' | 'evanescent';
export const PRESETS: Preset[] = ['plane', 'standing', 'counter', 'evanescent'];

export type Show = 'reim' | 'density' | 'both';
export const SHOWS: Show[] = ['reim', 'density', 'both'];

export const isPreset = (v: unknown): v is Preset => typeof v === 'string' && (PRESETS as string[]).includes(v);
export const isShow = (v: unknown): v is Show => typeof v === 'string' && (SHOWS as string[]).includes(v);

export const K_RANGE = { min: -4, max: 4, step: 0.1, def: 2 };
export const A_RANGE = { min: 0, max: 2, step: 0.05, def: 1 };
export const B_RANGE = { min: 0, max: 2, step: 0.05, def: 0.5 };
export const PHI_RANGE = { min: 0, max: 2 * Math.PI, def: 0 };
export const KAPPA_RANGE = { min: 0.2, max: 2.0, step: 0.05, def: 0.8 };
export const C_RANGE = { min: 0.2, max: 1.5, step: 0.05, def: 1 };
export const D_RANGE = { min: 0, max: 1.5, step: 0.05, def: 0 };
export const THETA_RANGE = { min: -Math.PI, max: Math.PI, def: Math.PI / 2 };
export const T_MAX = 4 * Math.PI;
export const T_STEP = 0.05;

export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
export const degToRad = (deg: number) => (deg * Math.PI) / 180;
export const radToDeg = (rad: number) => (rad * 180) / Math.PI;

/** spatial window [xmin, xmax] in L₀ */
export function xWindow(preset: Preset): [number, number] {
  return preset === 'evanescent' ? [-2, 2] : [-6, 6];
}

export interface State {
  preset: Preset;
  k: number;
  A: number;
  B: number;
  /** global phase in radians [0, 2π] (standing) */
  phi: number;
  /** decay constant κ in 1/L₀ (evanescent) */
  kappa: number;
  C: number;
  D: number;
  /** relative phase in radians [−π, π] (evanescent) */
  theta: number;
  show: Show;
  t: number;
  playing: boolean;
}

export const DEFAULT_STATE: State = {
  preset: 'plane',
  k: K_RANGE.def,
  A: A_RANGE.def,
  B: B_RANGE.def,
  phi: PHI_RANGE.def,
  kappa: KAPPA_RANGE.def,
  C: C_RANGE.def,
  D: D_RANGE.def,
  theta: THETA_RANGE.def,
  show: 'both',
  t: 0,
  playing: false,
};

export function clampState(s: State): State {
  const preset = isPreset(s.preset) ? s.preset : 'plane';
  return {
    preset,
    k: clamp(s.k, K_RANGE.min, K_RANGE.max),
    A: clamp(s.A, A_RANGE.min, A_RANGE.max),
    B: clamp(s.B, B_RANGE.min, B_RANGE.max),
    phi: clamp(s.phi, PHI_RANGE.min, PHI_RANGE.max),
    kappa: clamp(s.kappa, KAPPA_RANGE.min, KAPPA_RANGE.max),
    C: clamp(s.C, C_RANGE.min, C_RANGE.max),
    D: clamp(s.D, D_RANGE.min, D_RANGE.max),
    theta: clamp(s.theta, THETA_RANGE.min, THETA_RANGE.max),
    show: isShow(s.show) ? s.show : 'both',
    t: clamp(s.t, 0, T_MAX),
    playing: preset === 'evanescent' ? false : Boolean(s.playing),
  };
}

// ----- physics (ħ = m = 1)

/** free-particle dispersion ω = k² / 2 */
export const omegaOf = (k: number) => 0.5 * k * k;

/** exact ψ(x, t) = [Re ψ, Im ψ] */
export function psiAt(s: State, x: number): [number, number] {
  const wt = omegaOf(s.k) * s.t;
  switch (s.preset) {
    case 'plane': {
      const ph = s.k * x - wt;
      return [s.A * Math.cos(ph), s.A * Math.sin(ph)];
    }
    case 'standing': {
      const c = s.A * Math.cos(s.k * x);
      const ph = s.phi - wt;
      return [c * Math.cos(ph), c * Math.sin(ph)];
    }
    case 'counter': {
      const phR = s.k * x - wt;
      const phL = -s.k * x - wt;
      return [s.A * Math.cos(phR) + s.B * Math.cos(phL), s.A * Math.sin(phR) + s.B * Math.sin(phL)];
    }
    case 'evanescent': {
      const em = Math.exp(-s.kappa * x);
      const ep = Math.exp(s.kappa * x);
      return [s.C * em + s.D * Math.cos(s.theta) * ep, s.D * Math.sin(s.theta) * ep];
    }
  }
}

/** exact |ψ(x, t)|² */
export function densityAt(s: State, x: number): number {
  const [re, im] = psiAt(s, x);
  return re * re + im * im;
}

/** exact probability current j(x) (uniform in x and t for all four presets) */
export function currentOf(s: State): number {
  switch (s.preset) {
    case 'plane':
      return s.k * s.A * s.A;
    case 'standing':
      return 0;
    case 'counter':
      return s.k * (s.A * s.A - s.B * s.B);
    case 'evanescent':
      return 2 * s.kappa * s.C * s.D * Math.sin(s.theta);
  }
}

export interface WaveSample {
  xs: Float64Array;
  re: Float64Array;
  im: Float64Array;
  density: Float64Array;
  dx: number;
}

/** sample ψ and |ψ|² on n+1 uniformly spaced points across the preset's window */
export function sampleWave(s: State, n: number): WaveSample {
  const [xmin, xmax] = xWindow(s.preset);
  const dx = (xmax - xmin) / n;
  const xs = new Float64Array(n + 1);
  const re = new Float64Array(n + 1);
  const im = new Float64Array(n + 1);
  const density = new Float64Array(n + 1);
  for (let i = 0; i <= n; i++) {
    const x = xmin + i * dx;
    const [r, m] = psiAt(s, x);
    xs[i] = x;
    re[i] = r;
    im[i] = m;
    density[i] = r * r + m * m;
  }
  return { xs, re, im, density, dx };
}

export interface Readouts {
  /** exact probability current j */
  j: number;
  /** |ψ(0)|² */
  rho: number;
  /** plane wave group velocity j/ρ = k */
  vg: number;
  /** plane wave phase velocity ω/k = k/2 */
  vph: number;
  /** counter-propagating incident current kA² */
  jinc: number;
  /** counter-propagating reflected current −kB² */
  jref: number;
  /** counter-propagating reflectance (B/A)² (null when A = 0) */
  R: number | null;
  /** current time t */
  t: number;
}

export function readouts(s: State): Readouts {
  const j = currentOf(s);
  let rho: number;
  switch (s.preset) {
    case 'plane':
    case 'standing':
      rho = s.A * s.A;
      break;
    case 'counter':
      rho = (s.A + s.B) * (s.A + s.B);
      break;
    case 'evanescent':
      rho = s.C * s.C + s.D * s.D + 2 * s.C * s.D * Math.cos(s.theta);
      break;
  }
  const jinc = s.k * s.A * s.A;
  const jref = -s.k * s.B * s.B;
  const R = s.A > 0 ? (s.B / s.A) ** 2 : null;
  return { j, rho, vg: s.k, vph: 0.5 * s.k, jinc, jref, R, t: s.t };
}

// ----- tasks

export const TASK_IDS = ['cancel-current', 'reverse-current', 'evanescent-flow', 'global-phase'] as const;
export type TaskId = (typeof TASK_IDS)[number];

export const PHI_MOVE = 0.5;

export interface TaskContext {
  /** φ at the last initial/step/reset baseline */
  phiAnchor: number;
}

/** A task's condition after a learner move. The figure ticks it only through `CurrentGate`. */
export function taskDone(id: string, s: State, r: Readouts, ctx: TaskContext): boolean {
  switch (id) {
    case 'cancel-current':
      return s.preset === 'counter' && Math.abs(r.j) <= 0.05 + 1e-9 && s.A >= 0.3 - 1e-9 && Math.abs(s.k) >= 0.3 - 1e-9;
    case 'reverse-current':
      return (s.preset === 'plane' || s.preset === 'counter') && r.j <= -0.5 + 1e-9;
    case 'evanescent-flow':
      return s.preset === 'evanescent' && Math.abs(r.j) >= 0.5 - 1e-9;
    case 'global-phase':
      return s.preset === 'standing' && Math.abs(s.phi - ctx.phiAnchor) >= PHI_MOVE - 1e-9;
    default:
      return false;
  }
}

export type TaskGroup = 'ab' | 'kab' | 'dtheta' | 'phi';
const GROUP_OF: Record<string, TaskGroup> = {
  'cancel-current': 'ab',
  'reverse-current': 'kab',
  'evanescent-flow': 'dtheta',
  'global-phase': 'phi',
};
const GROUPS: TaskGroup[] = ['ab', 'kab', 'dtheta', 'phi'];
export const taskGroup = (id: string): TaskGroup | null => GROUP_OF[id] ?? null;

export function groupKey(s: State, g: TaskGroup): string {
  switch (g) {
    case 'ab':
      return `${s.A.toFixed(6)}|${s.B.toFixed(6)}`;
    case 'kab':
      return `${s.k.toFixed(6)}|${s.A.toFixed(6)}|${s.B.toFixed(6)}`;
    case 'dtheta':
      return `${s.D.toFixed(6)}|${s.theta.toFixed(6)}`;
    case 'phi':
      return s.phi.toFixed(6);
  }
}

/**
 * Guards task completion: a task ticks only after the learner changes a parameter relevant to it to a value
 * different from the initial, reset, or last-step baseline. Steps, resets, play/pause, and time advancing never count.
 */
export class CurrentGate {
  private touched = new Set<TaskGroup>();
  private base: State | null = null;

  constructor(initial?: State) {
    if (initial) this.base = initial;
  }

  /** a text step or initial mount set this baseline: prior learner edits no longer count */
  step(s: State) {
    this.touched.clear();
    this.base = s;
  }

  reset(s?: State) {
    this.touched.clear();
    this.base = s ?? null;
  }

  baseline(): State | null {
    return this.base;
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

// ----- formatting

/** a number with `d` decimals and the true minus sign (avoiding −0.000) */
export const fmt = (x: number, d = 3) => {
  const s = (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x).toFixed(d);
  return s.replace('-', '−');
};
