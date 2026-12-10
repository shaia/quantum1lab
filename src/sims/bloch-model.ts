/**
 * Pure model of the BlochSphere figure (lessons 3.2, 3.3, 3.5, 8.4): everything testable that is not in the engine.
 * Physics comes only from `~/physics/linalg`: the state cos(θ/2)|+⟩ + e^{iφ}sin(θ/2)|−⟩ (`spinState`), the evolution
 * e^{−iHt/ħ} with H = ω n̂_B·Ŝ = (ħω/2) σ·n̂_B (`unitaryEvolution`, ħ = 1), the Bloch vector (`blochVector`).
 *
 * Units: ħ = 1 and Ŝ = σ/2, so ⟨Ŝ_i⟩ is reported in units of ħ/2 (it is the Bloch component), a time t is in the
 * arbitrary unit τ in which ω is in rad per τ, and the uncertainties ΔS_x·ΔS_y and the Robertson bound
 * ½|⟨[Ŝ_x, Ŝ_y]⟩| = (ħ/2)²|⟨σ_z⟩| are in units of (ħ/2)². Angles are radians in props and in this module.
 *
 * Screen: orthographic projection of the right-handed axes (x, y, z) seen from azimuth `az` and elevation `el`. The
 * screen basis (right e1, up e2, toward the viewer e3) is itself right-handed, so a rotation x → y about +z seen from
 * above (el > 0) is counter-clockwise on the screen, exactly as the engine rotates.
 */

import { complex } from '~/physics/complex';
import {
  adjoint,
  apply,
  blochAngles,
  blochVector,
  densityFromBloch,
  densityMatrix,
  mul,
  scaleMatrix,
  sigmaAlong,
  spinState,
  unitaryEvolution,
  type CMatrix,
} from '~/physics/linalg';

export type Vec3 = [number, number, number];
export type Mode = 'state' | 'precess' | 'mixed';
export const MODES: Mode[] = ['state', 'precess', 'mixed'];

export interface AxisDir {
  theta: number;
  phi: number;
}

/** everything the physics of one frame depends on */
export interface Physics {
  mode: Mode;
  theta: number;
  phi: number;
  /** Bloch vector length of the mixed state, 0 … 1 */
  r: number;
  /** polar angle of the field n̂_B from +z, the field lies in the xz-plane */
  fieldTheta: number;
  /** Larmor angular frequency, rad per unit time, ω > 0 turns counter-clockwise about the field */
  omega: number;
  t: number;
}

export const TAU = 2 * Math.PI;
export const OMEGA_MIN = 0.2;
export const OMEGA_MAX = 3;

export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
export const wrapPhi = (phi: number) => ((phi % TAU) + TAU) % TAU;

/** n̂ = (sinθ cosφ, sinθ sinφ, cosθ) */
export const dirOf = (theta: number, phi: number): Vec3 => [
  Math.sin(theta) * Math.cos(phi),
  Math.sin(theta) * Math.sin(phi),
  Math.cos(theta),
];

export const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

/** the period of the Larmor motion (and of P(+z)(t)) */
export const periodOf = (omega: number) => TAU / omega;
/** the time range of the slider and of the P(+z)(t) panel: two periods */
export const tMaxOf = (omega: number) => 2 * periodOf(omega);

// ----- the engine's states

/** the Hamiltonian H = ω n̂_B·Ŝ in units ħ = 1, i.e. (ω/2) σ·n̂_B */
export function fieldHamiltonian(fieldTheta: number, omega: number): CMatrix {
  return scaleMatrix(sigmaAlong(fieldTheta, 0), complex(omega / 2));
}

/** the Bloch vector of the pure state (θ, φ), from the engine */
export const pureBloch = (theta: number, phi: number): Vec3 => blochVector(densityMatrix(spinState(theta, phi)));

/** the Bloch vector of the pure state (θ, φ) after time t in the field */
export function evolvedBloch(theta: number, phi: number, fieldTheta: number, omega: number, t: number): Vec3 {
  const u = unitaryEvolution(fieldHamiltonian(fieldTheta, omega), t);
  return blochVector(densityMatrix(apply(u, spinState(theta, phi))));
}

/** the state's Bloch vector in every mode */
export function blochOf(m: Physics): Vec3 {
  if (m.mode === 'precess') return evolvedBloch(m.theta, m.phi, m.fieldTheta, m.omega, m.t);
  const v = pureBloch(m.theta, m.phi);
  if (m.mode === 'mixed') return blochVector(densityFromBloch([v[0] * m.r, v[1] * m.r, v[2] * m.r]));
  return v;
}

/** the closed orbit of the tip in precess mode: `points` samples over one period, first point = last */
export function orbit(m: Physics, points = 96): Vec3[] {
  const h = fieldHamiltonian(m.fieldTheta, m.omega);
  const psi0 = spinState(m.theta, m.phi);
  const out: Vec3[] = [];
  const T = periodOf(m.omega);
  for (let i = 0; i <= points; i++) {
    out.push(blochVector(densityMatrix(apply(unitaryEvolution(h, (T * i) / points), psi0))));
  }
  return out;
}

/** P(+z)(t) on [0, tMax] at `points` + 1 samples, from the engine */
export function pzCurve(m: Physics, points = 240): { t: number[]; p: number[] } {
  const h = fieldHamiltonian(m.fieldTheta, m.omega);
  const psi0 = spinState(m.theta, m.phi);
  const tMax = tMaxOf(m.omega);
  const t: number[] = [];
  const p: number[] = [];
  for (let i = 0; i <= points; i++) {
    const ti = (tMax * i) / points;
    const psi = apply(unitaryEvolution(h, ti), psi0);
    t.push(ti);
    p.push(psi.re[0]! ** 2 + psi.im[0]! ** 2);
  }
  return { t, p };
}

/**
 * The initial state (θ, φ) whose evolution passes through the Bloch direction `v` at time t: ρ₀ = U†ρU. Used when the
 * learner drags the tip of the vector while the spin precesses.
 */
export function initialFromCurrent(m: Physics, v: Vec3): AxisDir {
  const u = unitaryEvolution(fieldHamiltonian(m.fieldTheta, m.omega), m.t);
  const rho0 = mul(adjoint(u), mul(densityFromBloch(v), u));
  const a = blochAngles(blochVector(rho0));
  return { theta: a.theta, phi: wrapPhi(a.phi) };
}

// ----- read-outs

export interface Readouts {
  v: Vec3;
  r: number;
  /** angles of the Bloch direction, radians */
  theta: number;
  phi: number;
  /** probabilities along the axis (z when none) */
  Pplus: number;
  Pminus: number;
  /** ⟨Ŝ_i⟩ in units ħ/2 */
  Sx: number;
  Sy: number;
  Sz: number;
  /** ΔS_x·ΔS_y and the Robertson bound |⟨S_z⟩|, in units (ħ/2)² */
  uncert: number;
  bound: number;
  /** P(−z) */
  Pflip: number;
  /** Tr ρ² = (1 + r²)/2 */
  purity: number;
}

export function readouts(m: Physics, axis: AxisDir | null): Readouts {
  const v = blochOf(m);
  const a = blochAngles(v);
  const n: Vec3 = axis ? dirOf(axis.theta, axis.phi) : [0, 0, 1];
  const Pplus = clamp((1 + dot(v, n)) / 2, 0, 1);
  const bound = Math.abs(v[2]);
  // ΔS_i = (ħ/2) sqrt(1 − ⟨σ_i⟩²) because σ_i² = 1; the product is never below the bound (Robertson), and a
  // rounding error of 1e-16 must not show it below, so it is clamped to the bound
  const raw = Math.sqrt(Math.max(0, 1 - v[0] * v[0]) * Math.max(0, 1 - v[1] * v[1]));
  return {
    v,
    r: a.r,
    theta: a.theta,
    phi: wrapPhi(a.phi),
    Pplus,
    Pminus: 1 - Pplus,
    Sx: v[0],
    Sy: v[1],
    Sz: v[2],
    uncert: Math.max(raw, bound),
    bound,
    Pflip: clamp((1 - v[2]) / 2, 0, 1),
    purity: (1 + a.r * a.r) / 2,
  };
}

// ----- tasks (pure predicates on the state after the learner's move)

export const TASKS = ['equator', 'along-x', 'robertson-equal', 'full-flip', 'maximally-mixed'] as const;
export type TaskId = (typeof TASKS)[number];

/** the state is pure to this tolerance (a Bloch vector of length 1) */
const PURE = 0.999;

export function taskDone(id: string, m: Physics, ro: Readouts): boolean {
  switch (id) {
    case 'equator':
      return m.mode !== 'mixed' && Math.abs((1 + ro.Sz) / 2 - 0.5) <= 0.01;
    case 'along-x': {
      if (m.mode === 'mixed' || ro.r < PURE) return false;
      return Math.acos(clamp(ro.Sx / ro.r, -1, 1)) <= (2 * Math.PI) / 180;
    }
    case 'robertson-equal':
      // ⟨Sz⟩ ≠ 0, and not within a few degrees of a pole: there ΔSxΔSy = |⟨Sz⟩| ≈ 1 holds trivially (|±z⟩)
      return ro.r >= PURE && ro.bound > 0.05 && ro.bound < 0.95 && Math.abs(ro.uncert - ro.bound) <= 0.01 * ro.bound;
    case 'full-flip':
      return m.mode === 'precess' && Math.sin(m.fieldTheta) > 0.05 && ro.Pflip > 0.99;
    case 'maximally-mixed':
      return m.mode === 'mixed' && m.r < 0.02;
    default:
      return false;
  }
}

/**
 * Which parameters a task is about. A task may tick only after the learner changed one of them, and only while its
 * value differs from the one the last text step set: pressing play, time advancing, or a step never ticks a task.
 */
export type TaskGroup = 'angles' | 'field' | 'r';
const GROUP_OF: Record<string, TaskGroup> = {
  equator: 'angles',
  'along-x': 'angles',
  'robertson-equal': 'angles',
  'full-flip': 'field',
  'maximally-mixed': 'r',
};
const GROUPS: TaskGroup[] = ['angles', 'field', 'r'];
export const taskGroup = (id: string): TaskGroup | null => GROUP_OF[id] ?? null;

export function groupKey(m: Physics, g: TaskGroup): string {
  if (g === 'angles') return `${m.theta.toFixed(6)}|${m.phi.toFixed(6)}`;
  if (g === 'field') return `${m.fieldTheta.toFixed(6)}|${m.omega.toFixed(4)}`;
  return m.r.toFixed(4);
}

export class TaskGate {
  private touched = new Set<TaskGroup>();
  private base: Physics | null = null;
  /** a text step set this state: nothing the learner did before counts any more */
  step(m: Physics) {
    this.touched.clear();
    this.base = m;
  }
  reset() {
    this.touched.clear();
    this.base = null;
  }
  /** the learner moved from `prev` to `next` */
  learner(prev: Physics, next: Physics) {
    for (const g of GROUPS) if (groupKey(prev, g) !== groupKey(next, g)) this.touched.add(g);
  }
  /** may task `id` tick in state `m`? */
  allows(id: string, m: Physics): boolean {
    const g = taskGroup(id);
    if (!g || !this.touched.has(g)) return false;
    return !this.base || groupKey(m, g) !== groupKey(this.base, g);
  }
}

// ----- view and projection

export interface ViewAngles {
  /** azimuth of the viewer from +x toward +y, radians */
  az: number;
  /** elevation of the viewer above the xy-plane, radians */
  el: number;
}

export const DEFAULT_VIEW: ViewAngles = { az: (20 * Math.PI) / 180, el: (22 * Math.PI) / 180 };
export const EL_LIMIT = 1.5;

/** screen basis in world coordinates: right e1, up e2, toward the viewer e3 (right-handed: e1 × e2 = e3) */
export function viewBasis(v: ViewAngles): { e1: Vec3; e2: Vec3; e3: Vec3 } {
  const { az, el } = v;
  const e3: Vec3 = [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)];
  const e1: Vec3 = [-Math.sin(az), Math.cos(az), 0];
  const e2: Vec3 = cross(e3, e1);
  return { e1, e2, e3 };
}

/** a world point in screen units: x to the right, y up, depth toward the viewer (all in units of the sphere radius) */
export function project(v: ViewAngles, p: Vec3): { x: number; y: number; depth: number } {
  const b = viewBasis(v);
  return { x: dot(p, b.e1), y: dot(p, b.e2), depth: dot(p, b.e3) };
}

/** the same in canvas pixels (y down) for a sphere of radius R centred at (cx, cy) */
export function toPixels(v: ViewAngles, p: Vec3, cx: number, cy: number, R: number): { x: number; y: number; depth: number } {
  const s = project(v, p);
  return { x: cx + R * s.x, y: cy - R * s.y, depth: s.depth };
}

/**
 * The point of the unit sphere under the screen point (u, w) (right, up, in sphere radii): on the near side when
 * `front`, else on the far side; outside the disc it is the nearest point of the rim.
 */
export function unproject(v: ViewAngles, u: number, w: number, front: boolean): Vec3 {
  const b = viewBasis(v);
  const rr = u * u + w * w;
  let uu = u;
  let ww = w;
  let d = 0;
  if (rr >= 1) {
    const s = Math.sqrt(rr);
    uu = u / s;
    ww = w / s;
  } else {
    d = Math.sqrt(1 - rr) * (front ? 1 : -1);
  }
  return [
    uu * b.e1[0] + ww * b.e2[0] + d * b.e3[0],
    uu * b.e1[1] + ww * b.e2[1] + d * b.e3[1],
    uu * b.e1[2] + ww * b.e2[2] + d * b.e3[2],
  ];
}

/**
 * Signed area (shoelace) of a closed polyline in canvas pixels (y down): negative when it runs counter-clockwise on
 * the screen as the learner sees it.
 */
export function pixelArea(pts: { x: number; y: number }[]): number {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i]!;
    const q = pts[(i + 1) % pts.length]!;
    a += p.x * q.y - q.x * p.y;
  }
  return a / 2;
}

/** the sense in which the tip's orbit is drawn: 'ccw' | 'cw' as seen on the screen */
export function drawnSense(m: Physics, view: ViewAngles): 'ccw' | 'cw' {
  const pts = orbit(m, 64).slice(0, -1).map((p) => toPixels(view, p, 0, 0, 100));
  return pixelArea(pts) < 0 ? 'ccw' : 'cw';
}

// ----- text

/** a number with `d` decimals and the true minus sign */
export const fmt = (x: number, d = 3) => {
  const s = (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x).toFixed(d);
  return s.replace('-', '−');
};
export const deg = (rad: number) => (rad * 180) / Math.PI;
export const rad = (d: number) => (d * Math.PI) / 180;
