/**
 * Pure model of the ShootingMethod figure (lesson 5.1): presets, the Numerov shot at the learner's energy, the
 * learner's bracketing book ("found" levels), the display scale of the exploding tail and the task predicates.
 * No DOM. Physics only from src/physics (numerov, wells, oscillator); nothing is re-implemented here.
 *
 * UNITS  engine ħ = m = 1. x in L₀ (infinite well: the width L = 1; harmonic: ξ = x/√(ħ/mω)).
 *   Display energy per preset: infinite E/E₁ (E₁ = π²ħ²/2mL²), harmonic E/ħω, finite and asymmetric ħ²/(mL₀²).
 * PRESETS  infinite (V = 0 on [0, 1], walls), finite (V = −V₀ for |x| < a, 0 outside), harmonic (V = x²/2),
 *   asymmetric (V = ½x² for x < 0 and V = 1.2x for x ≥ 0: a parabola on the left, a ramp on the right; no parity).
 * A numerical result never proves: the levels from `levels()` and the brackets are "חישוב מספרי".
 */

import { countBelow, eigenEnergies, shoot, type Domain, type Shot } from '~/physics/numerov';
import { infiniteWellEnergy } from '~/physics/wells';
import { oscillatorEnergy } from '~/physics/oscillator';

export const PRESET_IDS = ['infinite', 'finite', 'harmonic', 'asymmetric'] as const;
export type PresetId = (typeof PRESET_IDS)[number];
export const isPreset = (v: unknown): v is PresetId => typeof v === 'string' && (PRESET_IDS as readonly string[]).includes(v);

export const TASKS = ['find-ground', 'find-third', 'no-solution-below', 'asymmetric-level'] as const;

export interface ShootState {
  preset: PresetId;
  /** the trial energy in the preset's display unit */
  E: number;
  V0: number;
  a: number;
  showLevels: boolean;
  zoom: number;
}

export const RANGES = { V0: [2, 30, 0.5], a: [0.5, 2, 0.05], zoom: [1, 30, 0.5] } as const;

/** E₁ of the infinite well of width L = 1 in engine units */
export const E1 = infiniteWellEnergy(1, 1);
/** slope of the ramp on the right of the asymmetric well */
export const RAMP = 1.2;
/** the bracket of a found level, relative to the level's height above the bottom of V */
export const BRACKET_TOL = 0.01;
/** |ψ(x_max)| below this fraction of the peak of ψ in the allowed region reads "converges" */
export const CONVERGE = 1e-3;

interface PresetInfo {
  label: string;
  /** the display unit written next to E */
  unit: string;
  uses: { V0: boolean };
}

export const PRESETS: Record<PresetId, PresetInfo> = {
  infinite: { label: 'בור אינסופי', unit: 'E₁', uses: { V0: false } },
  finite: { label: 'בור סופי', unit: 'ħ²/mL₀²', uses: { V0: true } },
  harmonic: { label: 'אוסצילטור הרמוני', unit: 'ħω', uses: { V0: false } },
  asymmetric: { label: 'בור א-סימטרי', unit: 'ħ²/mL₀²', uses: { V0: false } },
};

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const round = (v: number, d: number) => Math.round(v * 10 ** d) / 10 ** d;

// ------------------------------------------------------------------ geometry of a preset

/** engine energy per display unit */
export const eScale = (s: ShootState) => (s.preset === 'infinite' ? E1 : 1);

export function potential(s: ShootState): (x: number) => number {
  switch (s.preset) {
    case 'infinite':
      return () => 0;
    case 'finite': {
      const { V0, a } = s;
      return (x) => (Math.abs(x) < a ? -V0 : 0);
    }
    case 'harmonic':
      return (x) => 0.5 * x * x;
    case 'asymmetric':
      return (x) => (x < 0 ? 0.5 * x * x : RAMP * x);
  }
}

export function domainOf(s: ShootState): Domain {
  switch (s.preset) {
    case 'infinite':
      return { xmin: 0, xmax: 1, n: 1000 };
    case 'finite': {
      // the jumps of V at ±a fall midway between two nodes: a jump on a node is an O(h) error in the levels
      const h = 0.00625;
      const xmin = -(s.a + 7 + h / 2);
      return { xmin, xmax: -xmin, n: Math.round((-2 * xmin) / h) };
    }
    case 'harmonic':
      return { xmin: -7, xmax: 7, n: 1400 };
    case 'asymmetric':
      return { xmin: -5, xmax: 8, n: 1300 };
  }
}

/** the x window drawn (the domain may be wider: the tail is clipped by the panel) */
export function xWindow(s: ShootState): [number, number] {
  switch (s.preset) {
    case 'infinite':
      return [-0.2, 1.2];
    case 'finite':
      return [-(s.a + 3), s.a + 3];
    case 'harmonic':
      return [-5.5, 5.5];
    case 'asymmetric':
      return [-3.5, 6];
  }
}

/** lowest value of V in display units */
export function vminDisplay(s: ShootState): number {
  return s.preset === 'finite' ? -s.V0 : 0;
}

/** the slider range of E (display units); it reaches below the bottom of V on purpose */
export function eRange(s: ShootState): [number, number] {
  switch (s.preset) {
    case 'infinite':
      return [-1, 10.5];
    case 'finite':
      return [round(-1.15 * s.V0, 3), round(-0.02 * s.V0, 3)];
    case 'harmonic':
      return [-0.5, 5];
    case 'asymmetric':
      return [-0.4, 5];
  }
}

export function eStep(s: ShootState): number {
  return s.preset === 'infinite' ? 0.001 : s.preset === 'finite' ? 0.005 : 0.001;
}

/** the vertical window of the energy panel, display units */
export function yWindow(s: ShootState): [number, number] {
  const [lo, hi] = eRange(s);
  const pad = 0.06 * (hi - lo);
  return [lo - pad, hi + pad + (s.preset === 'finite' ? 0.04 * (hi - lo) : 0)];
}

export const unitText = (s: ShootState) => PRESETS[s.preset].unit;

// ------------------------------------------------------------------ state

export function defaultState(preset: PresetId): ShootState {
  const base = { preset, V0: 8, a: 1, showLevels: false, zoom: 1 };
  switch (preset) {
    case 'infinite':
      return { ...base, E: 2.5 };
    case 'finite':
      return { ...base, E: -3.2 };
    case 'harmonic':
      return { ...base, E: 1 };
    case 'asymmetric':
      return { ...base, E: 1.1 };
  }
}

export function normState(s: ShootState): ShootState {
  const next = {
    ...s,
    V0: round(clamp(s.V0, RANGES.V0[0], RANGES.V0[1]), 3),
    a: round(clamp(s.a, RANGES.a[0], RANGES.a[1]), 3),
    zoom: round(clamp(s.zoom, RANGES.zoom[0], RANGES.zoom[1]), 3),
  };
  const [lo, hi] = eRange(next);
  next.E = round(clamp(next.E, lo, hi), 6);
  return next;
}

const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

export interface ShootProps {
  preset?: unknown;
  E?: unknown;
  V0?: unknown;
  a?: unknown;
  showLevels?: unknown;
  zoom?: unknown;
}

export function stateFromProps(props: ShootProps): ShootState {
  const s = defaultState(isPreset(props.preset) ? props.preset : 'infinite');
  if (num(props.V0)) s.V0 = props.V0;
  if (num(props.a)) s.a = props.a;
  if (num(props.zoom)) s.zoom = props.zoom;
  if (props.showLevels === true) s.showLevels = true;
  // the default energy of a finite well sits at 40 % of its depth: follow a V₀ given by the props
  if (s.preset === 'finite' && !num(props.E)) s.E = -0.4 * s.V0;
  if (num(props.E)) s.E = props.E;
  return normState(s);
}

/** a text step: a new preset first takes that preset's defaults, then the step's own keys apply */
export function applyStep(prev: ShootState, st: Record<string, unknown>): ShootState {
  let next = { ...prev };
  if (isPreset(st.preset) && st.preset !== prev.preset) {
    next = { ...defaultState(st.preset), showLevels: prev.showLevels, zoom: prev.zoom };
  }
  if (num(st.V0)) next.V0 = st.V0;
  if (num(st.a)) next.a = st.a;
  if (num(st.zoom)) next.zoom = st.zoom;
  if (typeof st.showLevels === 'boolean') next.showLevels = st.showLevels;
  if (num(st.E)) next.E = st.E;
  return normState(next);
}

export const keyOf = (s: ShootState) => `${s.preset}|${s.E}|${s.V0}|${s.a}|${s.showLevels}|${s.zoom}`;
/** the part of the state that fixes where the levels are: the learner's brackets belong to it */
export const wellKey = (s: ShootState) => `${s.preset}|${s.preset === 'finite' ? `${s.V0}|${s.a}` : ''}`;


/** V(x) in the display unit; +∞ outside the walls of the infinite well */
export function vDisplay(s: ShootState): (x: number) => number {
  const V = potential(s);
  const k = eScale(s);
  if (s.preset === 'infinite') return (x) => (x < 0 || x > 1 ? Infinity : V(x) / k);
  return (x) => V(x) / k;
}

/** the classically forbidden stretches [x0, x1] (V > E) of the drawn window, from a fine sampling */
export function forbiddenRuns(s: ShootState, samples = 600): Array<[number, number]> {
  const [w0, w1] = xWindow(s);
  const Vd = vDisplay(s);
  const out: Array<[number, number]> = [];
  let start: number | null = null;
  for (let i = 0; i <= samples; i++) {
    const x = w0 + ((w1 - w0) * i) / samples;
    const f = Vd(x) > s.E;
    if (f && start === null) start = x;
    if (!f && start !== null) {
      out.push([start, x]);
      start = null;
    }
  }
  if (start !== null) out.push([start, w1]);
  return out;
}

// ------------------------------------------------------------------ the shot

export function shootAt(s: ShootState, E = s.E): Shot {
  return shoot(potential(s), E * eScale(s), domainOf(s));
}

/** Σ of levels below E (Sturm): the number of sign changes of the shot */
export const nodesAt = (s: ShootState, E = s.E) => shootAt(s, E).nodes;

export interface Display {
  shot: Shot;
  /** the largest |ψ| in the classically allowed region (a fallback near the left edge when there is none) */
  peak: number;
  /** +1, −1, or 0 when the tail converges */
  tail: -1 | 0 | 1;
  nodes: number;
  /** x of each sign change, linearly interpolated */
  nodeX: number[];
}

export function measure(s: ShootState): Display {
  const shot = shootAt(s);
  const V = potential(s);
  const e = s.E * eScale(s);
  const { x, psi } = shot;
  let peak = 0;
  for (let i = 1; i < psi.length; i++) if (e > V(x[i]!)) peak = Math.max(peak, Math.abs(psi[i]!));
  if (!(peak > 0)) {
    const upto = Math.max(2, Math.floor(psi.length / 20));
    for (let i = 1; i <= upto; i++) peak = Math.max(peak, Math.abs(psi[i]!));
  }
  if (!(peak > 0)) peak = 1;
  const end = psi[psi.length - 1]!;
  const tail: -1 | 0 | 1 = Math.abs(end) / peak < CONVERGE ? 0 : end > 0 ? 1 : -1;
  const nodeX: number[] = [];
  let prev = 0;
  for (let i = 1; i < psi.length; i++) {
    const v = psi[i]!;
    const sg = v > 0 ? 1 : v < 0 ? -1 : 0;
    if (sg === 0) continue;
    if (prev !== 0 && sg !== prev) {
      // the zero lies between the last non-zero sample j and i
      let j = i - 1;
      while (j > 0 && psi[j] === 0) j--;
      const a = psi[j]!;
      nodeX.push(x[j]! + ((0 - a) / (v - a)) * (x[i]! - x[j]!));
    }
    prev = sg;
  }
  return { shot, peak, tail, nodes: shot.nodes, nodeX };
}

export interface TailExit {
  /** where the curve leaves the panel for good (x), and through which edge */
  x: number;
  sign: 1 | -1;
}

/**
 * ψ/peak·zoom leaves [−ym, ym] and never returns: the point where it crosses the edge (null when it ends inside).
 * Pure so the figure draws a clipped run, never a vertical spike.
 */
export function tailExit(d: Display, zoom: number, ym: number): TailExit | null {
  const { x, psi } = d.shot;
  const f = zoom / d.peak;
  let last = -1;
  for (let i = psi.length - 1; i >= 0; i--) {
    if (Math.abs(psi[i]! * f) <= ym) {
      last = i;
      break;
    }
  }
  if (last < 0 || last === psi.length - 1) return null;
  const a = psi[last]! * f;
  const b = psi[last + 1]! * f;
  const edge = b > 0 ? ym : -ym;
  const t = (edge - a) / (b - a);
  return { x: x[last]! + t * (x[last + 1]! - x[last]!), sign: b > 0 ? 1 : -1 };
}

// ------------------------------------------------------------------ the levels

/** exact level k (0-based) in the display unit, for the presets that have a closed form; null otherwise */
export function exactLevel(s: ShootState, k: number): number | null {
  if (s.preset === 'infinite') return infiniteWellEnergy(k + 1, 1) / E1;
  if (s.preset === 'harmonic') return oscillatorEnergy(k);
  return null;
}

const levelCache = new Map<string, number[]>();

/** the levels inside the slider range by node-count bisection (numerical), display unit, ascending */
export function levels(s: ShootState): number[] {
  const key = wellKey(s);
  const hit = levelCache.get(key);
  if (hit) return hit;
  const V = potential(s);
  const d = domainOf(s);
  const k = eScale(s);
  const [lo, hi] = eRange(s);
  const n = countBelow(V, hi * k, d);
  const out = n > 0 ? eigenEnergies(V, n, d, lo * k, hi * k, 1e-11).map((e) => e / k) : [];
  if (levelCache.size > 64) levelCache.clear();
  levelCache.set(key, out);
  return out;
}

/** index shown to the learner: wells count from 1, the oscillator from 0 */
export const levelIndex = (s: ShootState, k: number) => k + (s.preset === 'harmonic' ? 0 : 1);

const SUBS = '₀₁₂₃₄₅₆₇₈₉';
export const sub = (n: number) =>
  String(n)
    .split('')
    .map((c) => SUBS[Number(c)] ?? c)
    .join('');
export const levelName = (s: ShootState, k: number) => `E${sub(levelIndex(s, k))}`;

/** a number with a true minus sign */
export function fixed(v: number, d: number): string {
  const t = Math.abs(v).toFixed(d);
  return v < 0 && Number(t) !== 0 ? `−${t}` : t;
}

// ------------------------------------------------------------------ the learner's bracketing

export interface Visit {
  /** a trial energy the learner set (display unit) */
  E: number;
  /** levels below it = sign changes of the shot */
  nodes: number;
}

/** add a trial energy (sorted by E, one entry per energy) */
export function addVisit(visits: readonly Visit[], v: Visit): Visit[] {
  const out = visits.filter((w) => Math.abs(w.E - v.E) > 1e-9);
  out.push(v);
  out.sort((p, q) => p.E - q.E);
  return out;
}

export interface Found {
  /** 0-based level index = nodes of its eigenfunction */
  k: number;
  /** the middle of the bracket, display unit */
  E: number;
  /** the width of the bracket */
  width: number;
}

/**
 * Levels the learner has bracketed: two trial energies next to each other among those tried, whose shots end on
 * opposite sides (their node counts differ by exactly one), closer than `tol` of the height of the level above the
 * bottom of V. The narrowest bracket of each level wins.
 */
export function foundLevels(visits: readonly Visit[], vmin: number, tol = BRACKET_TOL): Found[] {
  const best = new Map<number, Found>();
  for (let i = 0; i + 1 < visits.length; i++) {
    const a = visits[i]!;
    const b = visits[i + 1]!;
    if (b.nodes - a.nodes !== 1) continue;
    const mid = 0.5 * (a.E + b.E);
    const width = b.E - a.E;
    if (width > tol * (mid - vmin)) continue;
    const prev = best.get(a.nodes);
    if (!prev || width < prev.width) best.set(a.nodes, { k: a.nodes, E: mid, width });
  }
  return [...best.values()].sort((p, q) => p.k - q.k);
}

// ------------------------------------------------------------------ tasks

export const belowMin = (s: ShootState) => s.E < vminDisplay(s) - 1e-9;

export function taskDone(id: string, s: ShootState, found: readonly Found[]): boolean {
  switch (id) {
    case 'find-ground':
      return found.some((f) => f.k === 0);
    case 'find-third':
      return found.some((f) => f.k === 2);
    case 'asymmetric-level':
      return s.preset === 'asymmetric' && found.length > 0;
    case 'no-solution-below':
      return belowMin(s);
    default:
      return false;
  }
}

/**
 * A task about E may tick only after the learner moved E, and only while E differs from the value the last text step
 * set: a step, a preset change by a step, or the exact state a step produced never ticks (the BlochSphere `TaskGate`
 * is typed to that figure's state, so this is the same rule for one parameter).
 */
export class EnergyGate {
  private touched = false;
  private base: number | null = null;
  step(E: number) {
    this.touched = false;
    this.base = E;
  }
  reset() {
    this.touched = false;
    this.base = null;
  }
  learner(prevE: number, nextE: number) {
    if (prevE !== nextE) this.touched = true;
  }
  allows(E: number): boolean {
    return this.touched && (this.base === null || E !== this.base);
  }
}
