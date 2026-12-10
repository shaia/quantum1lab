/**
 * ScatteringLab model: everything the figure computes that is not drawing (pure TS, no DOM; tests in
 * tests/unit/scatteringlab-model.test.ts). The physics is src/physics/scatter.ts (exact transfer matrices) and wkb.ts.
 *
 * UNITS  The engine is dimensionless (ħ = m = 1): lengths in L₀, energies in ħ²/(mL₀²), wavenumbers in 1/L₀.
 *        V₀, a, α, d are in those units. The energy E of the state, the read-out `E` and the energy axis are in the
 *        preset's own scale `eRef`: V₀ for step, barrier, well (depth) and double-barrier; α²/2 (the magnitude of the
 *        bound-state energy of the δ well of strength α) for delta and double-delta.
 * δ      the presets `delta` and `double-delta` are barriers g = +α in the engine (`scatter` takes g·δ); T(E) of the
 *        attractive −αδ is the same function.
 */

import {
  deltaProfile,
  doubleDeltaProfile,
  piecewiseProfile,
  rectProfile,
  scatter,
  scatteringWavefunction,
  stepProfile,
  type Profile,
} from '~/physics/scatter';
import { tunnelingExponent } from '~/physics/wkb';

export type PresetId = 'step' | 'barrier' | 'well' | 'delta' | 'double-delta' | 'double-barrier';
export type Show = 're' | 'density' | 'both';

export const PRESET_IDS: PresetId[] = ['step', 'barrier', 'well', 'delta', 'double-delta', 'double-barrier'];
export const SHOW_IDS: Show[] = ['re', 'density', 'both'];

export interface Params {
  V0: number;
  a: number;
  alpha: number;
  d: number;
}

export interface LabState extends Params {
  preset: PresetId;
  /** in units of eRef */
  E: number;
  show: Show;
  logT: boolean;
  wkb: boolean;
}

export interface PresetInfo {
  id: PresetId;
  label: string;
  /** the energy unit: V₀ or α²/2 */
  unit: 'V0' | 'alpha';
  uses: { V0: boolean; a: boolean; alpha: boolean; d: boolean };
  defaults: Params & { E: number };
  /** the energy axis and the E slider run over [0, eMax] in units of eRef */
  eMax: number;
}

const P = (V0 = 2, a = 1, alpha = 1.5, d = 2): Params => ({ V0, a, alpha, d });

export const PRESETS: Record<PresetId, PresetInfo> = {
  step: { id: 'step', label: 'מדרגה', unit: 'V0', uses: { V0: true, a: false, alpha: false, d: false }, defaults: { ...P(), E: 0.5 }, eMax: 3 },
  barrier: { id: 'barrier', label: 'מחסום', unit: 'V0', uses: { V0: true, a: true, alpha: false, d: false }, defaults: { ...P(2, 1), E: 0.5 }, eMax: 3 },
  well: { id: 'well', label: 'בור', unit: 'V0', uses: { V0: true, a: true, alpha: false, d: false }, defaults: { ...P(2, 1.2), E: 0.4 }, eMax: 3 },
  delta: { id: 'delta', label: 'מחסום δ', unit: 'alpha', uses: { V0: false, a: false, alpha: true, d: false }, defaults: { ...P(), alpha: 1.5, E: 0.5 }, eMax: 6 },
  'double-delta': {
    id: 'double-delta',
    label: 'שני מחסומי δ',
    unit: 'alpha',
    uses: { V0: false, a: false, alpha: true, d: true },
    defaults: { ...P(), alpha: 3, d: 2, E: 0.5 },
    eMax: 6,
  },
  'double-barrier': {
    id: 'double-barrier',
    label: 'שני מחסומים',
    unit: 'V0',
    uses: { V0: true, a: true, alpha: false, d: true },
    defaults: { ...P(2, 0.4, 1.5, 2), E: 0.3 },
    eMax: 3,
  },
};

/** slider ranges [min, max, step] of the parameters; E has its own range per preset */
export const RANGES = {
  V0: [0.5, 8, 0.05],
  a: [0.1, 4, 0.05],
  alpha: [0.5, 6, 0.05],
  d: [0.5, 6, 0.05],
} as const;
export const E_MIN = 0.01;
export const E_STEP = 0.005;

/** the log-T axis shows 10⁻¹² … 1 */
export const LOG_T_MIN = 1e-12;

export const isPreset = (v: unknown): v is PresetId => typeof v === 'string' && (PRESET_IDS as string[]).includes(v);
export const isShow = (v: unknown): v is Show => typeof v === 'string' && (SHOW_IDS as string[]).includes(v);
const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const round = (v: number, d: number) => Math.round(v * 10 ** d) / 10 ** d;

export function defaultState(preset: PresetId): LabState {
  const p = PRESETS[preset];
  return { preset, ...p.defaults, show: 'both', logT: false, wkb: false };
}

/** every field clamped to its range and rounded to the slider grid */
export function normState(s: LabState): LabState {
  const p = PRESETS[s.preset];
  return {
    ...s,
    V0: round(clamp(s.V0, RANGES.V0[0], RANGES.V0[1]), 3),
    a: round(clamp(s.a, RANGES.a[0], RANGES.a[1]), 3),
    alpha: round(clamp(s.alpha, RANGES.alpha[0], RANGES.alpha[1]), 3),
    d: round(clamp(s.d, RANGES.d[0], RANGES.d[1]), 3),
    E: round(clamp(s.E, E_MIN, p.eMax), 4),
    wkb: s.wkb && hasWkb(s.preset),
  };
}

export const hasWkb = (preset: PresetId) => preset === 'barrier' || preset === 'double-barrier';

export interface LabProps {
  preset?: unknown;
  V0?: unknown;
  a?: unknown;
  alpha?: unknown;
  d?: unknown;
  E?: unknown;
  show?: unknown;
  logT?: unknown;
  wkb?: unknown;
}

/** the state a figure starts from (and ↺ returns to): the preset's defaults overridden by the props */
export function stateFromProps(props: LabProps): LabState {
  const preset = isPreset(props.preset) ? props.preset : 'barrier';
  const s = defaultState(preset);
  if (num(props.V0)) s.V0 = props.V0;
  if (num(props.a)) s.a = props.a;
  if (num(props.alpha)) s.alpha = props.alpha;
  if (num(props.d)) s.d = props.d;
  if (num(props.E)) s.E = props.E;
  if (isShow(props.show)) s.show = props.show;
  if (props.logT === true) s.logT = true;
  if (props.wkb === true) s.wkb = true;
  return normState(s);
}

/** a text step: a new preset first takes that preset's defaults, then the step's own keys apply */
export function applyStep(prev: LabState, st: Record<string, unknown>): LabState {
  let next = { ...prev };
  if (isPreset(st.preset) && st.preset !== prev.preset) {
    const base = defaultState(st.preset);
    next = { ...base, show: prev.show, logT: prev.logT, wkb: prev.wkb };
  }
  if (num(st.V0)) next.V0 = st.V0;
  if (num(st.a)) next.a = st.a;
  if (num(st.alpha)) next.alpha = st.alpha;
  if (num(st.d)) next.d = st.d;
  if (num(st.E)) next.E = st.E;
  if (isShow(st.show)) next.show = st.show;
  if (typeof st.logT === 'boolean') next.logT = st.logT;
  if (typeof st.wkb === 'boolean') next.wkb = st.wkb;
  return normState(next);
}

export const keyOf = (s: LabState) => `${s.preset}|${s.V0}|${s.a}|${s.alpha}|${s.d}|${s.E}|${s.show}|${s.logT}|${s.wkb}`;

// ------------------------------------------------------------------ physics

/** the energy unit in engine units */
export const eRef = (s: LabState) => (PRESETS[s.preset].unit === 'V0' ? s.V0 : (s.alpha * s.alpha) / 2);

export function profileOf(s: LabState): Profile {
  switch (s.preset) {
    case 'step':
      return stepProfile(s.V0);
    case 'barrier':
      return rectProfile(s.V0, s.a);
    case 'well':
      return rectProfile(-s.V0, s.a);
    case 'delta':
      return deltaProfile(s.alpha);
    case 'double-delta':
      return doubleDeltaProfile(s.alpha, s.d);
    case 'double-barrier':
      return piecewiseProfile([0, s.a, s.a + s.d, 2 * s.a + s.d], [0, s.V0, 0, s.V0, 0]);
  }
}

export interface Measure {
  R: number;
  T: number;
  /** R + T */
  RT: number;
  /** incident wavenumber, 1/L₀ */
  k: number;
  /** wavenumber on the right (0 when closed) */
  kR: number;
}

/** R, T at an energy e in units of eRef (the state's own E when omitted) */
export function measure(s: LabState, e: number = s.E): Measure {
  const r = scatter(profileOf(s), e * eRef(s));
  return { R: r.R, T: r.T, RT: r.R + r.T, k: r.kL, kR: r.kR };
}

/** the wavenumber of the region the wave enters, as the read-out `q` (E above the top) or `kappa` (E below it) */
export function inside(s: LabState, e: number = s.E): { kind: 'q' | 'kappa'; value: number } | null {
  const E = e * eRef(s);
  switch (s.preset) {
    case 'step':
    case 'barrier':
    case 'double-barrier':
      return E < s.V0 ? { kind: 'kappa', value: Math.sqrt(2 * (s.V0 - E)) } : { kind: 'q', value: Math.sqrt(2 * (E - s.V0)) };
    case 'well':
      return { kind: 'q', value: Math.sqrt(2 * (E + s.V0)) };
    default:
      return null;
  }
}

/** T_WKB = e^{−2∫κdx} through every barrier (barrier, double-barrier), NaN when E ≥ V₀ or the preset has no barrier */
export function wkbT(s: LabState, e: number = s.E): number {
  if (!hasWkb(s.preset)) return NaN;
  const E = e * eRef(s);
  if (!(E < s.V0)) return NaN;
  const a = s.a;
  const V = (x: number) => (x > 0 && x < a) || (s.preset === 'double-barrier' && x > a + s.d && x < 2 * a + s.d) ? s.V0 : 0;
  let exponent = tunnelingExponent(V, E, 0, a);
  if (s.preset === 'double-barrier') exponent += tunnelingExponent(V, E, a + s.d, 2 * a + s.d);
  return Math.exp(-2 * exponent);
}

export interface Curves {
  e: Float64Array;
  T: Float64Array;
  R: Float64Array;
  wkb: Float64Array;
}

/** T(E), R(E) and T_WKB(E) over (0, eMax] on `n` points (the parameters of `s`; its own E is not used) */
export function curves(s: LabState, n = 700): Curves {
  const eMax = PRESETS[s.preset].eMax;
  const e = new Float64Array(n);
  const T = new Float64Array(n);
  const R = new Float64Array(n);
  const wkb = new Float64Array(n);
  const withWkb = hasWkb(s.preset);
  for (let i = 0; i < n; i++) {
    e[i] = 0.001 + ((eMax - 0.001) * i) / (n - 1);
    const m = measure(s, e[i]!);
    T[i] = m.T;
    R[i] = m.R;
    wkb[i] = withWkb ? wkbT(s, e[i]!) : NaN;
  }
  return { e, T, R, wkb };
}

// ------------------------------------------------------------------ drawing geometry

/** the figure's x window in L₀: the features plus a fixed margin, so a change of E does not move it */
export const X_MARGIN = 5;

export function features(s: LabState): [number, number] {
  switch (s.preset) {
    case 'step':
    case 'delta':
      return [0, 0];
    case 'barrier':
    case 'well':
      return [0, s.a];
    case 'double-delta':
      return [-s.d / 2, s.d / 2];
    case 'double-barrier':
      return [0, 2 * s.a + s.d];
  }
}

export function xWindow(s: LabState): [number, number] {
  const [f0, f1] = features(s);
  return [f0 - X_MARGIN, f1 + X_MARGIN];
}

export interface Region {
  x0: number;
  x1: number;
  /** V in units of eRef */
  v: number;
}

/** the piecewise-constant V(x) over the window, in units of eRef (δ spikes are `deltas`) */
export function regions(s: LabState): Region[] {
  const [w0, w1] = xWindow(s);
  const u = eRef(s);
  const v0 = s.V0 / u;
  const R = (x0: number, x1: number, v: number): Region => ({ x0, x1, v });
  switch (s.preset) {
    case 'step':
      return [R(w0, 0, 0), R(0, w1, v0)];
    case 'barrier':
      return [R(w0, 0, 0), R(0, s.a, v0), R(s.a, w1, 0)];
    case 'well':
      return [R(w0, 0, 0), R(0, s.a, -v0), R(s.a, w1, 0)];
    case 'delta':
    case 'double-delta':
      return [R(w0, w1, 0)];
    case 'double-barrier':
      return [R(w0, 0, 0), R(0, s.a, v0), R(s.a, s.a + s.d, 0), R(s.a + s.d, 2 * s.a + s.d, v0), R(2 * s.a + s.d, w1, 0)];
  }
}

export function deltaPositions(s: LabState): number[] {
  if (s.preset === 'delta') return [0];
  if (s.preset === 'double-delta') return [-s.d / 2, s.d / 2];
  return [];
}

/** the vertical range of the potential panel in units of eRef (fixed per preset, E can sit anywhere in it) */
export function yRange(s: LabState): [number, number] {
  const eMax = PRESETS[s.preset].eMax;
  const low = s.preset === 'well' ? -1 : 0;
  const pad = 0.2 * (eMax - low);
  return [low - pad, eMax + pad];
}

/** the classically forbidden regions (V > E) as rectangles from E up to V, in units of eRef */
export function forbidden(s: LabState, e: number = s.E): { x0: number; x1: number; y0: number; y1: number }[] {
  return regions(s)
    .filter((r) => r.v > e)
    .map((r) => ({ x0: r.x0, x1: r.x1, y0: e, y1: r.v }));
}

export interface Wave {
  x: Float64Array;
  re: Float64Array;
  im: Float64Array;
  dens: Float64Array;
}

/** the scattering state ψ(x) (incident amplitude 1) on `n` ≤ 1024 points of the window */
export function wave(s: LabState, n = 900): Wave {
  const [w0, w1] = xWindow(s);
  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) x[i] = w0 + ((w1 - w0) * i) / (n - 1);
  const psi = scatteringWavefunction(profileOf(s), s.E * eRef(s), x);
  const dens = new Float64Array(n);
  for (let i = 0; i < n; i++) dens[i] = psi.re[i]! ** 2 + psi.im[i]! ** 2;
  return { x, re: psi.re, im: psi.im, dens };
}

// ------------------------------------------------------------------ tasks

/** step, E above V₀ and still R > 0.1 */
export const taskAboveReflect = (s: LabState, m: Measure) => s.preset === 'step' && s.E > 1 + 1e-9 && m.R > 0.1;

/** barrier below its top with T < 10⁻³ */
export const taskTunnelSmall = (s: LabState, m: Measure) => s.preset === 'barrier' && s.E < 1 && m.T < 1e-3;

/** delta barrier with T = 0.5 ± 0.01 */
export const taskDeltaHalf = (s: LabState, m: Measure) => s.preset === 'delta' && Math.abs(m.T - 0.5) <= 0.01;

/**
 * A genuine resonance: the energy sits on a peak of T(E) whose neighbouring minima (or the end of the axis) fall below
 * T = 0.9. At high energy T tends to 1 through ripples that never dip that far, so the tail does not count.
 */
export function isResonance(s: LabState): boolean {
  if (s.preset !== 'well' && s.preset !== 'double-barrier') return false;
  const c = curves(s, 800);
  const n = c.e.length;
  let m = 0;
  for (let i = 1; i < n; i++) if (Math.abs(c.e[i]! - s.E) < Math.abs(c.e[m]! - s.E)) m = i;
  for (;;) {
    if (m + 1 < n && c.T[m + 1]! > c.T[m]!) m++;
    else if (m > 0 && c.T[m - 1]! > c.T[m]!) m--;
    else break;
  }
  let left = m;
  while (left > 0 && c.T[left - 1]! <= c.T[left]!) left--;
  let right = m;
  while (right + 1 < n && c.T[right + 1]! <= c.T[right]!) right++;
  return Math.min(c.T[left]!, c.T[right]!) < 0.9;
}

export const taskResonance = (s: LabState, m: Measure) => (s.preset === 'well' || s.preset === 'double-barrier') && m.T > 0.999 && isResonance(s);

// ------------------------------------------------------------------ text

const MINUS = '−';
/** a short decimal, up to `d` places, trailing zeros kept (fixed places) with the typographic minus */
export const fixed = (v: number, d: number) => (Number.isFinite(v) ? v.toFixed(d).replace('-', MINUS) : '∞');
const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
export const sup = (n: number) => String(n).replace(/[-\d]/g, (c) => SUP[c]!);
/** 3 significant figures: 0.217, or 4.69·10⁻⁴ below 0.01 */
export function prob(v: number): string {
  if (!Number.isFinite(v)) return '—';
  if (v === 0) return '0';
  if (v >= 0.01) return v.toFixed(3);
  const exp = Math.floor(Math.log10(v));
  let mant = v / 10 ** exp;
  let ex = exp;
  if (Number(mant.toFixed(2)) >= 10) {
    mant = 1;
    ex += 1;
  }
  return `${mant.toFixed(2)}·10${sup(ex)}`;
}

/** the unit of the energy axis, for labels */
export const unitText = (s: LabState) => (PRESETS[s.preset].unit === 'V0' ? 'V₀' : 'α²/2');
