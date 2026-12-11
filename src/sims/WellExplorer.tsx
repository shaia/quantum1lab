/**
 * WellExplorer: bound states of one-dimensional wells (lessons 5.1-5.4, reused in 7.1 and 9.2). Two stacked panels.
 * Top: the potential V(x) (ink, thick; the walls of the infinite well; a downward spike at each δ), the levels as dashed
 * lines across the well (the selected one bold), the selected eigenfunction drawn on its own level (ψ scaled to the gap
 * to the next level, baseline = Eₙ; |ψ|² as a line over a filled area), small circles on its nodes, and the classically
 * forbidden region E < V(x) of the selected level hatched. Bottom (mode 'evolve'): Re Ψ (solid), Im Ψ (dashed) and |Ψ|²
 * (filled) of a normalised superposition Σ cₙ e^{−iEₙt/ħ} ψₙ evolving in time, with ⟨x⟩(t) as a dotted vertical line.
 * Every level, node count, probability and norm comes from src/physics through wellexplorer-model.ts; the figure
 * re-implements none of it. Levels of the infinite well, the δ well and the oscillator are closed forms; those of the
 * finite well and the double δ well are roots of the matching conditions found by bisection (the read-out says so).
 *
 * UNITS. ħ = m = 1 and an arbitrary length L₀ (the engine's): x, L, a, d, 1/κ in L₀, E and V₀ in ħ²/(mL₀²), α in
 * ħ²/(mL₀), t in mL₀²/ħ. The oscillator is ħ = m = ω = 1: x is ξ = x/√(ħ/mω), E in ħω, t in 1/ω. The infinite well is
 * [0, L]; the finite well is V = −V₀ for |x| < a (its strength z₀ = a√(2V₀) is on the slider, 0.5 … 12, so V₀ = z₀²/2a²);
 * the δ well is V = −αδ(x) (E = −α²/2); the double δ well has its wells at ±d/2 (an odd state exists iff αd > 1).
 * The revival time of the infinite well is T = 4mL²/πħ = 4L²/π.
 *
 * Use:   <Spread figure={WellExplorer} figureProps={{ preset: 'finite', V0: 40, a: 1, n: 3, show: 'both', tasks: ['nodes-3'] }}>
 *        <Step fig="fig-5-3a" set={{ n: 4, show: 'density' }}>
 *
 * PROPS (all optional except `preset`; `id` is added by the Spread)
 *   preset     'infinite' | 'finite' | 'delta' | 'double-delta' | 'oscillator'                                  (step)
 *   presets    the presets offered as chips (default: all; one or none: no chips)
 *   L          infinite well width, 0.5 … 2, default 1                                                           (step)
 *   V0, a      finite well depth (default 40) and half-width (0.5 … 2, default 1); z₀ = a√(2V₀) is kept in 0.5 … 12 (step)
 *   z0         alternative to V0: sets V0 = z0²/2a² (step only; the figure state keeps V0)                      (step)
 *   alpha, d   δ strength (0.2 … 4, default 1) and double-δ separation (0.2 … 6, default 2)                     (step)
 *   n          the selected level: 1-based for the wells (n = 1 the ground state), 0-based for the oscillator    (step)
 *   show       'psi' | 'density' | 'both' (default 'psi')                                                        (step)
 *   mode       'levels' | 'evolve'                                                                               (step)
 *   coeffs     [[n, re, im], …] of the superposition (normalised by the figure), default [[1,1,0],[2,1,0]]       (step)
 *   t, playing time of the superposition and whether it runs                                                    (step)
 *   maxLevels  levels offered by the infinite well and the oscillator (default 6, 1 … 10); a cap for the others
 *   modes      the modes the learner may switch between (default both)
 *   tasks      task ids below
 * STEP KEYS  all the props marked (step). A step that changes the preset puts n at the lowest level and t at 0. A step
 *   never ticks a task, and neither does the exact state the last step produced.
 * CONTROLS   preset chips, mode chips, ψ / |ψ|² / both chips, a slider for n (also ↑ ↓ on the canvas, or a click on a
 *   level), sliders for the parameters of the preset (z₀ for the finite well), in evolve: ▶ / ⏸ "הפעלה" / "עצירה"
 *   (disabled in still mode), a slider for t (← → on the canvas, Shift ×10), one chip per level to include it in the
 *   superposition with equal weight; reset ↺ "איפוס" returns to the props.
 * READ-OUTS  data-readout = key, the number in [data-value] (formatted) with its raw value in [data-num]:
 *   E        the selected level in the stated unit (data-exact "true" for the closed forms, "false" for roots)
 *   n        the quantum number (as the preset numbers it)
 *   nodes    sign changes of the drawn ψ; equals n − 1 for the wells and n for the oscillator
 *   count    levels offered (all bound states for finite and δ wells; data-all "false" for the infinite spectra)
 *   Pin      probability inside |x| < a (finite), |x| < 1/α (δ), |x| < d/2 (double δ), the classical interval (oscillator),
 *            [0, L] (infinite); Pout = 1 − Pin as a second read-out
 *   decay    1/κ of the selected level (finite, δ, double δ)
 *   evolve:  t, T (revival time 4L²/π; the period 2π of the oscillator), norm (∫|Ψ|², stays 1.000), Ex (⟨x⟩), Eh (⟨H⟩)
 * TASKS (ticked only by the learner's own action: a control, a key, a click; never by a step)
 *   nodes-3         a level whose drawn function has exactly 3 nodes
 *   finite-three    finite well with exactly 3 bound states (the z₀ slider)
 *   shallow-one     finite well with z₀ < π/2: one bound state
 *   double-odd      double δ with αd > 1: the odd bound state appears
 *   revival         infinite well, evolve, ≥ 2 levels: t within 1% of T = 4L²/π
 *   forbidden-prob  finite well, a level with Pout > 0.2
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import type { ComponentChildren } from 'preact';
import { markTask } from '~/progress/store';
import { motionAllowed } from '~/progress/settings';
import { subscribeSteps, type StepState } from '~/ui/steps';
import { useFigureCanvas, type FrameInfo, type Palette, type View } from './core/canvas';
import { withAlpha } from './core/ink';
import { drawAxes, makePlot, niceTicks, type Box, type Plot } from './core/plot';
import { iso } from './core/iso';
import { M, MathText } from './core/MathText';
import SimShell, { Toggle, WideSlider, type TaskDef } from './core/SimShell';
import {
  DEFAULTS,
  PRESET_IDS,
  PRESET_LABEL,
  RANGES,
  V0Of,
  buildWell,
  clampParams,
  components,
  decimal,
  evolveStats,
  fieldAt,
  fixed,
  indexOf,
  levelInfo,
  periodOf,
  peaksOf,
  psiWindow,
  tMaxOf,
  taskHolds,
  windowXs,
  z0Of,
  type CoeffInput,
  type ModeId,
  type PresetId,
  type ShowId,
  type TaskFacts,
  type Well,
  type WellParams,
} from './wellexplorer-model';

const DEFAULT_PRESET: PresetId = 'infinite';
const T_POS_MAX = 300;
const Z0_STEP = 0.05;
const ALPHA_STEP = 0.05;
const D_STEP = 0.05;
const L_STEP = 0.05;

const isPreset = (v: unknown): v is PresetId => typeof v === 'string' && (PRESET_IDS as string[]).includes(v);
const isShow = (v: unknown): v is ShowId => v === 'psi' || v === 'density' || v === 'both';
const isMode = (v: unknown): v is ModeId => v === 'levels' || v === 'evolve';
const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const ltr = iso;

function isCoeffs(v: unknown): v is CoeffInput[] {
  return Array.isArray(v) && v.every((c) => Array.isArray(c) && c.length >= 2 && c.slice(0, 3).every((x) => num(x) || x === undefined));
}
const toCoeffs = (v: unknown[][]): CoeffInput[] => v.map((c) => [Number(c[0]), Number(c[1]), c[2] === undefined ? 0 : Number(c[2])]);

interface State {
  preset: PresetId;
  L: number;
  V0: number;
  a: number;
  alpha: number;
  d: number;
  n: number;
  show: ShowId;
  mode: ModeId;
  coeffs: CoeffInput[] | null;
  t: number;
  playing: boolean;
}

export interface WellExplorerProps {
  id: string;
  preset: string;
  presets?: string[];
  modes?: string[];
  L?: number;
  V0?: number;
  a?: number;
  alpha?: number;
  d?: number;
  n?: number;
  show?: string;
  mode?: string;
  coeffs?: number[][];
  t?: number;
  playing?: boolean;
  maxLevels?: number;
  tasks?: string[];
}

const paramsOf = (s: State, maxLevels?: number): WellParams => ({ preset: s.preset, L: s.L, V0: s.V0, a: s.a, alpha: s.alpha, d: s.d, maxLevels });

/** every field in its range: parameters clamped, n a level that exists, t on the time axis */
function norm(s: State, maxLevels?: number): State {
  const c = clampParams(paramsOf(s, maxLevels));
  const w = buildWell(c);
  const comps = components(w, s.coeffs);
  const tMax = tMaxOf(periodOf(w, comps));
  return {
    ...s,
    L: c.L,
    V0: c.V0,
    a: c.a,
    alpha: c.alpha,
    d: c.d,
    n: w.nFirst + indexOf(w, s.n),
    t: clamp(s.t, 0, tMax),
  };
}

function fresh(props: WellExplorerProps): State {
  const preset = isPreset(props.preset) ? props.preset : DEFAULT_PRESET;
  const base: State = {
    preset,
    L: num(props.L) ? props.L : DEFAULTS.L,
    V0: num(props.V0) ? props.V0 : DEFAULTS.V0,
    a: num(props.a) ? props.a : DEFAULTS.a,
    alpha: num(props.alpha) ? props.alpha : DEFAULTS.alpha,
    d: num(props.d) ? props.d : DEFAULTS.d,
    n: num(props.n) ? props.n : preset === 'oscillator' ? 0 : 1,
    show: isShow(props.show) ? props.show : 'psi',
    mode: isMode(props.mode) ? props.mode : 'levels',
    coeffs: isCoeffs(props.coeffs) ? toCoeffs(props.coeffs) : null,
    t: num(props.t) ? props.t : 0,
    playing: props.playing === true,
  };
  return norm(base, props.maxLevels);
}

function applyStep(prev: State, st: StepState, maxLevels?: number): State {
  const next = { ...prev };
  let presetChanged = false;
  if (isPreset(st.preset) && st.preset !== prev.preset) {
    next.preset = st.preset;
    next.n = st.preset === 'oscillator' ? 0 : 1;
    next.t = 0;
    presetChanged = true;
  }
  if (num(st.L)) next.L = st.L;
  if (num(st.a)) next.a = st.a;
  if (num(st.V0)) next.V0 = st.V0;
  if (num(st.z0)) next.V0 = V0Of(clamp(st.z0, RANGES.z0[0], RANGES.z0[1]), clamp(next.a, RANGES.a[0], RANGES.a[1]));
  if (num(st.alpha)) next.alpha = st.alpha;
  if (num(st.d)) next.d = st.d;
  if (num(st.n)) next.n = st.n;
  if (isShow(st.show)) next.show = st.show;
  if (isMode(st.mode)) next.mode = st.mode;
  if (isCoeffs(st.coeffs)) next.coeffs = toCoeffs(st.coeffs);
  else if (presetChanged && !('coeffs' in st)) next.coeffs = null;
  if (num(st.t)) next.t = st.t;
  if (typeof st.playing === 'boolean') next.playing = st.playing;
  return norm(next, maxLevels);
}

const keyOf = (s: State) =>
  [s.preset, s.L, s.V0, s.a, s.alpha, s.d, s.n, s.show, s.mode, JSON.stringify(s.coeffs), s.t.toFixed(6), s.playing].join('|');

// ----------------------------------------------------------------------------------------------- tasks

function factsOf(s: State, maxLevels?: number): TaskFacts {
  const w = buildWell(paramsOf(s, maxLevels));
  const info = levelInfo(w, indexOf(w, s.n));
  const comps = components(w, s.coeffs);
  return {
    preset: s.preset,
    mode: s.mode,
    nodes: info.nodes,
    Pout: info.Pout,
    z0: z0Of(s.V0, s.a),
    alpha: s.alpha,
    d: s.d,
    t: s.t,
    T: w.T,
    components: comps.length,
  };
}

// --------------------------------------------------------------------------------------------- drawing

interface Geo {
  top: Plot;
  bot: Plot | null;
}

function geometry(view: View, w: Well, evolve: boolean, yBot?: [number, number]): Geo {
  const narrow = view.w < 420;
  const l = narrow ? 40 : 54;
  const r = 14;
  const top = 18;
  const bottomPad = 30;
  const gap = 46;
  const wBox = view.w - l - r;
  const avail = view.h - top - bottomPad - (evolve ? gap : 0);
  const hTop = evolve ? Math.round(avail * 0.54) : avail;
  const topBox: Box = { x: l, y: top, w: wBox, h: hTop };
  const xticks = niceTicks(w.x0, w.x1, narrow ? 4 : 7);
  const fmt = (v: number) => decimal(v, 1);
  const topPlot = makePlot(topBox, { min: w.x0, max: w.x1, ticks: xticks, format: fmt }, { min: w.y0, max: w.y1, ticks: niceTicks(w.y0, w.y1, 5), format: fmt });
  if (!evolve || !yBot) return { top: topPlot, bot: null };
  const botBox: Box = { x: l, y: top + hTop + gap, w: wBox, h: avail - hTop };
  const botPlot = makePlot(botBox, { min: w.x0, max: w.x1, ticks: xticks, format: fmt }, { min: yBot[0], max: yBot[1], ticks: niceTicks(yBot[0], yBot[1], 4), format: fmt });
  return { top: topPlot, bot: botPlot };
}

function lab(
  ctx: CanvasRenderingContext2D,
  c: Palette,
  text: string,
  x: number,
  y: number,
  o: { align?: CanvasTextAlign; color?: string; size?: number; base?: CanvasTextBaseline; weight?: number } = {},
) {
  ctx.save();
  ctx.font = `${o.weight ?? 600} ${o.size ?? 12}px ${c.fontUi}`;
  ctx.direction = 'ltr';
  ctx.textAlign = o.align ?? 'left';
  ctx.textBaseline = o.base ?? 'alphabetic';
  ctx.fillStyle = o.color ?? c.ink;
  ctx.fillText(text, x, y);
  ctx.restore();
}

/** diagonal lines over the region `path` draws (the callback builds the path), clipped to it */
function hatch(ctx: CanvasRenderingContext2D, path: () => void, box: Box, color: string, spacing = 6, width = 1.4) {
  ctx.save();
  ctx.beginPath();
  path();
  ctx.clip();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  for (let k = -box.h; k < box.w + box.h; k += spacing) {
    ctx.moveTo(box.x + k, box.y + box.h);
    ctx.lineTo(box.x + k + box.h, box.y);
  }
  ctx.stroke();
  ctx.restore();
}

function clipTo(ctx: CanvasRenderingContext2D, box: Box) {
  ctx.beginPath();
  ctx.rect(box.x, box.y - 2, box.w, box.h + 4);
  ctx.clip();
}

const maxAbs = (a: ArrayLike<number>) => {
  let m = 0;
  for (let k = 0; k < a.length; k++) m = Math.max(m, Math.abs(a[k]!));
  return m;
};

/** a polyline through (xs[k], f(k)) in plot coordinates */
function line(ctx: CanvasRenderingContext2D, plot: Plot, xs: ArrayLike<number>, ys: (k: number) => number) {
  ctx.beginPath();
  for (let k = 0; k < xs.length; k++) {
    const X = plot.px(xs[k]!);
    const Y = plot.py(ys(k));
    if (k === 0) ctx.moveTo(X, Y);
    else ctx.lineTo(X, Y);
  }
}

function drawTop(
  ctx: CanvasRenderingContext2D,
  col: Palette,
  plot: Plot,
  w: Well,
  sel: number,
  show: ShowId,
  info: ReturnType<typeof levelInfo>,
  grid: Palette,
) {
  const { box, px, py } = plot;
  drawAxes(ctx, plot, grid);
  lab(ctx, col, w.preset === 'oscillator' ? 'E, V  [ħω]' : 'E, V', box.x, box.y - 6, { color: col.ink2, size: 11 });
  lab(ctx, col, w.preset === 'oscillator' ? 'ξ' : 'x', box.x + box.w, box.y + box.h + 28, { align: 'right', color: col.ink2, size: 11 });

  const E = w.energies[sel]!;

  // the classically forbidden region of the selected level: between E and V(x) where E < V
  if (info) {
    for (const [u, v] of w.forbidden(sel)) {
      const m = 80;
      const path = () => {
        for (let k = 0; k <= m; k++) {
          const x = u + ((v - u) * k) / m;
          const y = Math.min(w.vAt(x), w.y1);
          if (k === 0) ctx.moveTo(px(x), py(y));
          else ctx.lineTo(px(x), py(y));
        }
        ctx.lineTo(px(v), py(E));
        ctx.lineTo(px(u), py(E));
        ctx.closePath();
      };
      hatch(ctx, path, box, col.forbidden, 6, 1.6);
    }
  }

  // levels
  ctx.save();
  clipTo(ctx, box);
  for (let i = 0; i < w.count; i++) {
    const y = py(w.energies[i]!);
    const [u, v] = w.levelSpan(i);
    const selected = i === sel;
    if (w.preset !== 'infinite') {
      ctx.strokeStyle = withAlpha(col.level, 0.3);
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 5]);
      ctx.beginPath();
      ctx.moveTo(box.x, y);
      ctx.lineTo(box.x + box.w, y);
      ctx.stroke();
    }
    ctx.strokeStyle = selected ? col.level : withAlpha(col.level, 0.8);
    ctx.lineWidth = selected ? 2.6 : 1.5;
    ctx.setLineDash([7, 5]);
    ctx.beginPath();
    ctx.moveTo(px(u), y);
    ctx.lineTo(px(v), y);
    ctx.stroke();
  }
  ctx.restore();

  // the potential
  ctx.save();
  clipTo(ctx, box);
  ctx.strokeStyle = col.curve;
  ctx.lineWidth = 2.8;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  w.potential.forEach(([x, y], k) => (k === 0 ? ctx.moveTo(px(x), py(y)) : ctx.lineTo(px(x), py(y))));
  ctx.stroke();
  for (const sx of w.spikes) {
    const X = px(sx);
    const y0 = py(0);
    const yb = box.y + box.h - 3;
    ctx.beginPath();
    ctx.moveTo(X, y0);
    ctx.lineTo(X, yb - 9);
    ctx.stroke();
    ctx.fillStyle = col.curve;
    ctx.beginPath();
    ctx.moveTo(X, yb);
    ctx.lineTo(X - 5, yb - 11);
    ctx.lineTo(X + 5, yb - 11);
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();

  // the selected eigenfunction on its level
  const xs = windowXs(w);
  const psi = psiWindow(w, sel);
  const peak = maxAbs(psi) || 1;
  const amp = Math.max(w.gap(sel), 0.07 * (w.y1 - w.y0));
  const sPsi = amp / peak;
  const sDen = amp / (peak * peak);
  ctx.save();
  clipTo(ctx, box);
  if (show === 'density' || show === 'both') {
    ctx.beginPath();
    ctx.moveTo(px(xs[0]!), py(E));
    for (let k = 0; k < xs.length; k++) ctx.lineTo(px(xs[k]!), py(E + sDen * psi[k]! * psi[k]!));
    ctx.lineTo(px(xs[xs.length - 1]!), py(E));
    ctx.closePath();
    ctx.fillStyle = col.densityFill;
    ctx.fill();
    line(ctx, plot, xs, (k) => E + sDen * psi[k]! * psi[k]!);
    ctx.strokeStyle = col.density;
    ctx.lineWidth = show === 'both' ? 1.6 : 2.4;
    ctx.stroke();
  }
  if (show === 'psi' || show === 'both') {
    line(ctx, plot, xs, (k) => E + sPsi * psi[k]!);
    ctx.strokeStyle = col.psiRe;
    ctx.lineWidth = 2.6;
    ctx.stroke();
  }
  // nodes: small hollow circles on the level
  for (const x of info.nodeXs) {
    ctx.beginPath();
    ctx.arc(px(x), py(E), 4, 0, Math.PI * 2);
    ctx.fillStyle = col.paper;
    ctx.fill();
    ctx.strokeStyle = col.ink;
    ctx.lineWidth = 1.8;
    ctx.stroke();
  }
  ctx.restore();

  // level numbers at the left edge; a level closer than a label height to one already labelled goes unlabelled
  // (the selected level is always labelled first)
  const labelled: number[] = [];
  const order = [sel, ...Array.from({ length: w.count }, (_, i) => i).filter((i) => i !== sel)];
  for (const i of order) {
    const y = py(w.energies[i]!);
    if (labelled.some((v) => Math.abs(v - y) < 14)) continue;
    labelled.push(y);
    const selected = i === sel;
    lab(ctx, col, String(i + w.nFirst), box.x + 5, y - 4, { align: 'left', color: selected ? col.ink : col.ink2, size: selected ? 13 : 11, weight: selected ? 700 : 500 });
  }
}

function drawBottom(ctx: CanvasRenderingContext2D, col: Palette, plot: Plot, w: Well, comps: ReturnType<typeof components>, t: number, ex: number, grid: Palette) {
  const { box, px, py } = plot;
  drawAxes(ctx, plot, grid);
  lab(ctx, col, w.preset === 'oscillator' ? 'ξ' : 'x', box.x + box.w, box.y + box.h + 28, { align: 'right', color: col.ink2, size: 11 });
  lab(ctx, col, 'Ψ(x, t)', box.x, box.y - 6, { color: col.ink2, size: 11 });
  const xs = windowXs(w);
  const f = fieldAt(w, comps, t);
  // well edges, faint
  ctx.save();
  clipTo(ctx, box);
  ctx.strokeStyle = withAlpha(col.ink3, 0.6);
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 4]);
  for (const x of w.edges) {
    ctx.beginPath();
    ctx.moveTo(px(x), box.y);
    ctx.lineTo(px(x), box.y + box.h);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  // the zero line
  ctx.strokeStyle = col.ink3;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(box.x, py(0));
  ctx.lineTo(box.x + box.w, py(0));
  ctx.stroke();
  // |Ψ|²: area and line
  ctx.beginPath();
  ctx.moveTo(px(xs[0]!), py(0));
  for (let k = 0; k < xs.length; k++) ctx.lineTo(px(xs[k]!), py(f.d[k]!));
  ctx.lineTo(px(xs[xs.length - 1]!), py(0));
  ctx.closePath();
  ctx.fillStyle = col.densityFill;
  ctx.fill();
  line(ctx, plot, xs, (k) => f.d[k]!);
  ctx.strokeStyle = col.density;
  ctx.lineWidth = 1.8;
  ctx.stroke();
  // Re Ψ solid, Im Ψ dashed
  line(ctx, plot, xs, (k) => f.re[k]!);
  ctx.strokeStyle = col.psiRe;
  ctx.lineWidth = 2.4;
  ctx.stroke();
  line(ctx, plot, xs, (k) => f.im[k]!);
  ctx.strokeStyle = col.psiIm;
  ctx.lineWidth = 2.4;
  ctx.setLineDash([7, 5]);
  ctx.stroke();
  ctx.setLineDash([]);
  // ⟨x⟩
  ctx.strokeStyle = col.classical;
  ctx.lineWidth = 2;
  ctx.setLineDash([2, 4]);
  ctx.beginPath();
  ctx.moveTo(px(ex), box.y);
  ctx.lineTo(px(ex), box.y + box.h);
  ctx.stroke();
  ctx.restore();
}

// ----------------------------------------------------------------------------------------------- hooks

/** true on a phone-width screen (≤ 520 px); false on the server and at first render */
function useNarrow(): boolean {
  const [narrow, setNarrow] = useState(false);
  useEffect(() => {
    const mq = window.matchMedia('(max-width: 520px)');
    const on = () => setNarrow(mq.matches);
    on();
    mq.addEventListener('change', on);
    return () => mq.removeEventListener('change', on);
  }, []);
  return narrow;
}

/** whether animation is allowed (still mode, reduced motion); true on the server and at first render */
function useMotion(): boolean {
  const [ok, setOk] = useState(true);
  useEffect(() => {
    const on = () => setOk(motionAllowed());
    on();
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    window.addEventListener('quantum1lab:settings', on);
    mq.addEventListener('change', on);
    return () => {
      window.removeEventListener('quantum1lab:settings', on);
      mq.removeEventListener('change', on);
    };
  }, []);
  return ok;
}

// -------------------------------------------------------------------------------------------- component

const SUB = '₀₁₂₃₄₅₆₇₈₉';
const sub = (n: number) => String(n).replace(/\d/g, (d) => SUB[Number(d)]!);

const tPos = (t: number, tMax: number) => Math.round((T_POS_MAX * t) / tMax);
const tOfPos = (v: number, tMax: number) => (tMax * v) / T_POS_MAX;

export default function WellExplorer(props: WellExplorerProps) {
  const [s, setS] = useState<State>(() => fresh(props));
  const [live, setLive] = useState('');
  const stepKey = useRef<string | null>(null);
  const learnerActed = useRef(false);
  const prevState = useRef<State | null>(null);
  const narrow = useNarrow();
  const motion = useMotion();
  const maxLevels = props.maxLevels;

  const params = paramsOf(s, maxLevels);
  const w = buildWell(params);
  const sel = indexOf(w, s.n);
  const info = useMemo(() => levelInfo(w, sel), [w.key, sel]);
  const comps = useMemo(() => components(w, s.coeffs), [w.key, JSON.stringify(s.coeffs)]);
  const period = periodOf(w, comps);
  const tMax = tMaxOf(period);
  const evolve = s.mode === 'evolve';
  const stats = evolve ? evolveStats(w, comps, s.t) : null;
  const modes = (props.modes ?? ['levels', 'evolve']).filter(isMode);
  const offered = (props.presets ?? PRESET_IDS).filter(isPreset);
  const tasks: TaskDef[] = (props.tasks ?? []).map((id) => ({ id, label: <MathText text={TASK_LABEL[id] ?? id} /> }));

  /** the learner's own change: the only path that can tick a task (see the task effect below) */
  const userSet = (next: State) => {
    learnerActed.current = true;
    setS(norm(next, maxLevels));
  };

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        setS((prev) => {
          const next = applyStep(prev, st, maxLevels);
          stepKey.current = keyOf(next);
          learnerActed.current = false;
          return next;
        });
      }),
    [props.id],
  );

  // a task ticks when its condition turns from false to true through the learner's own action (a control, a key, a click,
  // or the animation the learner started); never in a step's state, nor in the exact state the last step produced
  useEffect(() => {
    const prev = prevState.current;
    prevState.current = s;
    if (!prev || !learnerActed.current || !props.tasks?.length) return;
    if (keyOf(s) === stepKey.current) return;
    const now = factsOf(s, maxLevels);
    const before = factsOf(prev, maxLevels);
    for (const id of props.tasks) if (taskHolds(id, now) && !taskHolds(id, before)) markTask(`${props.id}:${id}`);
  }, [s]);

  // the superposition runs in real time: one period in 8 seconds, looping at the end of the axis
  useEffect(() => {
    if (!s.playing || !evolve || !motion) return;
    let raf = 0;
    let last = performance.now();
    let acc = 0;
    let visible = true;
    const el = canvasRef.current?.closest('.sim') ?? canvasRef.current;
    const io = el ? new IntersectionObserver((es) => (visible = es.some((e) => e.isIntersecting))) : null;
    if (el && io) io.observe(el);
    const tick = (now: number) => {
      raf = requestAnimationFrame(tick);
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      acc += dt;
      if (!visible || acc < 1 / 40) return;
      const step = acc;
      acc = 0;
      setS((prev) => {
        // a frame queued before the pause click must not move t after it
        if (!prev.playing) return prev;
        const wp = buildWell(paramsOf(prev, maxLevels));
        const P = periodOf(wp, components(wp, prev.coeffs));
        let t = prev.t + (step * P) / 8;
        if (t > tMaxOf(P)) t -= tMaxOf(P);
        return { ...prev, t };
      });
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      io?.disconnect();
    };
  }, [s.playing, evolve, motion, w.key]);

  useEffect(() => {
    const id = setTimeout(() => {
      const parts = [`${PRESET_LABEL[s.preset]}.`, `רמה ${s.n}`, `אנרגיה ${decimal(info.E, 3)}`, `צמתים ${info.nodes}`];
      if (evolve && stats) parts.push(`זמן ${decimal(s.t, 3)}`, `נורמה ${fixed(stats.norm, 3)}`);
      setLive(parts.join(', ') + '.');
    }, 300);
    return () => clearTimeout(id);
  }, [s.preset, s.n, s.t, s.mode, w.key]);

  const bot = useMemo(() => {
    if (!evolve) return undefined;
    const pk = peaksOf(w, comps);
    const hi = Math.max(pk.dens, pk.amp, 1e-6) * 1.12;
    return [-pk.amp * 1.12, hi] as [number, number];
  }, [evolve, w.key, JSON.stringify(s.coeffs)]);

  // ----- drawing
  const draw = ({ ctx, view, palette: col }: FrameInfo) => {
    const geo = geometry(view, w, evolve, bot);
    const grid = { ...col, rule: withAlpha(col.ink3, 0.18) };
    drawTop(ctx, col, geo.top, w, sel, s.show, info, grid);
    if (geo.bot && stats) drawBottom(ctx, col, geo.bot, w, comps, s.t, stats.ex, grid);
  };
  const { canvasRef, invalidate, viewRef } = useFigureCanvas(draw, { worldWidth: 1.6, worldHeight: 1, animate: false });
  useEffect(invalidate, [s, narrow]);

  /** a click or a drag on the top panel selects the level nearest the pointer */
  const pick = (e: PointerEvent) => {
    const view = viewRef.current;
    if (!view) return;
    const canvas = e.currentTarget as HTMLCanvasElement;
    const rect = canvas.getBoundingClientRect();
    const geo = geometry(view, w, evolve, bot);
    const y = e.clientY - rect.top;
    const { box, py } = geo.top;
    if (y < box.y - 6 || y > box.y + box.h + 6) return;
    let best = sel;
    let bd = Infinity;
    for (let i = 0; i < w.count; i++) {
      const dd = Math.abs(py(w.energies[i]!) - y);
      if (dd < bd) {
        bd = dd;
        best = i;
      }
    }
    if (best !== sel) userSet({ ...s, n: best + w.nFirst });
  };
  const dragging = useRef(false);
  const onPointerDown = (e: PointerEvent) => {
    dragging.current = true;
    (e.currentTarget as HTMLCanvasElement).setPointerCapture?.(e.pointerId);
    pick(e);
  };
  const onPointerMove = (e: PointerEvent) => {
    if (dragging.current) pick(e);
  };
  const onPointerUp = () => {
    dragging.current = false;
  };
  const onKeyDown = (e: KeyboardEvent) => {
    const k = e.shiftKey ? 10 : 1;
    if (e.key === 'ArrowUp' || e.key === '+') {
      e.preventDefault();
      userSet({ ...s, n: s.n + 1 });
    } else if (e.key === 'ArrowDown' || e.key === '-') {
      e.preventDefault();
      userSet({ ...s, n: s.n - 1 });
    } else if (evolve && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) {
      e.preventDefault();
      const dt = ((e.key === 'ArrowRight' ? 1 : -1) * k * tMax) / T_POS_MAX;
      userSet({ ...s, t: s.t + dt });
    } else if (evolve && e.key === ' ') {
      e.preventDefault();
      userSet({ ...s, playing: !s.playing });
    }
  };

  // ----- read-outs
  const ro = (name: string, lead: string, text: string, value?: number | null, extra: Record<string, string> = {}, tail?: ComponentChildren) => (
    <span data-readout={name} {...extra}>
      {lead}{' '}
      <b class="q">
        <span data-value data-num={value === undefined || value === null ? undefined : String(value)}>
          {/[֐-׿]/.test(text) ? (
            <bdi dir="rtl">
              <MathText text={text} />
            </bdi>
          ) : (
            <M>{text}</M>
          )}
        </span>
      </b>
      {tail}
    </span>
  );

  const osc = s.preset === 'oscillator';
  const eTail: ComponentChildren =
    s.preset === 'infinite' ? (
      <>
        {' '}
        <M>(= {decimal(info.E / w.energies[0]!, 0)}·E₁, ħ²/mL₀²)</M>
      </>
    ) : osc ? (
      <>
        {' '}
        <M>ħω</M>
      </>
    ) : (
      <>
        {' '}
        <M>ħ²/mL₀²</M> ({w.exact ? 'מדויק' : 'שורש מספרי'})
      </>
    );

  const readout = (
    <>
      {ro('E', 'E =', decimal(info.E, 3), info.E, { 'data-exact': String(w.exact) }, eTail)}
      {ro('n', '', `n = ${s.n}`, s.n)}
      {ro('nodes', 'צמתים:', String(info.nodes), info.nodes)}
      {ro('count', 'מצבים קשורים:', w.finiteSpectrum ? String(w.count) : `${w.count}`, w.count, { 'data-all': String(w.finiteSpectrum) }, w.finiteSpectrum ? undefined : <> (מוצגים; יש אינסוף)</>)}
      {ro('Pin', 'P בתוך הבור =', decimal(info.Pin, 3), info.Pin)}
      {ro('Pout', 'P מחוץ לבור =', decimal(info.Pout, 3), info.Pout)}
      {info.decay !== null && ro('decay', 'אורך דעיכה 1/κ =', decimal(info.decay, 3), info.decay)}
      {evolve && stats && (
        <>
          {ro('t', '', `t = ${decimal(s.t, 3)}`, s.t)}
          {w.T !== null && ro('T', osc ? 'מחזור:' : 'זמן החזרה:', `T = ${decimal(w.T, 3)}`, w.T)}
          {ro('norm', '∫|Ψ|² =', fixed(stats.norm, 3), stats.norm)}
          {ro('Ex', '⟨x⟩ =', decimal(stats.ex, 3), stats.ex)}
          {ro('dx', 'Δx =', decimal(stats.dx, 3), stats.dx)}
          {ro(
            'c2',
            'הסתברויות:',
            comps.map((c) => `|c${sub(c.n)}|² = ${(c.cr * c.cr + c.ci * c.ci).toFixed(2)}`).join(', '),
            comps.reduce((t, c) => t + c.cr * c.cr + c.ci * c.ci, 0),
            { 'data-probs': comps.map((c) => (c.cr * c.cr + c.ci * c.ci).toFixed(6)).join(','), 'data-ns': comps.map((c) => c.n).join(',') },
          )}
          {ro('Eh', '⟨H⟩ =', decimal(stats.eh, 3), stats.eh)}
        </>
      )}
    </>
  );

  // ----- controls
  const swatch = (children: ComponentChildren) => (
    <svg width="28" height="12" viewBox="0 0 28 12" aria-hidden="true" style={{ flex: 'none' }}>
      {children}
    </svg>
  );
  const legendItem = (key: string, sw: ComponentChildren, text: string) => (
    <li key={key} style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
      {swatch(sw)}
      <span>{text}</span>
    </li>
  );
  const legend = (
    <ul
      aria-label="מקרא"
      style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 16px', margin: 0, padding: 0, listStyle: 'none', fontSize: '0.82rem', color: 'var(--ink-2)', width: '100%' }}
    >
      {legendItem('v', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--curve)', strokeWidth: 3 }} />, 'פוטנציאל V(x)')}
      {legendItem('e', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--level)', strokeWidth: 2, strokeDasharray: '6 4' }} />, 'רמת אנרגיה')}
      {s.show !== 'density' && legendItem('p', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--psi-re)', strokeWidth: 2.5 }} />, 'ψ(x)')}
      {s.show !== 'psi' &&
        legendItem(
          'd',
          <>
            <rect x="1" y="2" width="26" height="9" style={{ fill: 'var(--density-fill)' }} />
            <line x1="1" y1="2" x2="27" y2="2" style={{ stroke: 'var(--density)', strokeWidth: 2 }} />
          </>,
          '|ψ(x)|²',
        )}
      {s.preset !== 'infinite' &&
        legendItem(
          'f',
          <>
            <rect x="1" y="1" width="26" height="10" style={{ fill: 'var(--forbidden)' }} />
            {[4, 10, 16, 22].map((x) => (
              <line key={x} x1={x} y1="11" x2={x + 8} y2="1" style={{ stroke: 'var(--forbidden)', strokeWidth: 1.6 }} />
            ))}
          </>,
          'אזור אסור קלאסית',
        )}
      {evolve && legendItem('re', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--psi-re)', strokeWidth: 2.5 }} />, 'Re Ψ')}
      {evolve && legendItem('im', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--psi-im)', strokeWidth: 2.5, strokeDasharray: '6 4' }} />, 'Im Ψ')}
      {evolve &&
        legendItem(
          'dd',
          <>
            <rect x="1" y="2" width="26" height="9" style={{ fill: 'var(--density-fill)' }} />
            <line x1="1" y1="2" x2="27" y2="2" style={{ stroke: 'var(--density)', strokeWidth: 2 }} />
          </>,
          '|Ψ|²',
        )}
      {evolve && legendItem('x', <line x1="14" y1="0" x2="14" y2="12" style={{ stroke: 'var(--classical)', strokeWidth: 2, strokeDasharray: '2 3' }} />, '⟨x⟩')}
    </ul>
  );

  const z0 = z0Of(s.V0, s.a);
  const included = new Set(comps.map((c) => c.n));
  const toggleComp = (n: number) => {
    const next = new Set(included);
    if (next.has(n)) {
      if (next.size > 1) next.delete(n);
    } else next.add(n);
    userSet({ ...s, coeffs: [...next].sort((p, q) => p - q).map((k) => [k, 1, 0] as CoeffInput) });
  };

  const controls = (
    <>
      {legend}
      {offered.length > 1 && (
        <div class="group" role="group" aria-label="הפוטנציאל">
          {offered.map((id) => (
            <Toggle
              key={id}
              label={<bdi dir="auto">{PRESET_LABEL[id]}</bdi>}
              on={s.preset === id}
              onChange={() => s.preset !== id && userSet(applyStep(s, { preset: id }, maxLevels))}
            />
          ))}
        </div>
      )}
      <div class="group" role="group" aria-label="מה מציירים">
        {modes.length > 1 && (
          <>
            <Toggle label="רמות" on={!evolve} onChange={() => userSet({ ...s, mode: 'levels', playing: false })} />
            <Toggle label="התפתחות בזמן" on={evolve} onChange={() => userSet({ ...s, mode: 'evolve' })} />
            <span class="sep" aria-hidden="true" />
          </>
        )}
        <Toggle label={<bdi dir="ltr">ψ</bdi>} on={s.show === 'psi'} onChange={() => userSet({ ...s, show: 'psi' })} />
        <Toggle label={<bdi dir="ltr">|ψ|²</bdi>} on={s.show === 'density'} onChange={() => userSet({ ...s, show: 'density' })} />
        <Toggle label="שניהם" on={s.show === 'both'} onChange={() => userSet({ ...s, show: 'both' })} />
      </div>
      {w.count > 1 && (
        <WideSlider
          label={osc ? 'n: מספר הרמה (מ-0)' : 'n: מספר הרמה (מ-1)'}
          value={s.n}
          min={w.nFirst}
          max={w.nFirst + w.count - 1}
          step={1}
          format={(v) => String(v)}
          onChange={(v) => userSet({ ...s, n: v })}
        />
      )}
      {s.preset === 'infinite' && (
        <WideSlider label="L: רוחב הבור" value={s.L} min={RANGES.L[0]} max={RANGES.L[1]} step={L_STEP} format={(v) => decimal(v, 2)} onChange={(v) => userSet({ ...s, L: v })} />
      )}
      {s.preset === 'finite' && (
        <WideSlider
          label="z₀ = a√(2V₀): עוצמת הבור"
          value={Math.round(z0 / Z0_STEP) * Z0_STEP}
          min={RANGES.z0[0]}
          max={RANGES.z0[1]}
          step={Z0_STEP}
          format={(v) => decimal(v === Math.round(z0 / Z0_STEP) * Z0_STEP ? z0 : v, 2)}
          onChange={(v) => userSet({ ...s, V0: V0Of(v, s.a) })}
        />
      )}
      {(s.preset === 'delta' || s.preset === 'double-delta') && (
        <WideSlider label="α: עוצמת ה-δ" value={s.alpha} min={RANGES.alpha[0]} max={RANGES.alpha[1]} step={ALPHA_STEP} format={(v) => decimal(v, 2)} onChange={(v) => userSet({ ...s, alpha: v })} />
      )}
      {s.preset === 'double-delta' && (
        <WideSlider label="d: המרחק בין הבורות" value={s.d} min={RANGES.d[0]} max={RANGES.d[1]} step={D_STEP} format={(v) => decimal(v, 2)} onChange={(v) => userSet({ ...s, d: v })} />
      )}
      {evolve && (
        <>
          <div class="group" role="group" aria-label="הרצה בזמן">
            <button
              type="button"
              class={`toggle ${s.playing && motion ? 'on' : ''}`}
              aria-pressed={s.playing && motion}
              aria-label={s.playing ? 'עצירה' : 'הפעלה'}
              disabled={!motion}
              title={motion ? undefined : 'מצב שקט: התנועה כבויה'}
              onClick={() => userSet({ ...s, playing: !s.playing })}
            >
              {s.playing ? '⏸ עצירה' : '▶ הפעלה'}
            </button>
            {w.count > 1 &&
              Array.from({ length: w.count }, (_, i) => i + w.nFirst).map((n) => (
                <Toggle key={n} label={<bdi dir="ltr">n = {n}</bdi>} on={included.has(n)} onChange={() => toggleComp(n)} />
              ))}
          </div>
          <WideSlider
            label="t: הזמן"
            value={tPos(s.t, tMax)}
            min={0}
            max={T_POS_MAX}
            step={1}
            format={(v) => decimal(v === tPos(s.t, tMax) ? s.t : tOfPos(v, tMax), 3)}
            onChange={(v) => userSet({ ...s, t: tOfPos(v, tMax), playing: false })}
          />
        </>
      )}
    </>
  );

  return (
    <SimShell
      fig={props.id}
      label={`איור חי: ${PRESET_LABEL[s.preset]}. למעלה הפוטנציאל, הרמות והפונקציה של רמה ${s.n}${evolve ? ', למטה Ψ של צירוף בזמן' : ''}. אנרגיית הרמה ${decimal(info.E, 3)}, מספר הצמתים ${info.nodes}. במקלדת: חצים למעלה ולמטה בוחרים רמה${evolve ? ', חצים ימינה ושמאלה מזיזים את הזמן, רווח מפעיל' : ''}.`}
      canvasRef={canvasRef}
      aspect={evolve ? (narrow ? 0.72 : 1.05) : narrow ? 1.1 : 1.6}
      live={live}
      tasks={tasks}
      cursor="ns-resize"
      onKeyDown={onKeyDown}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onReset={() => {
        const f = fresh(props);
        stepKey.current = null;
        learnerActed.current = false;
        setS(f);
        setLive('האיור אופס.');
      }}
      readout={readout}
      controls={controls}
    />
  );
}

const TASK_LABEL: Record<string, string> = {
  'nodes-3': `בחרו רמה שלפונקציה שלה בדיוק שלושה צמתים, וספרו אותם על הציור.`,
  'finite-three': `בבור הסופי: הזיזו את ${ltr('z₀')} עד שיש בבור בדיוק שלושה מצבים קשורים.`,
  'shallow-one': `בבור הסופי: הקטינו את ${ltr('z₀')} מתחת ל-${ltr('π/2')} וראו כמה מצבים קשורים נשארים.`,
  'double-odd': `בשני בורות ${ltr('δ')}: הגדילו את ${ltr('αd')} מעבר ל-${ltr('1')} עד שמופיע המצב האי-זוגי.`,
  revival: `בבור האינסופי, בהתפתחות בזמן: הזיזו את הזמן עד ${ltr('t = T')} (זמן החזרה) וראו מה קורה לצורה של ${ltr('|Ψ|²')}.`,
  'forbidden-prob': `בבור הסופי: מצאו רמה שההסתברות למצוא את החלקיק מחוץ לבור גדולה מ-${ltr('0.2')}.`,
};
