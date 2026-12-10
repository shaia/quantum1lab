/**
 * GraphicalQuantization: the graphical solution of the finite well (lesson 5.3). Left (above on a phone): the (ξ, η)
 * plane with the quarter circle ξ² + η² = z₀² (ink), the curve ξ tan ξ of the even states (Re-ψ colour, solid) and
 * −ξ cot ξ of the odd states (Im-ψ colour, dashed), and a marker with its number at every intersection. The poles of
 * tan and cot are gaps in the curves, never vertical lines. Right (below on a phone): the well V = −V₀ for |x| < a with
 * one dashed level per root, at E/V₀ = −(η/z₀)²; the highlighted level carries its wave function ψ and its classically
 * forbidden region hatched. Every root, the curves and the count come from src/physics/wells.ts through
 * graphicalquantization-model.ts; nothing is solved here.
 *
 * UNITS. Engine units ħ = m = 1. The axes are dimensionless: ξ = ka and η = κa (k = √(2m(E + V₀))/ħ, κ = √(−2mE)/ħ), with
 * z₀ = a√(2mV₀)/ħ. The inset's x axis is x/a, its y axis E/V₀ (0 = the edge of the well, −1 = its bottom).
 *
 * Use:   <Spread figure={GraphicalQuantization} figureProps={{ z0: 4, tasks: ['three-states'] }}>
 *        <Step fig="fig-5-3a" set={{ z0: 2.2, show: 'even' }}>
 *
 * PROPS (all optional; `id` is added by the Spread)
 *   z0         z₀ = a√(2mV₀)/ħ, 0.2 … 15, default 4                                                         (step)
 *   V0, a      alternative to z0 (z₀ = a√(2V₀); a defaults to 1). In a step: V0 or a alone moves z₀            (step)
 *   show       'even' | 'odd' | 'both' (default 'both'): which curves are drawn                                (step)
 *   highlight  index (0-based) of the root shown in the inset with its ψ (default 0)                           (step)
 *   tasks      task ids below
 * STEP KEYS  z0, V0, a, show, highlight. A step never ticks a task, nor does the z₀ the last step set.
 * CONTROLS   a z₀ slider (also ← → on the canvas, Shift ×10), the curves chips, one chip per root to highlight it (also
 *   ↑ ↓ on the canvas, or a click near a marker); reset ↺ "איפוס" returns to the props.
 * READ-OUTS  data-readout = key, the number in [data-value] (formatted) with its raw value in [data-num]:
 *   z0        z₀ (also shows V₀ and a)
 *   count     number of bound states, ⌈2z₀/π⌉
 *   roots     the ξ of every root, ascending (data-values = the list; data-num = the highlighted root's ξ)
 *   energies  E/V₀ of every root (data-values = the list; data-num = the highlighted one's)
 *   next      the z₀ at which the next state appears, N·π/2 with N the count (data-num)
 *   root      the highlighted root in detail: its number, parity, ξ, η (data-num = its number)
 * TASKS (ticked only by the learner moving z₀; never by a step)
 *   one-state     z₀ < π/2
 *   three-states  exactly three bound states
 *   threshold     z₀ stopped just above a threshold nπ/2 (within 1 % of it)
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import type { ComponentChildren } from 'preact';
import { markTask } from '~/progress/store';
import { subscribeSteps, type StepState } from '~/ui/steps';
import { useFigureCanvas, type FrameInfo, type Palette, type View } from './core/canvas';
import { withAlpha } from './core/ink';
import { drawAxes, makePlot, niceTicks, type Box, type Plot } from './core/plot';
import { iso } from './core/iso';
import { M, MathText } from './core/MathText';
import SimShell, { Toggle, WideSlider, type TaskDef } from './core/SimShell';
import { finiteWellPsi } from '~/physics/wells';
import {
  DEFAULT_Z0,
  PARITY_LABEL,
  SHOW_IDS,
  TASKS,
  Z0_MAX,
  Z0_MIN,
  Z0Gate,
  V0Of,
  clampZ0,
  curves,
  decimal,
  normState,
  piLabel,
  solve,
  taskHolds,
  thresholds,
  z0Of,
  type Curves,
  type Root,
  type ShowId,
  type Solution,
  type State,
} from './graphicalquantization-model';

const ltr = iso;
const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const isShow = (v: unknown): v is ShowId => typeof v === 'string' && (SHOW_IDS as string[]).includes(v);
const Z0_STEP = 0.01;

export interface GraphicalQuantizationProps {
  id: string;
  z0?: number;
  V0?: number;
  a?: number;
  show?: string;
  highlight?: number;
  tasks?: string[];
}

function fresh(props: GraphicalQuantizationProps): State {
  const a = num(props.a) && props.a > 0 ? props.a : 1;
  const z0 = num(props.z0) ? props.z0 : num(props.V0) && props.V0 > 0 ? z0Of(props.V0, a) : DEFAULT_Z0;
  return normState({ z0, a, show: isShow(props.show) ? props.show : 'both', highlight: num(props.highlight) ? props.highlight : 0 });
}

function applyStep(prev: State, st: StepState): State {
  const next = { ...prev };
  const V0 = V0Of(prev.z0, prev.a);
  if (num(st.a) && st.a > 0) next.a = st.a;
  if (num(st.z0)) next.z0 = st.z0;
  else if (num(st.V0) && st.V0 > 0) next.z0 = z0Of(st.V0, next.a);
  else if (num(st.a) && st.a > 0) next.z0 = z0Of(V0, next.a);
  if (isShow(st.show)) next.show = st.show;
  if (num(st.highlight)) next.highlight = st.highlight;
  return normState(next);
}

// --------------------------------------------------------------------------------------------- drawing

interface Geo {
  main: Plot;
  inset: Plot;
  narrow: boolean;
}

const INSET_X: [number, number] = [-2.2, 2.2];
const INSET_Y: [number, number] = [-1.16, 0.2];

function geometry(view: View, cv: { xMax: number; yMax: number }): Geo {
  const narrow = view.w < 520;
  let mainBox: Box;
  let insetBox: Box;
  if (!narrow) {
    const l = 46;
    const mainW = Math.round(view.w * 0.6) - l;
    mainBox = { x: l, y: 28, w: mainW, h: view.h - 28 - 36 };
    const ix = l + mainW + 58;
    insetBox = { x: ix, y: 76, w: view.w - ix - 14, h: view.h - 76 - 36 };
  } else {
    const l = 36;
    const mainH = Math.round(view.h * 0.56);
    mainBox = { x: l, y: 40, w: view.w - l - 12, h: mainH - 40 };
    const iy = mainH + 56;
    insetBox = { x: l, y: iy, w: view.w - l - 12, h: view.h - iy - 30 };
  }
  const wide = cv.xMax > 7 || narrow;
  const step = wide ? Math.PI : Math.PI / 2;
  const xticks: number[] = [];
  for (let v = 0; v <= cv.xMax + 1e-9; v += step) xticks.push(v);
  const main = makePlot(
    mainBox,
    { min: 0, max: cv.xMax, ticks: xticks, format: (v) => piLabel(Math.round((2 * v) / Math.PI)) },
    { min: 0, max: cv.yMax, ticks: niceTicks(0, cv.yMax, narrow ? 4 : 6), format: (v) => decimal(v, 1) },
  );
  const inset = makePlot(
    insetBox,
    { min: INSET_X[0], max: INSET_X[1], ticks: [-2, -1, 0, 1, 2], format: (v) => (v === 0 ? '0' : v === 1 ? 'a' : v === -1 ? '−a' : decimal(v, 0) + 'a') },
    { min: INSET_Y[0], max: INSET_Y[1], ticks: [-1, -0.5, 0], format: (v) => decimal(v, 1) },
  );
  return { main, inset, narrow };
}

function lab(
  ctx: CanvasRenderingContext2D,
  c: Palette,
  text: string,
  x: number,
  y: number,
  o: { align?: CanvasTextAlign; color?: string; size?: number; base?: CanvasTextBaseline; weight?: number; rtl?: boolean } = {},
) {
  ctx.save();
  ctx.font = `${o.weight ?? 600} ${o.size ?? 12}px ${c.fontUi}`;
  ctx.direction = o.rtl ? 'rtl' : 'ltr';
  ctx.textAlign = o.align ?? 'left';
  ctx.textBaseline = o.base ?? 'alphabetic';
  ctx.fillStyle = o.color ?? c.ink;
  ctx.fillText(text, x, y);
  ctx.restore();
}

function clipTo(ctx: CanvasRenderingContext2D, box: Box) {
  ctx.beginPath();
  ctx.rect(box.x, box.y - 2, box.w, box.h + 4);
  ctx.clip();
}

/** a polyline through the finite samples; a NaN breaks it, which leaves the gap at a pole */
function brokenLine(ctx: CanvasRenderingContext2D, plot: Plot, xs: ArrayLike<number>, ys: ArrayLike<number>) {
  ctx.beginPath();
  let pen = false;
  for (let k = 0; k < xs.length; k++) {
    const y = ys[k]!;
    if (!Number.isFinite(y)) {
      pen = false;
      continue;
    }
    const X = plot.px(xs[k]!);
    const Y = plot.py(y);
    if (pen) ctx.lineTo(X, Y);
    else ctx.moveTo(X, Y);
    pen = true;
  }
}

function hatchRect(ctx: CanvasRenderingContext2D, x0: number, y0: number, x1: number, y1: number, color: string) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(x0, y0, x1 - x0, y1 - y0);
  ctx.clip();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  const h = y1 - y0;
  for (let k = -h; k < x1 - x0 + h; k += 6) {
    ctx.moveTo(x0 + k, y1);
    ctx.lineTo(x0 + k + h, y0);
  }
  ctx.stroke();
  ctx.restore();
}

function drawMain(ctx: CanvasRenderingContext2D, col: Palette, plot: Plot, cv: Curves, sol: Solution, show: ShowId, hi: number, grid: Palette) {
  const { box, px, py } = plot;
  drawAxes(ctx, plot, grid);
  lab(ctx, col, 'η = κa', box.x, box.y - 8, { color: col.ink2, size: 11 });
  lab(ctx, col, 'ξ = ka', box.x + box.w, box.y + box.h + 30, { align: 'right', color: col.ink2, size: 11 });

  ctx.save();
  clipTo(ctx, box);

  // the thresholds nπ/2: faint ticks on the ξ axis where a state is born
  ctx.strokeStyle = withAlpha(col.ink3, 0.55);
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 4]);
  for (const t of thresholds(cv.xMax)) {
    if (t > sol.z0 + 1e-9) continue;
    ctx.beginPath();
    ctx.moveTo(px(t), box.y + box.h);
    ctx.lineTo(px(t), box.y + box.h - 7);
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // the quarter circle η = √(z₀² − ξ²), from (0, z₀) to (z₀, 0)
  ctx.strokeStyle = col.curve;
  ctx.lineWidth = 3;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(px(0), py(sol.z0));
  for (let k = 0; k < cv.xi.length; k++) {
    if (!Number.isFinite(cv.circle[k]!)) break;
    ctx.lineTo(px(cv.xi[k]!), py(cv.circle[k]!));
  }
  ctx.lineTo(px(sol.z0), py(0));
  ctx.stroke();

  // even: ξ tan ξ, solid; odd: −ξ cot ξ, dashed. NaN at the poles leaves a gap.
  ctx.lineWidth = 2.4;
  if (show !== 'odd') {
    brokenLine(ctx, plot, cv.xi, cv.even);
    ctx.strokeStyle = col.psiRe;
    ctx.stroke();
  }
  if (show !== 'even') {
    brokenLine(ctx, plot, cv.xi, cv.odd);
    ctx.strokeStyle = col.psiIm;
    ctx.setLineDash([7, 5]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // the highlighted root: guide lines to both axes
  const h = sol.roots[hi];
  if (h && (show === 'both' || show === h.parity)) {
    ctx.strokeStyle = col.classical;
    ctx.lineWidth = 1.6;
    ctx.setLineDash([2, 4]);
    ctx.beginPath();
    ctx.moveTo(px(h.xi), py(h.eta));
    ctx.lineTo(px(h.xi), box.y + box.h);
    ctx.moveTo(px(h.xi), py(h.eta));
    ctx.lineTo(box.x, py(h.eta));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // the roots
  for (const r of sol.roots) {
    if (show !== 'both' && show !== r.parity) continue;
    const sel = r === h;
    const X = px(r.xi);
    const Y = py(r.eta);
    ctx.beginPath();
    ctx.arc(X, Y, sel ? 7 : 5, 0, Math.PI * 2);
    ctx.fillStyle = r.parity === 'even' ? col.psiRe : col.psiIm;
    ctx.fill();
    ctx.strokeStyle = sel ? col.ink : col.paper;
    ctx.lineWidth = sel ? 2.4 : 1.6;
    ctx.stroke();
  }
  ctx.restore();

  // numbers beside the markers (outside the clip, so a label near the edge is not cut)
  for (const r of sol.roots) {
    if (show !== 'both' && show !== r.parity) continue;
    const sel = r === h;
    lab(ctx, col, String(r.n), px(r.xi) + 8, py(r.eta) - 8, { size: sel ? 13 : 11, weight: sel ? 800 : 600, color: sel ? col.ink : col.ink2 });
  }
  lab(ctx, col, 'z₀', px(sol.z0) + 6, box.y + box.h - 8, { align: 'left', color: col.ink2, size: 11 });
}

function drawInset(ctx: CanvasRenderingContext2D, col: Palette, plot: Plot, sol: Solution, hi: number, grid: Palette) {
  const { box, px, py } = plot;
  drawAxes(ctx, plot, grid);
  lab(ctx, col, 'הבור ורמותיו: E/V₀', box.x + box.w, box.y - 10, { align: 'right', rtl: true, color: col.ink2, size: 11 });
  lab(ctx, col, 'x', box.x + box.w, box.y + box.h + 30, { align: 'right', color: col.ink2, size: 11 });
  const h = sol.roots[hi];

  ctx.save();
  clipTo(ctx, box);
  // the forbidden region of the highlighted level: |x| > a, between E and V = 0
  if (h) {
    const y0 = py(0);
    const y1 = py(h.EoverV0);
    hatchRect(ctx, px(1), y0, box.x + box.w, y1, col.forbidden);
    hatchRect(ctx, box.x, y0, px(-1), y1, col.forbidden);
  }
  // levels
  sol.roots.forEach((r, i) => {
    const y = py(r.EoverV0);
    ctx.strokeStyle = i === hi ? col.level : withAlpha(col.level, 0.85);
    ctx.lineWidth = i === hi ? 2.6 : 1.5;
    ctx.setLineDash([7, 5]);
    ctx.beginPath();
    ctx.moveTo(box.x, y);
    ctx.lineTo(box.x + box.w, y);
    ctx.stroke();
  });
  ctx.setLineDash([]);
  // the well
  ctx.strokeStyle = col.curve;
  ctx.lineWidth = 2.8;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(px(INSET_X[0]), py(0));
  ctx.lineTo(px(-1), py(0));
  ctx.lineTo(px(-1), py(-1));
  ctx.lineTo(px(1), py(-1));
  ctx.lineTo(px(1), py(0));
  ctx.lineTo(px(INSET_X[1]), py(0));
  ctx.stroke();
  // ψ of the highlighted state on its level
  if (h) {
    const n = 160;
    const amp = 0.17;
    let peak = 0;
    const ys = new Float64Array(n + 1);
    const xs = new Float64Array(n + 1);
    for (let k = 0; k <= n; k++) {
      const xr = INSET_X[0] + ((INSET_X[1] - INSET_X[0]) * k) / n;
      xs[k] = xr;
      ys[k] = finiteWellPsi(h.state, sol.a, xr * sol.a);
      peak = Math.max(peak, Math.abs(ys[k]!));
    }
    ctx.strokeStyle = col.psiRe;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    for (let k = 0; k <= n; k++) {
      const X = px(xs[k]!);
      const Y = py(h.EoverV0 + (amp * ys[k]!) / (peak || 1));
      if (k === 0) ctx.moveTo(X, Y);
      else ctx.lineTo(X, Y);
    }
    ctx.stroke();
  }
  ctx.restore();

  // level numbers at the left edge; a level within a label height of one already labelled goes unlabelled
  const labelled: number[] = [];
  const order = [hi, ...sol.roots.map((_, i) => i).filter((i) => i !== hi)];
  for (const i of order) {
    const r = sol.roots[i];
    if (!r) continue;
    const y = py(r.EoverV0);
    if (labelled.some((v) => Math.abs(v - y) < 13)) continue;
    labelled.push(y);
    lab(ctx, col, String(r.n), box.x + 4, y - 3, { size: i === hi ? 13 : 11, weight: i === hi ? 800 : 600, color: i === hi ? col.ink : col.ink2 });
  }
}

// ------------------------------------------------------------------------------------------- component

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

const listText = (vs: number[], d: number) => vs.map((v) => decimal(v, d)).join(', ');

export default function GraphicalQuantization(props: GraphicalQuantizationProps) {
  const [s, setS] = useState<State>(() => fresh(props));
  const [live, setLive] = useState('');
  const gate = useRef(new Z0Gate()).current;
  const learnerActed = useRef(false);
  const prevState = useRef<State | null>(null);
  const narrow = useNarrow();

  const sol = useMemo(() => solve(s.z0, s.a), [s.z0, s.a]);
  const cv = useMemo(() => curves(s.z0), [s.z0]);
  const hi = Math.min(s.highlight, sol.roots.length - 1);
  const h: Root | undefined = sol.roots[hi];
  const tasks: TaskDef[] = (props.tasks ?? [])
    .filter((id) => (TASKS as readonly string[]).includes(id))
    .map((id) => ({ id, label: <MathText text={TASK_LABEL[id] ?? id} /> }));

  /** the learner's own change: the only path that can tick a task (see the task effect below) */
  const userSet = (next: State) => {
    learnerActed.current = true;
    setS(normState(next));
  };

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        setS((prev) => {
          const next = applyStep(prev, st);
          gate.step(next.z0);
          learnerActed.current = false;
          return next;
        });
      }),
    [props.id],
  );

  // a task ticks only after the learner moved z₀, and only while z₀ differs from the one the last step set
  useEffect(() => {
    const prev = prevState.current;
    prevState.current = s;
    if (!prev || !learnerActed.current) return;
    gate.learner(prev.z0, s.z0);
    for (const id of props.tasks ?? []) if (taskHolds(id, s.z0) && gate.allows(s.z0)) markTask(`${props.id}:${id}`);
  }, [s]);

  useEffect(() => {
    const id = setTimeout(() => {
      const parts = [`z₀ ${decimal(s.z0, 2)}`, `${sol.count} מצבים קשורים`];
      if (h) parts.push(`מצב ${h.n}, ${PARITY_LABEL[h.parity]}, ξ ${decimal(h.xi, 3)}`);
      setLive(parts.join(', ') + '.');
    }, 300);
    return () => clearTimeout(id);
  }, [s.z0, hi]);

  const draw = ({ ctx, view, palette: col }: FrameInfo) => {
    const geo = geometry(view, cv);
    const grid = { ...col, rule: withAlpha(col.ink3, 0.18) };
    drawMain(ctx, col, geo.main, cv, sol, s.show, hi, grid);
    drawInset(ctx, col, geo.inset, sol, hi, grid);
  };
  const { canvasRef, invalidate, viewRef } = useFigureCanvas(draw, { worldWidth: 1.9, worldHeight: 1, animate: false });
  useEffect(invalidate, [s, narrow]);

  /** a click near a marker highlights that root */
  const onPointerDown = (e: PointerEvent) => {
    const view = viewRef.current;
    if (!view) return;
    const rect = (e.currentTarget as HTMLCanvasElement).getBoundingClientRect();
    const X = e.clientX - rect.left;
    const Y = e.clientY - rect.top;
    const geo = geometry(view, cv);
    let best = -1;
    let bd = 36;
    sol.roots.forEach((r, i) => {
      if (s.show !== 'both' && s.show !== r.parity) return;
      const d = Math.hypot(geo.main.px(r.xi) - X, geo.main.py(r.eta) - Y);
      if (d < bd) {
        bd = d;
        best = i;
      }
    });
    sol.roots.forEach((r, i) => {
      const d = Math.abs(geo.inset.py(r.EoverV0) - Y);
      const inside = X >= geo.inset.box.x && X <= geo.inset.box.x + geo.inset.box.w;
      if (inside && d < Math.min(bd, 14)) {
        bd = d;
        best = i;
      }
    });
    if (best >= 0 && best !== hi) userSet({ ...s, highlight: best });
  };
  const onKeyDown = (e: KeyboardEvent) => {
    const k = e.shiftKey ? 10 : 1;
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      userSet({ ...s, z0: clampZ0(s.z0 + (e.key === 'ArrowRight' ? 1 : -1) * k * 0.05) });
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      userSet({ ...s, highlight: hi + 1 });
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      userSet({ ...s, highlight: hi - 1 });
    }
  };

  // ----- read-outs
  const ro = (name: string, lead: string, text: string, value: number, extra: Record<string, string> = {}, tail?: ComponentChildren) => (
    <span data-readout={name} {...extra}>
      {lead}{' '}
      <b class="q">
        <span data-value data-num={String(value)}>
          <M>{text}</M>
        </span>
      </b>
      {tail}
    </span>
  );

  const V0 = V0Of(s.z0, s.a);
  const readout = (
    <>
      {ro('z0', 'z₀ =', decimal(s.z0, 2), s.z0, {}, <> (a = {decimal(s.a, 2)}, V₀ = {decimal(V0, 2)})</>)}
      {ro('count', 'מצבים קשורים:', String(sol.count), sol.count)}
      {ro('roots', 'ξ של השורשים:', listText(sol.roots.map((r) => r.xi), 3), h?.xi ?? 0, { 'data-values': sol.roots.map((r) => r.xi.toFixed(6)).join(',') })}
      {ro('energies', 'E/V₀:', listText(sol.roots.map((r) => r.EoverV0), 3), h?.EoverV0 ?? 0, { 'data-values': sol.roots.map((r) => r.EoverV0.toFixed(6)).join(',') })}
      {ro('next', 'המצב הבא מופיע ב-z₀ =', `${sol.count}π/2 = ${decimal(sol.next, 3)}`, sol.next)}
      {h &&
        ro('root', 'המצב המסומן:', `n = ${h.n}, ξ = ${decimal(h.xi, 3)}, η = ${decimal(h.eta, 3)}`, h.n, { 'data-parity': h.parity }, <> ({PARITY_LABEL[h.parity]})</>)}
    </>
  );

  // ----- controls
  const swatch = (children: ComponentChildren) => (
    <svg width="28" height="12" viewBox="0 0 28 12" aria-hidden="true" style={{ flex: 'none' }}>
      {children}
    </svg>
  );
  const legendItem = (key: string, sw: ComponentChildren, text: ComponentChildren) => (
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
      {legendItem('c', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--curve)', strokeWidth: 3 }} />, <bdi dir="ltr">η = √(z₀² − ξ²)</bdi>)}
      {s.show !== 'odd' &&
        legendItem('e', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--psi-re)', strokeWidth: 2.5 }} />, <>מצבים זוגיים: <bdi dir="ltr">ξ tan ξ</bdi></>)}
      {s.show !== 'even' &&
        legendItem('o', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--psi-im)', strokeWidth: 2.5, strokeDasharray: '6 4' }} />, <>מצבים אי-זוגיים: <bdi dir="ltr">−ξ cot ξ</bdi></>)}
      {legendItem('l', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--level)', strokeWidth: 2, strokeDasharray: '6 4' }} />, 'רמת אנרגיה (בבור)')}
      {legendItem(
        'f',
        <>
          <rect x="1" y="1" width="26" height="10" style={{ fill: 'var(--forbidden)' }} />
          {[4, 10, 16, 22].map((x) => (
            <line key={x} x1={x} y1="11" x2={x + 8} y2="1" style={{ stroke: 'var(--forbidden)', strokeWidth: 1.6 }} />
          ))}
        </>,
        'אזור אסור קלאסית של המצב המסומן',
      )}
    </ul>
  );

  const controls = (
    <>
      {legend}
      <WideSlider
        label="z₀ = a√(2mV₀)/ħ: עוצמת הבור (חסר ממדים)"
        value={s.z0}
        min={Z0_MIN}
        max={Z0_MAX}
        step={Z0_STEP}
        format={(v) => decimal(v, 2)}
        onChange={(v) => userSet({ ...s, z0: clampZ0(v) })}
      />
      <div class="group" role="group" aria-label="אילו עקומות מציירים">
        <Toggle label="זוגיים" on={s.show === 'even'} onChange={() => userSet({ ...s, show: 'even' })} />
        <Toggle label="אי-זוגיים" on={s.show === 'odd'} onChange={() => userSet({ ...s, show: 'odd' })} />
        <Toggle label="שניהם" on={s.show === 'both'} onChange={() => userSet({ ...s, show: 'both' })} />
      </div>
      {sol.roots.length > 1 && (
        <div class="group" role="group" aria-label="המצב המסומן">
          {sol.roots.map((r, i) => (
            <Toggle key={r.n} label={<bdi dir="ltr">n = {r.n}</bdi>} on={i === hi} onChange={() => userSet({ ...s, highlight: i })} />
          ))}
        </div>
      )}
    </>
  );

  return (
    <SimShell
      fig={props.id}
      label={`איור חי: הפתרון הגרפי של הבור הסופי. z₀ = ${decimal(s.z0, 2)}, ${sol.count} מצבים קשורים. משמאל המישור ξ, η עם רבע המעגל ועם העקומות ξ tan ξ ו-מינוס ξ cot ξ, ובצד הבור והרמות. במקלדת: חצים ימינה ושמאלה משנים את z₀, חצים למעלה ולמטה בוחרים מצב.`}
      canvasRef={canvasRef}
      aspect={narrow ? 0.92 : 1.9}
      live={live}
      tasks={tasks}
      cursor="pointer"
      onKeyDown={onKeyDown}
      onPointerDown={onPointerDown}
      onReset={() => {
        gate.reset();
        learnerActed.current = false;
        setS(fresh(props));
        setLive('האיור אופס.');
      }}
      readout={readout}
      controls={controls}
    />
  );
}

const TASK_LABEL: Record<string, string> = {
  'one-state': `הזיזו את ${ltr('z₀')} עד שהוא קטן מ-${ltr('π/2')}, וספרו את נקודות החיתוך.`,
  'three-states': `הזיזו את ${ltr('z₀')} עד שיש בדיוק שלוש נקודות חיתוך.`,
  threshold: `עצרו את ${ltr('z₀')} מעט מעל ${ltr('n·π/2')} (במרחק של עד אחוז אחד ממנו), ובדקו איפה נמצאת הנקודה החדשה.`,
};
