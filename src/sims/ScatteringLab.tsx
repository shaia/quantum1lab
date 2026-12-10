/**
 * ScatteringLab: 1D scattering and tunnelling (lessons 6.2-6.4, reused in 9.3). Two stacked panels.
 * Top: V(x) (ink, thick), the energy E (dashed `level` line), the scattering state of a wave of amplitude 1 incident from
 * the left (src/physics/scatter.ts, exact): Re ψ (solid) and/or |ψ|² (line over a fill), both drawn on the E line as
 * baseline, and the classically forbidden region V > E hatched. A δ is a vertical arrow. Bottom: T(E) (solid) and R(E)
 * (dash-dot) over the preset's energy range with a marker at the current E; the toggle "סולם לוגריתמי" puts T and R on a
 * logarithmic axis from 10⁻¹² to 1; on a barrier the dotted `classical` curve is T_WKB = e^(−2∫κdx) (src/physics/wkb.ts).
 * The figure shows exact transfer-matrix results (a closed form, not a numerical proof); T_WKB is an approximation and
 * is labelled "WKB".
 *
 * UNITS  ħ = m = 1: lengths x, a, d in L₀, V₀ and α (the strength of V = α δ(x), a barrier) in the engine's units
 *   (energy ħ²/mL₀², wavenumber 1/L₀). The energy E, the read-out `E` and the energy axis are in units of V₀ for step,
 *   barrier, well (V₀ = depth) and double-barrier, and in units of α²/2 (the magnitude of the energy of the bound state
 *   of the attractive −αδ) for delta and double-delta. The attractive δ has the same T(E).
 * PRESETS  step (V = 0, then V₀), barrier (V₀ on [0, a]), well (−V₀ on [0, a]), delta (αδ(x)), double-delta
 *   (αδ(x ± d/2)), double-barrier (V₀ on [0, a] and on [a + d, 2a + d]).
 *
 * Use:   <Spread figure={ScatteringLab} figureProps={{ preset: 'barrier', V0: 2, a: 1, E: 0.5, tasks: ['tunnel-small'] }}>
 *        <Step fig="fig-6-3" set={{ a: 3, wkb: true, logT: true }}>
 *
 * PROPS (all optional except `preset`; `id` is added by the Spread)
 *   preset   'step' | 'barrier' | 'well' | 'delta' | 'double-delta' | 'double-barrier'   (step)
 *   presets  the presets offered as chips (default: none offered, one or none: no chips)
 *   V0       0.5 … 8, default 2       a  0.1 … 4, default per preset (barrier 1, well 1.2, double-barrier 0.4)
 *   alpha    0.5 … 6, default 1.5 (delta) or 3 (double-delta)       d  0.5 … 6, default 2
 *   E        in units of the preset's scale, 0.01 … 3 (delta, double-delta: 0.01 … 6), default per preset   (step)
 *   show     're' | 'density' | 'both', default 'both'   (step)      logT  boolean   (step)
 *   wkb      boolean, barrier and double-barrier only   (step)
 *   tasks    task ids below
 * STEP KEYS  preset, V0, a, alpha, d, E, show, logT, wkb. A step that changes the preset first takes that preset's
 *   defaults, then applies its own keys. A step never ticks a task; neither does the exact state the last step produced.
 *   (`playing` is accepted and ignored: the stationary state does not move.)
 * CONTROLS  sliders (dir="ltr"; the first is E), preset chips, a chip for show (Re ψ, |ψ|², both), "סולם לוגריתמי", "WKB",
 *   dragging on the bottom panel and ← → (Shift: ×10) move E, reset ↺ "איפוס". Nothing moves by itself.
 * READ-OUTS  data-readout = key, the number in [data-value] (text) and [data-num] (raw):
 *   E      the energy in the stated unit.            R, T   reflection and transmission (current ratios).
 *   RT     R + T, shown with 3 decimals (1.000).     k      the incident wavenumber √(2E) in 1/L₀ (ħ = m = 1).
 *   q      (E above the top, or the well) the wavenumber in the region the wave enters, 1/L₀.
 *   kappa  (E below V₀: step, barrier, double-barrier) the decay constant κ = √(2(V₀ − E)), 1/L₀.
 *   Twkb   (wkb on, barrier and double-barrier) e^(−2∫κdx); "—" when E ≥ V₀.
 * TASKS (ticked only by the learner's own action)
 *   above-reflect  step with E > V₀ and R > 0.1 (E between V₀ and 1.37 V₀).
 *   tunnel-small   barrier with E < V₀ and T < 10⁻³, reached by changing a or V₀.
 *   resonance      well or double-barrier at a peak of T(E) with T > 0.999 whose neighbouring minima are below 0.9.
 *   delta-half     delta (barrier) with T = 0.5 ± 0.01.
 */

import { useEffect, useRef, useState } from 'preact/hooks';
import type { ComponentChildren } from 'preact';
import { markTask } from '~/progress/store';
import { subscribeSteps } from '~/ui/steps';
import { iso } from './core/iso';
import { useFigureCanvas, type FrameInfo, type Palette, type View } from './core/canvas';
import { withAlpha } from './core/ink';
import { drawAxes, insetBox, makePlot, niceTicks, type Plot } from './core/plot';
import { M, MathText } from './core/MathText';
import SimShell, { Toggle, WideSlider, type TaskDef } from './core/SimShell';
import {
  E_MIN,
  E_STEP,
  LOG_T_MIN,
  PRESETS,
  PRESET_IDS,
  RANGES,
  applyStep,
  curves,
  deltaPositions,
  fixed,
  forbidden,
  hasWkb,
  inside,
  isPreset,
  keyOf,
  measure,
  normState,
  prob,
  regions,
  stateFromProps,
  sup,
  taskAboveReflect,
  taskDeltaHalf,
  taskResonance,
  taskTunnelSmall,
  unitText,
  wave,
  wkbT,
  xWindow,
  yRange,
  type LabState,
  type Show,
} from './scatteringlab-model';

export interface ScatteringLabProps {
  id: string;
  preset: string;
  presets?: string[];
  V0?: number;
  a?: number;
  alpha?: number;
  d?: number;
  E?: number;
  show?: string;
  logT?: boolean;
  wkb?: boolean;
  tasks?: string[];
}

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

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

// ----- geometry

interface Geo {
  top: Plot;
  bot: Plot;
  narrow: boolean;
}

const LOG_TICKS = [1, 1e-3, 1e-6, 1e-9, 1e-12];

function geometry(view: View, s: LabState): Geo {
  const narrow = view.w < 420;
  const l = narrow ? 40 : 48;
  const legendH = narrow ? 40 : 24;
  const gap = 46;
  const bottomPad = 24;
  const avail = view.h - legendH - gap - bottomPad * 2;
  const hTop = avail * 0.58;
  const hBot = avail - hTop;
  const [w0, w1] = xWindow(s);
  const [y0, y1] = yRange(s);
  const topBox = insetBox({ x: 0, y: legendH, w: view.w, h: hTop }, { l, r: 12, t: 0, b: 0 });
  const top = makePlot(
    topBox,
    { min: w0, max: w1, ticks: niceTicks(w0, w1, narrow ? 4 : 7), format: (v) => fixed(v, 0) },
    { min: y0, max: y1, ticks: niceTicks(Math.max(y0, -1), PRESETS[s.preset].eMax, 4), format: (v) => fixed(v, 1).replace(/\.0$/, '') },
  );
  const eMax = PRESETS[s.preset].eMax;
  const botBox = insetBox({ x: 0, y: legendH + hTop + gap, w: view.w, h: hBot }, { l, r: 12, t: 0, b: 0 });
  const bot = makePlot(
    botBox,
    { min: 0, max: eMax, ticks: niceTicks(0, eMax, narrow ? 3 : 6), format: (v) => fixed(v, 1).replace(/\.0$/, '') },
    s.logT
      ? { min: LOG_T_MIN, max: 1, scale: 'log', ticks: LOG_TICKS, format: (v) => (v === 1 ? '1' : `10${sup(Math.round(Math.log10(v)))}`) }
      : { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], format: (v) => fixed(v, 2).replace(/0$/, '').replace(/\.0$/, '') },
  );
  return { top, bot, narrow };
}

// ----- drawing helpers

function dot(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, color: string, paper: string, filled: boolean) {
  ctx.save();
  ctx.lineWidth = 2;
  ctx.strokeStyle = color;
  ctx.fillStyle = filled ? color : paper;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

/** diagonal hatching inside the rectangle (the classically forbidden region) */
function hatchRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, color: string, spacing = 6) {
  if (w <= 0 || h <= 0) return;
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.clip();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  for (let k = -h; k < w + h; k += spacing) {
    ctx.moveTo(x + k, y + h);
    ctx.lineTo(x + k + h, y);
  }
  ctx.stroke();
  ctx.restore();
}

/** a Hebrew label drawn right-to-left, anchored by its right edge */
function hlabel(ctx: CanvasRenderingContext2D, c: Palette, text: string, x: number, y: number, color?: string, plate = false) {
  ctx.save();
  ctx.font = `600 11px ${c.fontUi}`;
  ctx.direction = 'rtl';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'bottom';
  if (plate) {
    const w = ctx.measureText(text).width;
    ctx.fillStyle = withAlpha(c.paper, 0.85);
    ctx.fillRect(x - w - 3, y - 14, w + 6, 16);
  }
  ctx.fillStyle = color ?? c.ink;
  ctx.fillText(text, x, y);
  ctx.restore();
}

/** a Latin / math label, left-to-right */
function tlabel(ctx: CanvasRenderingContext2D, c: Palette, text: string, x: number, y: number, o: { align?: CanvasTextAlign; color?: string; base?: CanvasTextBaseline; size?: number } = {}) {
  ctx.save();
  ctx.font = `600 ${o.size ?? 12}px ${c.fontUi}`;
  ctx.direction = 'ltr';
  ctx.textAlign = o.align ?? 'left';
  ctx.textBaseline = o.base ?? 'alphabetic';
  ctx.fillStyle = o.color ?? c.ink;
  ctx.fillText(text, x, y);
  ctx.restore();
}

interface LegendItem {
  swatch: (x: number, y: number) => void;
  /** a symbol drawn left-to-right after the swatch */
  sym?: string;
  /** a Hebrew word after the symbol */
  word?: string;
}

/** a row of legend entries starting at x (left), vertical centre y; returns nothing, wraps never (the caller fits it) */
function legendRow(ctx: CanvasRenderingContext2D, c: Palette, items: LegendItem[], x: number, y: number, maxX = Infinity) {
  let cx = x;
  let cy = y;
  for (const it of items) {
    ctx.save();
    ctx.font = `600 11px ${c.fontUi}`;
    const need = 22 + (it.sym ? ctx.measureText(it.sym).width + 4 : 0) + (it.word ? ctx.measureText(it.word).width + 4 : 0);
    ctx.restore();
    if (cx + need > maxX && cx > x) {
      cx = x;
      cy += 15;
    }
    const y = cy;
    it.swatch(cx, y);
    cx += 22;
    ctx.save();
    ctx.font = `600 11px ${c.fontUi}`;
    ctx.fillStyle = c.ink2;
    ctx.textBaseline = 'middle';
    if (it.sym) {
      ctx.direction = 'ltr';
      ctx.textAlign = 'left';
      ctx.fillText(it.sym, cx, y);
      cx += ctx.measureText(it.sym).width + 4;
    }
    if (it.word) {
      ctx.direction = 'rtl';
      ctx.textAlign = 'left';
      ctx.fillText(it.word, cx, y);
      cx += ctx.measureText(it.word).width + 4;
    }
    ctx.restore();
    cx += 8;
  }
}

const lineSwatch = (ctx: CanvasRenderingContext2D, color: string, width: number, dash: number[]) => (x: number, y: number) => {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x + 18, y);
  ctx.stroke();
  ctx.restore();
};

const clipTo = (ctx: CanvasRenderingContext2D, box: { x: number; y: number; w: number; h: number }) => {
  ctx.beginPath();
  ctx.rect(box.x, box.y - 2, box.w, box.h + 4);
  ctx.clip();
};

/** a polyline through (xs[i], ys[i]) of a data curve, skipping NaN, ≤ 0 on a log axis */
function polyline(ctx: CanvasRenderingContext2D, plot: Plot, xs: ArrayLike<number>, ys: ArrayLike<number>) {
  const log = plot.y.scale === 'log';
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < xs.length; i++) {
    const y = ys[i]!;
    if (!Number.isFinite(y) || (log && y <= 0)) {
      started = false;
      continue;
    }
    const sx = plot.px(xs[i]!);
    const sy = plot.py(log ? Math.max(y, LOG_T_MIN * 1e-3) : y);
    if (started) ctx.lineTo(sx, sy);
    else ctx.moveTo(sx, sy);
    started = true;
  }
  ctx.stroke();
}

// ----- texts

const TASK_LABEL: Record<string, string> = {
  'above-reflect': `במדרגה, העלו את ${iso('E')} מעל ${iso('V₀')} ומצאו אנרגיה שבה המדרגה עדיין מחזירה יותר מ-${iso('10%')} (${iso('R > 0.1')}).`,
  'tunnel-small': `במחסום עם ${iso('E < V₀')}: שנו את ${iso('a')} או את ${iso('V₀')} עד ש-${iso('T < 10⁻³')}.`,
  resonance: `בבור או בשני מחסומים: כוונו את ${iso('E')} לתהודה, פסגה של ${iso('T(E)')} שבה ${iso('T > 0.999')}.`,
  'delta-half': `במחסום δ: כוונו את ${iso('E')} כך ש-${iso('T = 0.5')} (עד ${iso('±0.01')}).`,
};

const SHOW_LABEL: Record<Show, string> = { re: 'Re ψ', density: '|ψ|²', both: 'שניהם' };

const LABELS: Record<string, string> = {
  E: 'E: האנרגיה',
  V0: 'V₀: גובה (עומק) הפוטנציאל',
  a: 'a: הרוחב',
  alpha: 'α: עוצמת ה-δ',
  d: 'd: המרחק',
};

export default function ScatteringLab(props: ScatteringLabProps) {
  const [s, setS] = useState<LabState>(() => stateFromProps(props));
  const [live, setLive] = useState('');
  const stepKey = useRef<string | null>(null);
  const dragging = useRef(false);
  const narrow = useNarrow();
  const has = (t: string) => props.tasks?.includes(t) ?? false;

  const info = PRESETS[s.preset];
  const m = measure(s);
  const inn = inside(s);
  const showWkb = s.wkb && hasWkb(s.preset);
  const tw = showWkb ? wkbT(s) : NaN;
  const tasks: TaskDef[] = (props.tasks ?? []).map((id) => ({ id, label: <MathText text={TASK_LABEL[id] ?? id} /> }));

  /** The learner's own change: the only path that can tick a task (see the header). */
  const userSet = (next: LabState) => {
    const norm = normState(next);
    const changed = keyOf(norm) !== keyOf(s);
    setS(norm);
    if (!changed || keyOf(norm) === stepKey.current) return;
    const q = measure(norm);
    if (has('above-reflect') && taskAboveReflect(norm, q)) markTask(`${props.id}:above-reflect`);
    if (has('tunnel-small') && (norm.a !== s.a || norm.V0 !== s.V0) && taskTunnelSmall(norm, q)) markTask(`${props.id}:tunnel-small`);
    if (has('delta-half') && taskDeltaHalf(norm, q)) markTask(`${props.id}:delta-half`);
    if (has('resonance') && taskResonance(norm, q)) markTask(`${props.id}:resonance`);
  };

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        setS((prev) => {
          const next = applyStep(prev, st);
          stepKey.current = keyOf(next);
          return next;
        });
      }),
    [props.id],
  );

  useEffect(() => {
    const id = setTimeout(() => {
      const parts = [`${info.label}.`, iso(`E = ${fixed(s.E, 3)} ${unitText(s)}`), iso(`R = ${prob(m.R)}`), iso(`T = ${prob(m.T)}`), iso(`R + T = ${m.RT.toFixed(3)}`)];
      if (inn) parts.push(iso(`${inn.kind === 'kappa' ? 'κ' : 'q'} = ${fixed(inn.value, 3)}`));
      if (Number.isFinite(tw)) parts.push(iso(`T_WKB = ${prob(tw)}`));
      setLive(parts.join(' '));
    }, 300);
    return () => clearTimeout(id);
  }, [s]);

  // ----- drawing
  const draw = ({ ctx, view, palette: col }: FrameInfo) => {
    const g = geometry(view, s);
    const { top, bot } = g;
    const grid = { ...col, rule: withAlpha(col.ink3, 0.18) };
    const e = s.E;
    const [w0, w1] = xWindow(s);

    // ================= legends
    {
      const y = 12;
      const pal = col;
      const items: LegendItem[] = [
        { swatch: lineSwatch(ctx, pal.curve, 2.6, []), sym: 'V(x)' },
        { swatch: lineSwatch(ctx, pal.level, 1.8, [5, 3]), sym: 'E' },
      ];
      if (s.show !== 'density') items.push({ swatch: lineSwatch(ctx, pal.psiRe, 2, []), sym: 'Re ψ' });
      if (s.show !== 're')
        items.push({
          swatch: (x, yy) => {
            ctx.save();
            ctx.fillStyle = pal.densityFill;
            ctx.fillRect(x, yy - 5, 18, 8);
            ctx.strokeStyle = pal.density;
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.moveTo(x, yy - 5);
            ctx.lineTo(x + 18, yy - 5);
            ctx.stroke();
            ctx.restore();
          },
          sym: '|ψ|²',
        });
      if (forbidden(s).length > 0)
        items.push({
          swatch: (x, yy) => {
            hatchRect(ctx, x, yy - 5, 18, 10, pal.forbidden, 4);
            ctx.save();
            ctx.strokeStyle = pal.forbidden;
            ctx.lineWidth = 1;
            ctx.strokeRect(x, yy - 5, 18, 10);
            ctx.restore();
          },
          word: 'אסור',
        });
      legendRow(ctx, pal, items, top.box.x + (g.narrow ? 0 : 56), y, g.narrow ? view.w - 84 : view.w);
    }

    // ================= top panel
    {
      const { box, px, py } = top;
      drawAxes(ctx, top, grid);
      tlabel(ctx, col, 'x/L₀', box.x + box.w, box.y + box.h + 24, { align: 'right', color: col.ink2, size: 11 });
      tlabel(ctx, col, `E/${unitText(s)}`, box.x + 6, box.y + 13, { align: 'left', color: col.ink2, size: 11 });

      ctx.save();
      clipTo(ctx, box);

      // ----- the classically forbidden regions
      for (const f of forbidden(s)) {
        const x0 = px(Math.max(f.x0, w0));
        const x1 = px(Math.min(f.x1, w1));
        const yTop = py(f.y1);
        const yBot = py(f.y0);
        hatchRect(ctx, x0, yTop, x1 - x0, yBot - yTop, col.forbidden);
      }

      // ----- the wave, on the E line
      const base = py(e);
      const w = wave(s);
      const uRe = box.h * 0.075;
      const uDen = box.h * 0.04;
      if (s.show !== 're') {
        ctx.beginPath();
        ctx.moveTo(px(w.x[0]!), base);
        for (let i = 0; i < w.x.length; i++) ctx.lineTo(px(w.x[i]!), base - w.dens[i]! * uDen);
        ctx.lineTo(px(w.x[w.x.length - 1]!), base);
        ctx.closePath();
        ctx.fillStyle = col.densityFill;
        ctx.fill();
        ctx.strokeStyle = col.density;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (let i = 0; i < w.x.length; i++) {
          const X = px(w.x[i]!);
          const Y = base - w.dens[i]! * uDen;
          if (i === 0) ctx.moveTo(X, Y);
          else ctx.lineTo(X, Y);
        }
        ctx.stroke();
      }
      if (s.show !== 'density') {
        ctx.strokeStyle = col.psiRe;
        ctx.lineWidth = 1.9;
        ctx.lineJoin = 'round';
        ctx.beginPath();
        for (let i = 0; i < w.x.length; i++) {
          const X = px(w.x[i]!);
          const Y = base - w.re[i]! * uRe;
          if (i === 0) ctx.moveTo(X, Y);
          else ctx.lineTo(X, Y);
        }
        ctx.stroke();
      }

      // ----- the energy
      ctx.strokeStyle = col.level;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([7, 4]);
      ctx.beginPath();
      ctx.moveTo(box.x, base);
      ctx.lineTo(box.x + box.w, base);
      ctx.stroke();
      ctx.setLineDash([]);

      // ----- the potential V(x)
      ctx.strokeStyle = col.curve;
      ctx.lineWidth = 2.8;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      const regs = regions(s);
      regs.forEach((r, i) => {
        const X0 = px(Math.max(r.x0, w0));
        const X1 = px(Math.min(r.x1, w1));
        if (i === 0) ctx.moveTo(X0, py(r.v));
        else ctx.lineTo(X0, py(r.v));
        ctx.lineTo(X1, py(r.v));
      });
      ctx.stroke();

      // ----- the δ functions: a vertical arrow
      for (const x of deltaPositions(s)) {
        const X = px(x);
        const yTip = box.y + 6;
        ctx.strokeStyle = col.curve;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(X, py(0));
        ctx.lineTo(X, yTip + 7);
        ctx.stroke();
        ctx.fillStyle = col.curve;
        ctx.beginPath();
        ctx.moveTo(X, yTip);
        ctx.lineTo(X - 5, yTip + 10);
        ctx.lineTo(X + 5, yTip + 10);
        ctx.closePath();
        ctx.fill();
      }
      ctx.restore();

      // ----- the incident direction
      {
        const y = box.y + box.h - 8;
        ctx.save();
        ctx.strokeStyle = col.ink2;
        ctx.fillStyle = col.ink2;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(box.x + 8, y);
        ctx.lineTo(box.x + 34, y);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(box.x + 40, y);
        ctx.lineTo(box.x + 32, y - 4);
        ctx.lineTo(box.x + 32, y + 4);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
        hlabel(ctx, col, 'גל נכנס', box.x + 90, y + 4, col.ink2);
      }
    }

    // ================= bottom panel
    {
      const { box, px, py } = bot;
      drawAxes(ctx, bot, grid);
      const c = curves(s);
      tlabel(ctx, col, `E/${unitText(s)}`, box.x + box.w, box.y + box.h + 24, { align: 'right', color: col.ink2, size: 11 });
      tlabel(ctx, col, s.logT ? 'T, R (log)' : 'T, R', box.x - 6, box.y - 6, { align: 'left', color: col.ink2, size: 11 });

      // the legend of the bottom panel, above it
      {
        const items: LegendItem[] = [
          { swatch: lineSwatch(ctx, col.density, 3, []), sym: 'T', word: 'מעבר' },
          { swatch: lineSwatch(ctx, col.ink2, 2, [8, 3, 2, 3]), sym: 'R', word: 'החזרה' },
        ];
        if (showWkb) items.push({ swatch: lineSwatch(ctx, col.classical, 2.4, [1.5, 3.5]), sym: 'WKB' });
        legendRow(ctx, col, items, box.x + 56, box.y - 16, view.w);
      }

      ctx.save();
      clipTo(ctx, box);
      // the threshold E = V₀
      if (info.unit === 'V0') {
        ctx.strokeStyle = withAlpha(col.ink3, 0.6);
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        ctx.moveTo(px(1), box.y);
        ctx.lineTo(px(1), box.y + box.h);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.lineJoin = 'round';
      ctx.strokeStyle = col.ink2;
      ctx.lineWidth = 2;
      ctx.setLineDash([8, 3, 2, 3]);
      polyline(ctx, bot, c.e, c.R);
      if (showWkb) {
        ctx.strokeStyle = col.classical;
        ctx.lineWidth = 2.4;
        ctx.lineCap = 'round';
        ctx.setLineDash([0.1, 5]);
        polyline(ctx, bot, c.e, c.wkb);
        ctx.lineCap = 'butt';
      }
      ctx.setLineDash([]);
      ctx.strokeStyle = col.density;
      ctx.lineWidth = 3;
      polyline(ctx, bot, c.e, c.T);
      ctx.restore();

      // ----- the marker at the current E
      {
        const X = px(e);
        ctx.save();
        ctx.strokeStyle = col.level;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(X, box.y);
        ctx.lineTo(X, box.y + box.h);
        ctx.stroke();
        ctx.restore();
        const below = s.logT && m.T < LOG_T_MIN;
        const yT = s.logT ? bot.py(Math.max(m.T, LOG_T_MIN)) : bot.py(m.T);
        dot(ctx, X, py(Math.max(m.R, s.logT ? LOG_T_MIN : 0)), 4.2, col.ink2, col.paper, false);
        dot(ctx, X, yT, 5.6, col.density, col.paper, !below);
        if (below) hlabel(ctx, col, `T < 10⁻¹²`, box.x + box.w - 4, box.y + box.h - 6, col.ink, true);
      }
    }
  };

  const { canvasRef, invalidate, viewRef } = useFigureCanvas(draw, { worldWidth: 1.1, worldHeight: 1, animate: false });
  useEffect(invalidate, [s]);

  /** dragging in the bottom panel sets E to the pointer's x */
  const eFromPointer = (e: PointerEvent): number | null => {
    const view = viewRef.current;
    if (!view) return null;
    const canvas = e.currentTarget as HTMLCanvasElement;
    const { bot } = geometry(view, s);
    const t = clamp((e.clientX - canvas.getBoundingClientRect().left - bot.box.x) / bot.box.w, 0, 1);
    return t * info.eMax;
  };
  const inBottom = (e: PointerEvent) => {
    const view = viewRef.current;
    if (!view) return false;
    const canvas = e.currentTarget as HTMLCanvasElement;
    const { bot } = geometry(view, s);
    return e.clientY - canvas.getBoundingClientRect().top > bot.box.y - 24;
  };
  const moveTo = (e: PointerEvent) => {
    const v = eFromPointer(e);
    if (v !== null) userSet({ ...s, E: v });
  };
  const onPointerDown = (e: PointerEvent) => {
    if (!inBottom(e)) return;
    dragging.current = true;
    (e.currentTarget as HTMLCanvasElement).setPointerCapture?.(e.pointerId);
    moveTo(e);
  };
  const onPointerMove = (e: PointerEvent) => {
    if (dragging.current) moveTo(e);
  };
  const onPointerUp = () => {
    dragging.current = false;
  };
  const onKeyDown = (e: KeyboardEvent) => {
    const step = E_STEP * (e.shiftKey ? 10 : 1);
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
      e.preventDefault();
      userSet({ ...s, E: s.E + step });
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
      e.preventDefault();
      userSet({ ...s, E: s.E - step });
    }
  };

  // ----- read-outs
  const ro = (name: string, lead: string, text: string, value: number | null, tail?: ComponentChildren, extra: Record<string, string> = {}) => (
    <span data-readout={name} {...extra}>
      {lead}{' '}
      <b class="q">
        <span data-value data-num={value === null || !Number.isFinite(value) ? undefined : String(value)}>
          <M>{text}</M>
        </span>
      </b>
      {tail}
    </span>
  );
  const perL = (
    <>
      {' '}
      (<M>1/L₀</M>)
    </>
  );

  const readout = (
    <>
      {ro('E', `E/${unitText(s)} =`, fixed(s.E, 3), s.E)}
      {ro('R', 'R =', prob(m.R), m.R)}
      {ro('T', 'T =', prob(m.T), m.T)}
      {ro('RT', 'R + T =', m.RT.toFixed(3), m.RT)}
      {ro('k', 'k =', fixed(m.k, 3), m.k, perL)}
      {inn && ro(inn.kind, inn.kind === 'kappa' ? 'κ =' : 'q =', fixed(inn.value, 3), inn.value, perL)}
      {showWkb && ro('Twkb', 'T_WKB =', Number.isFinite(tw) ? prob(tw) : '—', Number.isFinite(tw) ? tw : null)}
    </>
  );

  const offered = (props.presets ?? []).filter(isPreset);
  const set = (over: Partial<LabState>) => userSet({ ...s, ...over });
  const slider = (key: 'V0' | 'a' | 'alpha' | 'd') => (
    <WideSlider
      key={key}
      label={LABELS[key]!}
      value={s[key]}
      min={RANGES[key][0]}
      max={RANGES[key][1]}
      step={RANGES[key][2]}
      format={(v) => fixed(v, 2)}
      onChange={(v) => set({ [key]: v } as Partial<LabState>)}
    />
  );

  return (
    <SimShell
      fig={props.id}
      label={`איור חי: פיזור חד-ממדי, ${info.label}. למעלה הפוטנציאל, האנרגיה והגל הנכנס משמאל, למטה המעבר T והחזרה R כפונקציה של האנרגיה. ${iso(`E = ${fixed(s.E, 3)} ${unitText(s)}`)}, ${iso(`R = ${prob(m.R)}`)}, ${iso(`T = ${prob(m.T)}`)}. במקלדת: חצים מזיזים את E.`}
      canvasRef={canvasRef}
      aspect={narrow ? 0.78 : 1.02}
      live={live}
      tasks={tasks}
      cursor="default"
      onKeyDown={onKeyDown}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onReset={() => {
        setS(stateFromProps(props));
        setLive('האיור אופס.');
      }}
      readout={readout}
      controls={
        <>
          {offered.length > 1 && (
            <div class="group" role="group" aria-label="המצב">
              {PRESET_IDS.filter((id) => offered.includes(id)).map((id) => {
                const on = s.preset === id;
                return <Toggle key={id} label={PRESETS[id].label} on={on} onChange={() => !on && userSet(applyStep(s, { preset: id }))} />;
              })}
            </div>
          )}
          <div class="group" role="group" aria-label="מה לצייר">
            {(['re', 'density', 'both'] as Show[]).map((v) => (
              <Toggle key={v} label={<bdi dir="ltr">{SHOW_LABEL[v]}</bdi>} on={s.show === v} onChange={() => set({ show: v })} />
            ))}
          </div>
          <Toggle label="סולם לוגריתמי" on={s.logT} onChange={(v) => set({ logT: v })} />
          {hasWkb(s.preset) && <Toggle label="WKB" on={s.wkb} onChange={(v) => set({ wkb: v })} />}
          <WideSlider
            label={`${LABELS.E}, ביחידות ${unitText(s)}`}
            value={s.E}
            min={E_MIN}
            max={info.eMax}
            step={E_STEP}
            format={(v) => fixed(v, 3)}
            onChange={(v) => set({ E: v })}
          />
          {info.uses.V0 && slider('V0')}
          {info.uses.a && slider('a')}
          {info.uses.alpha && slider('alpha')}
          {info.uses.d && slider('d')}
        </>
      }
    />
  );
}
