/**
 * ShootingMethod: the time-independent equation solved by shooting (lesson 5.1). Two stacked panels sharing the x axis.
 * Top: V(x) (ink, thick), the trial energy E (dashed `level` line with a handle; drag it or use the slider), the levels
 * the learner has found (dashed, labelled) or, with `showLevels`, all of them, and the classically forbidden region
 * V > E hatched. Bottom: the solution integrated from the left with ψ = 0 and ψ' > 0 (src/physics/numerov.ts, Numerov),
 * in arbitrary units scaled by the largest |ψ| in the allowed region (× `zoom`), the forbidden region hatched, a hollow
 * circle on each node. When E is not a level the tail grows; it is never drawn as a vertical spike: the curve is cut
 * where it leaves the panel and an arrow on the panel edge shows the sign it blows up with.
 * The figure shows a numerical shot (Numerov): it finds levels, it proves nothing; the exact values (infinite well,
 * oscillator) come from closed forms in src/physics/wells.ts and oscillator.ts and are labelled "נוסחה".
 *
 * UNITS  ħ = m = 1. x in L₀ (infinite well: its width L = 1; oscillator: ξ = x/√(ħ/mω)). The energy unit is shown on
 *   the E slider and in the read-out: E₁ = π²ħ²/2mL² (infinite well), ħω (oscillator), ħ²/(mL₀²) (finite, asymmetric).
 * PRESETS  infinite (walls at 0 and 1), finite (V = −V₀ for |x| < a), harmonic (V = x²/2), asymmetric (V = ½x² for
 *   x < 0 and V = 1.2x for x ≥ 0: a parabola and a ramp, no parity).
 *
 * Use:   <Spread figure={ShootingMethod} figureProps={{ preset: 'infinite', tasks: ['find-ground'] }}>
 *        <Step fig="fig-5-1" set={{ preset: 'harmonic', E: 0.9, zoom: 3 }}>
 *
 * PROPS (all optional except `preset`; `id` is added by the Spread)
 *   preset      'infinite' | 'finite' | 'harmonic' | 'asymmetric'   (step)
 *   presets     the presets offered as chips (default none: one or none, no chips)
 *   E           the trial energy in the preset's unit (step); default per preset, clamped to the slider range
 *   V0, a       finite well: depth (2 … 30, default 8) and half-width (0.5 … 2, default 1)   (step)
 *   showLevels  boolean, draw every level (numerical) as a dashed line   (step)
 *   zoom        1 … 30, magnifies ψ vertically (the clipped tail leaves sooner)   (step)
 *   tasks       task ids below
 * STEP KEYS  preset, E, V0, a, showLevels, zoom. A step that changes the preset first takes that preset's defaults.
 *   A step never ticks a task and clears the learner's brackets. `playing` is accepted and ignored (nothing moves).
 * CONTROLS  preset chips, a slider for E (it reaches below V_min on purpose), V₀ (finite), zoom, a chip "הצגת כל
 *   הרמות"; drag the dashed line in the top panel, ↑ ↓ ← → (Shift ×10) on the figure; ↺ "איפוס" returns to the props.
 * READ-OUTS  data-readout = key, number in [data-value] (text) and [data-num] (raw):
 *   E      the trial energy in the stated unit.
 *   tail   the sign ψ(x_max) blows up with: +1, −1, or 0 when it converges (|ψ(x_max)| < 10⁻³ of the allowed peak).
 *   nodes  the sign changes of the drawn ψ (= the levels below E, Sturm).
 *   found  the levels the learner has bracketed (numerical): two trial energies next to each other whose tails have
 *          opposite sign and that are closer than 1 % of the level's height above V_min. data-num = how many;
 *          data-vals = the levels, comma separated; data-ks = their 0-based indices.
 *   exact  (infinite, harmonic only) the closed-form value of the last found level, or of the level nearest E with
 *          `showLevels`; "—" with no data-num before that. Labelled "נוסחה".
 * TASKS (ticked only by the learner's own move of E)
 *   find-ground       bracket the lowest level (found includes level 0).
 *   find-third        bracket the level whose eigenfunction has two nodes.
 *   no-solution-below E below the minimum of V for at least a second.
 *   asymmetric-level  bracket any level of the asymmetric well.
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
  EnergyGate,
  PRESETS,
  PRESET_IDS,
  RANGES,
  addVisit,
  applyStep,
  belowMin,
  eRange,
  eStep,
  exactLevel,
  fixed,
  forbiddenRuns,
  foundLevels,
  isPreset,
  keyOf,
  levelName,
  levels,
  measure,
  nodesAt,
  normState,
  stateFromProps,
  tailExit,
  taskDone,
  unitText,
  vDisplay,
  vminDisplay,
  wellKey,
  xWindow,
  yWindow,
  type Found,
  type ShootState,
  type Visit,
} from './shootingmethod-model';

export interface ShootingMethodProps {
  id: string;
  preset: string;
  presets?: string[];
  E?: number;
  V0?: number;
  a?: number;
  showLevels?: boolean;
  zoom?: number;
  tasks?: string[];
}

/** the vertical half-range of the ψ panel; ψ/peak × zoom beyond it is clipped */
const YM = 1.3;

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
  legendH: number;
}

function geometry(view: View, s: ShootState): Geo {
  const narrow = view.w < 420;
  const l = narrow ? 40 : 48;
  const legendH = narrow ? 54 : 46;
  const gap = 40;
  const bottomPad = 26;
  const avail = view.h - legendH - gap - bottomPad;
  const hTop = avail * 0.46;
  const hBot = avail - hTop;
  const [w0, w1] = xWindow(s);
  const [y0, y1] = yWindow(s);
  const xAxis = { min: w0, max: w1, ticks: niceTicks(w0, w1, narrow ? 4 : 7), format: (v: number) => fixed(v, Math.abs(v) < 10 && v !== Math.round(v) ? 1 : 0) };
  const topBox = insetBox({ x: 0, y: legendH, w: view.w, h: hTop }, { l, r: 12, t: 0, b: 0 });
  const top = makePlot(topBox, xAxis, {
    min: y0,
    max: y1,
    ticks: niceTicks(y0, y1, 4).filter((v) => v >= y0 && v <= y1),
    format: (v) => fixed(v, 1).replace(/\.0$/, ''),
  });
  const botBox = insetBox({ x: 0, y: legendH + hTop + gap, w: view.w, h: hBot }, { l, r: 12, t: 0, b: 0 });
  const bot = makePlot(botBox, xAxis, { min: -YM, max: YM, ticks: [0], format: () => '0' });
  return { top, bot, narrow, legendH };
}

// ----- drawing helpers (the figures of this repo each carry their own small copies)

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

/** diagonal hatching inside the current path (the classically forbidden region) */
function hatchClip(ctx: CanvasRenderingContext2D, box: { x: number; y: number; w: number; h: number }, color: string, spacing = 6) {
  ctx.save();
  ctx.clip();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  for (let k = -box.h; k < box.w + box.h; k += spacing) {
    ctx.moveTo(box.x + k, box.y + box.h);
    ctx.lineTo(box.x + k + box.h, box.y);
  }
  ctx.stroke();
  ctx.restore();
}

function hatchRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, color: string, spacing = 6) {
  if (w <= 0 || h <= 0) return;
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  hatchClip(ctx, { x, y, w, h }, color, spacing);
  ctx.restore();
}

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

function tlabel(ctx: CanvasRenderingContext2D, c: Palette, text: string, x: number, y: number, o: { align?: CanvasTextAlign; color?: string; base?: CanvasTextBaseline; size?: number; plate?: boolean } = {}) {
  ctx.save();
  ctx.font = `600 ${o.size ?? 12}px ${c.fontUi}`;
  ctx.direction = 'ltr';
  ctx.textAlign = o.align ?? 'left';
  ctx.textBaseline = o.base ?? 'alphabetic';
  if (o.plate) {
    const w = ctx.measureText(text).width;
    const x0 = o.align === 'right' ? x - w : o.align === 'center' ? x - w / 2 : x;
    ctx.fillStyle = withAlpha(c.paper, 0.85);
    ctx.fillRect(x0 - 2, y - (o.size ?? 12), w + 4, (o.size ?? 12) + 4);
  }
  ctx.fillStyle = o.color ?? c.ink;
  ctx.fillText(text, x, y);
  ctx.restore();
}

interface LegendItem {
  swatch: (x: number, y: number) => void;
  sym?: string;
  word?: string;
}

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
    it.swatch(cx, cy);
    cx += 22;
    ctx.save();
    ctx.font = `600 11px ${c.fontUi}`;
    ctx.fillStyle = c.ink2;
    ctx.textBaseline = 'middle';
    if (it.sym) {
      ctx.direction = 'ltr';
      ctx.textAlign = 'left';
      ctx.fillText(it.sym, cx, cy);
      cx += ctx.measureText(it.sym).width + 4;
    }
    if (it.word) {
      ctx.direction = 'rtl';
      ctx.textAlign = 'left';
      ctx.fillText(it.word, cx, cy);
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

/** an arrow on the panel edge pointing out of the panel: dir −1 up, +1 down (screen) */
function edgeArrow(ctx: CanvasRenderingContext2D, x: number, yEdge: number, dir: -1 | 1, color: string) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2.4;
  const tip = yEdge + dir * 2;
  const tail = tip - dir * 18;
  ctx.beginPath();
  ctx.moveTo(x, tail);
  ctx.lineTo(x, tip - dir * 8);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x, tip);
  ctx.lineTo(x - 6, tip - dir * 10);
  ctx.lineTo(x + 6, tip - dir * 10);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

// ----- texts

const TASK_LABEL: Record<string, string> = {
  'find-ground': `הזיזו את ${iso('E')} עד שהזנב מחליף סימן בין שתי אנרגיות שהפער ביניהן קטן מ-${iso('1%')} מגובה הרמה: כך תמצאו את הרמה הנמוכה ביותר.`,
  'find-third': `מצאו באותה דרך (פער עד ${iso('1%')}) את הרמה שהפונקציה שלה חוצה את הציר פעמיים.`,
  'no-solution-below': `הורידו את ${iso('E')} מתחת למינימום של ${iso('V(x)')} והישארו שם לפחות שנייה אחת.`,
  'asymmetric-level': `בבור הא-סימטרי מצאו רמה אחת בעזרת הזנב (פער עד ${iso('1%')}).`,
};

const LABEL_E = 'E: האנרגיה לניסוי';

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

export default function ShootingMethod(props: ShootingMethodProps) {
  const [s, setS] = useState<ShootState>(() => stateFromProps(props));
  const [found, setFound] = useState<Found[]>([]);
  const [belowHeld, setBelowHeld] = useState(false);
  const [live, setLive] = useState('');
  const sRef = useRef(s);
  const visits = useRef<Visit[]>([]);
  const gate = useRef(new EnergyGate()).current;
  const dragging = useRef(false);
  const narrow = useNarrow();
  const has = (t: string) => props.tasks?.includes(t) ?? false;

  const info = PRESETS[s.preset];
  const d = measure(s);
  const unit = unitText(s);
  const tasks: TaskDef[] = (props.tasks ?? []).map((id) => ({ id, label: <MathText text={TASK_LABEL[id] ?? id} /> }));
  const ground = levels(s);

  const commit = (next: ShootState) => {
    sRef.current = next;
    setS(next);
  };

  /** The learner's own change: the only path that can tick a task (see the header). */
  const userSet = (next: ShootState) => {
    const prev = sRef.current;
    const norm = normState(next);
    if (keyOf(norm) === keyOf(prev)) return;
    const sameWell = wellKey(norm) === wellKey(prev);
    if (!sameWell) {
      visits.current = [];
      setFound([]);
      gate.reset();
      setBelowHeld(false);
    }
    if (sameWell && norm.E !== prev.E) {
      gate.learner(prev.E, norm.E);
      visits.current = addVisit(visits.current, { E: norm.E, nodes: nodesAt(norm) });
      const f = foundLevels(visits.current, vminDisplay(norm));
      setFound(f);
      for (const id of ['find-ground', 'find-third', 'asymmetric-level']) {
        if (has(id) && gate.allows(norm.E) && taskDone(id, norm, f)) markTask(`${props.id}:${id}`);
      }
      setBelowHeld(gate.allows(norm.E) && belowMin(norm));
    }
    commit(norm);
  };

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        const next = applyStep(sRef.current, st);
        visits.current = [];
        setFound([]);
        setBelowHeld(false);
        gate.step(next.E);
        commit(next);
      }),
    [props.id],
  );

  // E below the bottom of V for a second, reached by the learner
  useEffect(() => {
    if (!belowHeld || !has('no-solution-below')) return;
    const id = setTimeout(() => markTask(`${props.id}:no-solution-below`), 1000);
    return () => clearTimeout(id);
  }, [belowHeld]);

  useEffect(() => {
    const id = setTimeout(() => {
      const parts = [`${info.label}.`, iso(`E = ${fixed(s.E, 4)} ${unit}`), `${d.nodes} צמתים.`];
      parts.push(d.tail === 0 ? 'הזנב מתכנס.' : d.tail > 0 ? 'הזנב חיובי.' : 'הזנב שלילי.');
      if (found.length) parts.push(`נמצאו: ${found.map((f) => iso(`${levelName(s, f.k)} ≈ ${fixed(f.E, 4)}`)).join(', ')}.`);
      setLive(parts.join(' '));
    }, 300);
    return () => clearTimeout(id);
  }, [s, found]);

  // ----- drawing
  const draw = ({ ctx, view, palette: col }: FrameInfo) => {
    const g = geometry(view, s);
    const { top, bot } = g;
    const grid = { ...col, rule: withAlpha(col.ink3, 0.18) };
    const [w0, w1] = xWindow(s);
    const Vd = vDisplay(s);
    const runs = forbiddenRuns(s);
    const [, yHi] = yWindow(s);
    const showFound = found.length > 0 || s.showLevels;

    // ================= legend
    {
      const items: LegendItem[] = [
        { swatch: lineSwatch(ctx, col.curve, 2.6, []), sym: 'V(x)' },
        { swatch: lineSwatch(ctx, col.level, 2, [6, 3]), sym: 'E' },
        { swatch: lineSwatch(ctx, col.psiRe, 2.2, []), sym: 'ψ(x)' },
      ];
      if (runs.length > 0)
        items.push({
          swatch: (x, yy) => {
            hatchRect(ctx, x, yy - 5, 18, 10, col.forbidden, 4);
            ctx.save();
            ctx.strokeStyle = col.forbidden;
            ctx.lineWidth = 1;
            ctx.strokeRect(x, yy - 5, 18, 10);
            ctx.restore();
          },
          word: 'אסור',
        });
      if (showFound) items.push({ swatch: lineSwatch(ctx, col.level, 1.4, [2, 3]), word: 'רמה שנמצאה' });
      legendRow(ctx, col, items, top.box.x + (g.narrow ? 0 : 4), 14, view.w - 70);
    }

    // ================= top panel: V(x), E, levels
    {
      const { box, px, py } = top;
      drawAxes(ctx, top, grid);
      tlabel(ctx, col, 'x/L₀', box.x + box.w, box.y + box.h + 24, { align: 'right', color: col.ink2, size: 11 });
      tlabel(ctx, col, `E/${unit}`, box.x + 6, box.y + 13, { align: 'left', color: col.ink2, size: 11 });

      ctx.save();
      clipTo(ctx, box);

      // the forbidden region: between the E line and V(x)
      const N = 360;
      for (const [a, b] of runs) {
        ctx.beginPath();
        const xs: number[] = [];
        const i0 = Math.max(0, Math.floor(((a - w0) / (w1 - w0)) * N));
        const i1 = Math.min(N, Math.ceil(((b - w0) / (w1 - w0)) * N));
        for (let i = i0; i <= i1; i++) xs.push(w0 + ((w1 - w0) * i) / N);
        xs[0] = Math.max(a, w0);
        xs[xs.length - 1] = Math.min(b, w1);
        xs.forEach((x, i) => {
          const v = Math.min(Vd(x), yHi + 1);
          if (i === 0) ctx.moveTo(px(x), py(v));
          else ctx.lineTo(px(x), py(v));
        });
        for (let i = xs.length - 1; i >= 0; i--) ctx.lineTo(px(xs[i]!), py(s.E));
        ctx.closePath();
        hatchClip(ctx, box, col.forbidden);
      }

      // the potential
      ctx.strokeStyle = col.curve;
      ctx.lineWidth = 2.8;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      if (s.preset === 'infinite') {
        ctx.moveTo(px(0), box.y);
        ctx.lineTo(px(0), py(0));
        ctx.lineTo(px(1), py(0));
        ctx.lineTo(px(1), box.y);
      } else if (s.preset === 'finite') {
        ctx.moveTo(box.x, py(0));
        ctx.lineTo(px(-s.a), py(0));
        ctx.lineTo(px(-s.a), py(-s.V0));
        ctx.lineTo(px(s.a), py(-s.V0));
        ctx.lineTo(px(s.a), py(0));
        ctx.lineTo(box.x + box.w, py(0));
      } else {
        const M2 = 400;
        for (let i = 0; i <= M2; i++) {
          const x = w0 + ((w1 - w0) * i) / M2;
          if (i === 0) ctx.moveTo(px(x), py(Vd(x)));
          else ctx.lineTo(px(x), py(Vd(x)));
        }
      }
      ctx.stroke();

      // levels: the found ones (and every one with showLevels), dashed and labelled at the right end
      const shown = new Map<number, number>();
      if (s.showLevels) ground.forEach((e, k) => shown.set(k, e));
      for (const f of found) shown.set(f.k, f.E);
      ctx.save();
      ctx.strokeStyle = col.level;
      ctx.setLineDash([2, 4]);
      for (const [k, e] of shown) {
        const isFound = found.some((f) => f.k === k);
        ctx.lineWidth = isFound ? 2 : 1.2;
        ctx.beginPath();
        ctx.moveTo(box.x, py(e));
        ctx.lineTo(box.x + box.w, py(e));
        ctx.stroke();
      }
      ctx.restore();
      for (const [k, e] of shown) tlabel(ctx, col, levelName(s, k), box.x + box.w - 4, py(e) - 3, { align: 'right', color: col.level, size: 11, plate: true });

      // the trial energy
      ctx.strokeStyle = col.level;
      ctx.lineWidth = 2.2;
      ctx.setLineDash([8, 4]);
      ctx.beginPath();
      ctx.moveTo(box.x, py(s.E));
      ctx.lineTo(box.x + box.w, py(s.E));
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = col.level;
      ctx.beginPath();
      ctx.moveTo(box.x + 1, py(s.E) - 6);
      ctx.lineTo(box.x + 11, py(s.E));
      ctx.lineTo(box.x + 1, py(s.E) + 6);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    // ================= bottom panel: ψ
    {
      const { box, px, py } = bot;
      drawAxes(ctx, bot, grid);
      tlabel(ctx, col, 'x/L₀', box.x + box.w, box.y + box.h + 24, { align: 'right', color: col.ink2, size: 11 });
      tlabel(ctx, col, 'ψ', box.x + 6, box.y + 13, { align: 'left', color: col.ink2, size: 12 });
      hlabel(ctx, col, 'קנה מידה שרירותי', box.x + 132, box.y + 14, col.ink2);
      if (s.zoom !== 1) tlabel(ctx, col, `×${s.zoom}`, box.x + 138, box.y + 14, { align: 'left', color: col.ink2, size: 11 });

      ctx.save();
      clipTo(ctx, box);
      for (const [a, b] of runs) hatchRect(ctx, px(Math.max(a, w0)), box.y, px(Math.min(b, w1)) - px(Math.max(a, w0)), box.h, col.forbidden);

      // the zero line
      ctx.strokeStyle = withAlpha(col.ink2, 0.7);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(box.x, py(0));
      ctx.lineTo(box.x + box.w, py(0));
      ctx.stroke();

      // ψ: runs inside the panel, cut at the edge where the curve leaves, never joined across the outside
      const { x, psi } = d.shot;
      const f = s.zoom / d.peak;
      ctx.strokeStyle = col.psiRe;
      ctx.lineWidth = 2.4;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      let pen = false;
      for (let i = 0; i < x.length; i++) {
        const v = psi[i]! * f;
        const inside = Math.abs(v) <= YM;
        if (i === 0) {
          ctx.moveTo(px(x[0]!), py(v));
          pen = true;
          continue;
        }
        const pv = psi[i - 1]! * f;
        const pin = Math.abs(pv) <= YM;
        if (pin && inside) ctx.lineTo(px(x[i]!), py(v));
        else if (pin && !inside) {
          const edge = v > 0 ? YM : -YM;
          const t = (edge - pv) / (v - pv);
          ctx.lineTo(px(x[i - 1]! + t * (x[i]! - x[i - 1]!)), py(edge));
          pen = false;
        } else if (!pin && inside) {
          const edge = pv > 0 ? YM : -YM;
          const t = (edge - pv) / (v - pv);
          ctx.moveTo(px(x[i - 1]! + t * (x[i]! - x[i - 1]!)), py(edge));
          ctx.lineTo(px(x[i]!), py(v));
          pen = true;
        }
      }
      void pen;
      ctx.stroke();
      ctx.restore();

      // the nodes
      for (const nx of d.nodeX) {
        if (nx < w0 || nx > w1) continue;
        dot(ctx, px(nx), py(0), 4.2, col.ink, col.paper, false);
      }

      // the tail: an arrow on the edge where the curve leaves for good, or a mark on the end value
      const exit = tailExit(d, s.zoom, YM);
      if (exit) {
        const ex = clamp(px(exit.x), box.x + 16, box.x + box.w - 16);
        const up = exit.sign > 0;
        edgeArrow(ctx, ex, up ? box.y : box.y + box.h, up ? -1 : 1, col.psiRe);
        tlabel(ctx, col, up ? '+∞' : '−∞', ex + 10, up ? box.y + 22 : box.y + box.h - 14, { color: col.psiRe, size: 12, plate: true });
      } else {
        const i = x.length - 1;
        const X = px(Math.min(x[i]!, w1));
        dot(ctx, X, py(psi[i]! * f), 4.5, col.psiRe, col.paper, true);
        tlabel(ctx, col, d.tail === 0 ? 'ψ(x_max) ≈ 0' : d.tail > 0 ? 'ψ(x_max) > 0' : 'ψ(x_max) < 0', box.x + box.w - 6, py(psi[i]! * f) + (psi[i]! > 0 ? 18 : -10), { align: 'right', color: col.ink, size: 11, plate: true });
      }
    }
  };

  const { canvasRef, invalidate, viewRef } = useFigureCanvas(draw, { worldWidth: 1.5, worldHeight: 1, animate: false });
  useEffect(invalidate, [s, found]);

  /** dragging in the top panel sets E to the pointer's height */
  const eFromPointer = (e: PointerEvent): number | null => {
    const view = viewRef.current;
    if (!view) return null;
    const canvas = e.currentTarget as HTMLCanvasElement;
    const { top } = geometry(view, s);
    const t = (top.box.y + top.box.h - (e.clientY - canvas.getBoundingClientRect().top)) / top.box.h;
    const [y0, y1] = yWindow(s);
    const [lo, hi] = eRange(s);
    return clamp(y0 + t * (y1 - y0), lo, hi);
  };
  const inTop = (e: PointerEvent) => {
    const view = viewRef.current;
    if (!view) return false;
    const canvas = e.currentTarget as HTMLCanvasElement;
    const { top } = geometry(view, s);
    const y = e.clientY - canvas.getBoundingClientRect().top;
    return y >= top.box.y - 6 && y <= top.box.y + top.box.h + 6;
  };
  const moveTo = (e: PointerEvent) => {
    const v = eFromPointer(e);
    if (v === null) return;
    const st = eStep(s);
    userSet({ ...sRef.current, E: Math.round(v / st) * st });
  };
  const onPointerDown = (e: PointerEvent) => {
    if (!inTop(e)) return;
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
    const step = eStep(s) * (e.shiftKey ? 10 : 1);
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
      e.preventDefault();
      userSet({ ...sRef.current, E: sRef.current.E + step });
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
      e.preventDefault();
      userSet({ ...sRef.current, E: sRef.current.E - step });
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

  const hasExact = exactLevel(s, 0) !== null;
  let exactK: number | null = null;
  if (hasExact) {
    if (found.length > 0) exactK = found[found.length - 1]!.k;
    else if (s.showLevels) {
      let best = 0;
      for (let k = 0; k < Math.max(1, ground.length); k++) if (Math.abs(exactLevel(s, k)! - s.E) < Math.abs(exactLevel(s, best)! - s.E)) best = k;
      exactK = best;
    }
  }
  const exactV = exactK === null ? null : exactLevel(s, exactK)!;

  const tailText = d.tail === 0 ? '0' : d.tail > 0 ? '+1' : '−1';
  const readout = (
    <>
      {ro('E', `E/${unit} =`, fixed(s.E, 4), s.E)}
      {ro('tail', 'זנב:', tailText, d.tail, d.tail === 0 ? ' (מתכנס)' : d.tail > 0 ? ' (עולה)' : ' (יורד)')}
      {ro('nodes', 'צמתים:', String(d.nodes), d.nodes)}
      <span data-readout="found" data-vals={found.map((f) => f.E).join(',')} data-ks={found.map((f) => f.k).join(',')}>
        נמצאו (חישוב מספרי):{' '}
        <b class="q">
          <span data-value data-num={String(found.length)}>
            {found.length === 0 ? '—' : <MathText text={found.map((f) => iso(`${levelName(s, f.k)} ≈ ${fixed(f.E, 4)}`)).join('  ')} />}
          </span>
        </b>
      </span>
      {hasExact &&
        ro('exact', exactK === null ? 'נוסחה:' : `נוסחה, ${levelName(s, exactK)} =`, exactV === null ? '—' : fixed(exactV, 4), exactV, exactK === null ? null : ' (מדויק)')}
    </>
  );

  const offered = (props.presets ?? []).filter(isPreset);
  const set = (over: Partial<ShootState>) => userSet({ ...sRef.current, ...over });
  const [eLo, eHi] = eRange(s);

  return (
    <SimShell
      fig={props.id}
      label={`איור חי: שיטת הירי, ${info.label}. למעלה הפוטנציאל והאנרגיה לניסוי, למטה הפתרון שמתחיל משמאל. ${iso(`E = ${fixed(s.E, 4)} ${unit}`)}, ${d.nodes} צמתים, ${d.tail === 0 ? 'הזנב מתכנס' : d.tail > 0 ? 'הזנב עולה' : 'הזנב יורד'}. במקלדת: חצים מזיזים את E.`}
      canvasRef={canvasRef}
      aspect={narrow ? 0.85 : 1.5}
      live={live}
      tasks={tasks}
      cursor="default"
      onKeyDown={onKeyDown}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onReset={() => {
        const next = stateFromProps(props);
        visits.current = [];
        setFound([]);
        setBelowHeld(false);
        gate.reset();
        commit(next);
        setLive('האיור אופס.');
      }}
      readout={readout}
      controls={
        <>
          {offered.length > 1 && (
            <div class="group" role="group" aria-label="הפוטנציאל">
              {PRESET_IDS.filter((id) => offered.includes(id)).map((id) => {
                const on = s.preset === id;
                return <Toggle key={id} label={PRESETS[id].label} on={on} onChange={() => !on && userSet(applyStep(sRef.current, { preset: id }))} />;
              })}
            </div>
          )}
          <Toggle label="הצגת כל הרמות" on={s.showLevels} onChange={(v) => set({ showLevels: v })} />
          <WideSlider
            label={`${LABEL_E}, ביחידות ${unit}`}
            value={s.E}
            min={eLo}
            max={eHi}
            step={eStep(s)}
            format={(v) => fixed(v, 3)}
            onChange={(v) => set({ E: v })}
          />
          {info.uses.V0 && (
            <WideSlider
              label="V₀: עומק הבור"
              value={s.V0}
              min={RANGES.V0[0]}
              max={RANGES.V0[1]}
              step={RANGES.V0[2]}
              format={(v) => fixed(v, 1)}
              onChange={(v) => set({ V0: v })}
            />
          )}
          <WideSlider
            label="הגדלת ψ"
            value={s.zoom}
            min={RANGES.zoom[0]}
            max={RANGES.zoom[1]}
            step={RANGES.zoom[2]}
            format={(v) => `×${fixed(v, 1)}`}
            onChange={(v) => set({ zoom: v })}
          />
        </>
      }
    />
  );
}
