/**
 * WaveFunctionView: a wave function ψ(x) as an amplitude (lesson 4.1). One panel on the window [−8, 8] (units of an
 * arbitrary length L₀): Re ψ (solid, psiRe), Im ψ (dashed, psiIm) and |ψ|² (line over a filled area, density /
 * densityFill). A draggable interval [a, b] is shaded (band, and the part of |ψ|² above it) and its integral ∫ₐᵇ|ψ|² is
 * read out; ⟨x⟩ is a marker (a line with a triangle on the axis) and Δx a bar centred on it. Every preset is a closed
 * form in `wavefunctionview-model.ts`, drawn unnormalised (peak amplitude 1) or divided by √N, N = ∫|ψ|²dx; all
 * integrals are quadrature over the whole line, not only the window.
 *
 * PRESETS  'gaussian' | 'two-bumps' | 'box' | 'exp-abs' | 'phase-twist'
 *   phase-twist is a Gaussian times e^{ik₀x}: |ψ|² is the plain Gaussian's for every k₀, Re ψ and Im ψ are not.
 *
 * Use:   <Spread figure={WaveFunctionView} figureProps={{ preset: 'two-bumps', sigma: 0.7, sep: 4, tasks: ['half'] }}>
 *        <Step fig="fig-4-1a" set={{ preset: 'phase-twist', k0: 2, show: 'both' }}>
 *
 * PROPS (all optional; `id` is added by the Spread; `preset` defaults to 'gaussian')
 *   preset     the five above.                                                         (step)
 *   presets    the presets offered as chips (default all; none or one: no chips).
 *   sigma      width: Δx of |ψ|² for every preset (the std of each bump for two-bumps). 0.3 … 2, default 1.  (step)
 *   x0         centre. −3 … 3, default 0.                                              (step)
 *   k0         phase-twist wavenumber, −6 … 6, default 2.                              (step)
 *   sep        two-bumps separation of the two centres, 0 … 6, default 4.              (step)
 *   a, b       the interval, −8 … 8, a < b by at least 0.05; defaults −1 and 1.        (step)
 *   show       'reim' (Re ψ and Im ψ) | 'density' (|ψ|²) | 'both' (all three, default).  (step)
 *   normalise  true (default): ψ divided by √N. false: the unnormalised ψ, with N and the constant 1/√N read out.  (step)
 *   f          which ⟨f(x)⟩ is read out: 'x2' (default) | 'abs' | 'x3'.               (step)
 *   tasks      task ids below.
 *   A step may carry `playing`; the figure has no time, so it is ignored. A step never ticks a task.
 * CONTROLS  chips (preset, show, f), the toggle "נרמול", sliders a, b, σ, x₀ and, per preset, k₀ or sep (dir="ltr");
 *   drag on the canvas moves the nearer of a and b; ← → move the selected one (Shift ×10), ↑ selects b, ↓ selects a;
 *   reset ↺ "איפוס" returns to the props' state. Nothing animates.
 * UNITS  x, a, b, σ, x₀, Δx, sep in L₀; ⟨f⟩ in L₀ to the power of f's degree; k₀ in 1/L₀; normalised ψ in L₀^(−1/2).
 * READ-OUTS  data-readout = key, the number in [data-value] (text) and [data-num] (raw):
 *   prob    ∫ₐᵇ|ψ|² of the ψ on screen (a probability only when normalised; data-normalised "true"/"false").
 *   norm    ∫|ψ|² of the ψ on screen: 1 when normalised, N otherwise.
 *   nconst  the constant 1/√N that normalises ψ (extra key).
 *   mean    ⟨x⟩;  dx  Δx;  meanf  ⟨f(x)⟩ (data-f = the chosen f). These three always use the weight |ψ|²/N.
 * TASKS (ticked only by the learner's own change, never by a step nor by the exact state the last step produced;
 *   a task ticks only after the learner moved a parameter it is about: a, b for half; k₀ for same-density; the toggle for normalise)
 *   half          two-bumps, normalised, the probability of [a, b] is 0.5 ± 0.01.
 *   same-density  phase-twist and k₀ moved by at least 1 from the value the last step (or the props) set.
 *   normalise     the learner turns "נרמול" on from the unnormalised ψ.
 */

import { useEffect, useRef, useState } from 'preact/hooks';
import { markTask } from '~/progress/store';
import { subscribeSteps, type StepState } from '~/ui/steps';
import { useFigureCanvas, type FrameInfo, type Palette } from './core/canvas';
import { withAlpha } from './core/ink';
import { iso } from './core/iso';
import { M, MathText } from './core/MathText';
import { drawAxes, insetBox, makePlot, niceTicks } from './core/plot';
import SimShell, { Toggle, WideSlider, type TaskDef } from './core/SimShell';
import {
  AB,
  FKINDS,
  K0,
  PRESETS,
  SEP,
  SHOWS,
  SIGMA,
  TASK_IDS,
  TaskGate,
  VIEW,
  X0,
  breakPoints,
  clamp,
  clampInterval,
  clampState,
  fmt,
  isFKind,
  isPreset,
  isShow,
  moments,
  psiRaw,
  readouts,
  taskDone,
  type FKind,
  type Moments,
  type Params,
  type Preset,
  type Show,
  type State,
} from './wavefunctionview-model';

const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const WIDE_MIN = 540;

export interface WaveFunctionViewProps {
  id: string;
  preset?: Preset;
  presets?: string[];
  sigma?: number;
  x0?: number;
  k0?: number;
  sep?: number;
  a?: number;
  b?: number;
  show?: Show;
  normalise?: boolean;
  f?: FKind;
  tasks?: string[];
}

const fresh = (p: WaveFunctionViewProps): State =>
  clampState({
    preset: isPreset(p.preset) ? p.preset : 'gaussian',
    sigma: num(p.sigma) ? p.sigma : SIGMA.def,
    x0: num(p.x0) ? p.x0 : X0.def,
    k0: num(p.k0) ? p.k0 : K0.def,
    sep: num(p.sep) ? p.sep : SEP.def,
    a: num(p.a) ? p.a : -1,
    b: num(p.b) ? p.b : 1,
    show: isShow(p.show) ? p.show : 'both',
    normalise: typeof p.normalise === 'boolean' ? p.normalise : true,
    f: isFKind(p.f) ? p.f : 'x2',
  });

function applyStep(prev: State, st: StepState): State {
  const n: State = { ...prev };
  if (isPreset(st.preset)) n.preset = st.preset;
  if (num(st.sigma)) n.sigma = st.sigma;
  if (num(st.x0)) n.x0 = st.x0;
  if (num(st.k0)) n.k0 = st.k0;
  if (num(st.sep)) n.sep = st.sep;
  if (num(st.a)) n.a = st.a;
  if (num(st.b)) n.b = st.b;
  if (isShow(st.show)) n.show = st.show;
  if (typeof st.normalise === 'boolean') n.normalise = st.normalise;
  if (isFKind(st.f)) n.f = st.f;
  return clampState(n);
}

const keyOf = (s: State) => [s.preset, s.sigma, s.x0, s.k0, s.sep, s.a, s.b, s.show, s.normalise, s.f].join('|');

const PRESET_LABEL: Record<Preset, string> = {
  gaussian: 'גאוסיאן',
  'two-bumps': 'שתי פסגות',
  box: 'תיבה',
  'exp-abs': iso('e^{−|x|}'),
  'phase-twist': 'גאוסיאן עם פאזה',
};
const SHOW_LABEL: Record<Show, string> = {
  reim: `${iso('Re ψ')} ו-${iso('Im ψ')}`,
  density: iso('|ψ|²'),
  both: 'שלושתם',
};
const F_LABEL: Record<FKind, { text: string; unit: string }> = {
  x2: { text: '⟨x²⟩', unit: 'L₀²' },
  abs: { text: '⟨|x|⟩', unit: 'L₀' },
  x3: { text: '⟨x³⟩', unit: 'L₀³' },
};

const TASK_LABEL: Record<string, string> = {
  half: `בחרו את הקטע ${iso('[a, b]')} כך שההסתברות בתוכו תהיה ${iso('0.50')} (בטעות של ${iso('0.01')}).`,
  'same-density': `עברו לגאוסיאן עם פאזה, הזיזו את ${iso('k₀')} ביותר מ-${iso('1')} והשוו את ${iso('|ψ|²')} לפני ואחרי.`,
  normalise: `קראו את הנורמה של הפונקציה שאינה מנורמלת, ואז לחצו על "נרמול".`,
};

// ----- moments cache: a, b and the toggles do not change the shape, so a drag recomputes only the interval

let cacheKey = '';
let cacheVal: Moments | null = null;
function momentsOf(p: Params): Moments {
  const k = `${p.preset}|${p.sigma}|${p.x0}|${p.preset === 'phase-twist' ? p.k0 : 0}|${p.preset === 'two-bumps' ? p.sep : 0}`;
  if (k !== cacheKey || !cacheVal) {
    cacheKey = k;
    cacheVal = moments(p);
  }
  return cacheVal;
}

// ----- drawing

const niceUp = (v: number) => {
  const pow = 10 ** Math.floor(Math.log10(v));
  return ([1, 1.5, 2, 3, 4, 5, 6, 8, 10].find((f) => f * pow >= v - 1e-12) ?? 10) * pow;
};

function label(ctx: CanvasRenderingContext2D, col: Palette, text: string, x: number, y: number, o: { align?: CanvasTextAlign; color?: string; size?: number; weight?: number; bg?: boolean } = {}) {
  ctx.save();
  ctx.font = `${o.weight ?? 600} ${o.size ?? 11}px ${col.fontUi}`;
  ctx.direction = 'ltr';
  ctx.textAlign = o.align ?? 'left';
  ctx.textBaseline = 'middle';
  if (o.bg) {
    const w = ctx.measureText(text).width;
    const x0 = o.align === 'center' ? x - w / 2 : o.align === 'right' ? x - w : x;
    ctx.fillStyle = withAlpha(col.paper, 0.82);
    ctx.fillRect(x0 - 2, y - 8, w + 4, 16);
  }
  ctx.fillStyle = o.color ?? col.ink;
  ctx.fillText(text, x, y);
  ctx.restore();
}

interface Geo {
  boxX: number;
  boxW: number;
}

export default function WaveFunctionView(props: WaveFunctionViewProps) {
  const [s, setS] = useState<State>(() => fresh(props));
  const [live, setLive] = useState('');
  const [wide, setWide] = useState(false);
  const sRef = useRef(s);
  sRef.current = s;
  const gate = useRef(new TaskGate()).current;
  const k0Anchor = useRef(s.k0);
  const active = useRef<'a' | 'b'>('a');
  const drag = useRef<'a' | 'b' | null>(null);
  const geo = useRef<Geo>({ boxX: 0, boxW: 1 });

  const m = momentsOf(s);
  const r = readouts(s, m);
  const tasks: TaskDef[] = (props.tasks ?? []).filter((t) => TASK_IDS.includes(t)).map((id) => ({ id, label: <MathText text={TASK_LABEL[id] ?? id} /> }));

  /** The learner's own change: the only path that can tick a task (see the header). */
  const userSet = (raw: State) => {
    const prev = sRef.current;
    const next = clampState(raw);
    if (keyOf(next) === keyOf(prev)) return;
    sRef.current = next;
    setS(next);
    gate.learner(prev, next);
    const rn = readouts(next, momentsOf(next));
    for (const id of props.tasks ?? []) {
      if (gate.allows(id, next) && taskDone(id, next, rn, { k0Anchor: k0Anchor.current, prev })) markTask(`${props.id}:${id}`);
    }
  };

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        setS((prev) => {
          const next = applyStep(prev, st);
          gate.step(next);
          k0Anchor.current = next.k0;
          return next;
        });
      }),
    [props.id],
  );

  useEffect(() => {
    const id = setTimeout(() => {
      setLive(
        [
          `${PRESET_LABEL[s.preset]}.`,
          iso(`${s.normalise ? 'P' : '∫|ψ|²'}[a, b] = ${fmt(r.prob)}`),
          iso(`∫|ψ|² = ${fmt(r.norm)}`),
          iso(`⟨x⟩ = ${fmt(r.mean, 2)}`),
          `${iso(`Δx = ${fmt(r.dx, 2)}`)}.`,
        ].join(' '),
      );
    }, 300);
    return () => clearTimeout(id);
  }, [s]);

  const draw = ({ ctx, view, palette: col }: FrameInfo) => {
    const narrow = view.w < 480;
    const top = narrow ? 56 : 38;
    const box = insetBox({ x: 0, y: 0, w: view.w, h: view.h }, { l: narrow ? 38 : 44, r: 14, t: top, b: 30 });
    geo.current = { boxX: box.x, boxW: box.w };
    const scale = s.normalise ? 1 / Math.sqrt(m.N) : 1;
    const params: Params = s;

    // samples, with both sides of every jump
    const n = clamp(Math.ceil(box.w * 1.5), 240, 900);
    const xs: number[] = [];
    for (let i = 0; i <= n; i++) xs.push(-VIEW + (2 * VIEW * i) / n);
    for (const j of breakPoints(params)) if (j > -VIEW && j < VIEW) xs.push(j - 1e-9, j + 1e-9);
    xs.sort((u, v) => u - v);
    const re: number[] = [];
    const im: number[] = [];
    const de: number[] = [];
    let ampMax = 0;
    let densMax = 0;
    for (const x of xs) {
      const [pr, pi] = psiRaw(params, x);
      re.push(pr * scale);
      im.push(pi * scale);
      const d = (pr * pr + pi * pi) * scale * scale;
      de.push(d);
      ampMax = Math.max(ampMax, Math.hypot(pr, pi) * scale);
      densMax = Math.max(densMax, d);
    }
    const yhi = niceUp(Math.max(ampMax, densMax) * 1.12);
    const ylo = s.preset === 'phase-twist' ? -yhi : -0.06 * yhi;
    const plot = makePlot(
      box,
      { min: -VIEW, max: VIEW, ticks: narrow ? [-8, -4, 0, 4, 8] : [-8, -6, -4, -2, 0, 2, 4, 6, 8], format: (v) => String(v).replace('-', '−') },
      { min: ylo, max: yhi, ticks: niceTicks(Math.max(ylo, -yhi), yhi, 4).filter((v) => v >= ylo - 1e-9), format: (v) => String(Math.round(v * 100) / 100).replace('-', '−') },
    );
    const { px, py } = plot;
    drawAxes(ctx, plot, { ...col, rule: withAlpha(col.ink3, 0.18) });

    const showDens = s.show !== 'reim';
    const showAmp = s.show !== 'density';
    const xa = px(s.a);
    const xb = px(s.b);

    // the interval as a band
    ctx.save();
    ctx.fillStyle = withAlpha(col.accent, 0.1);
    ctx.fillRect(xa, box.y, xb - xa, box.h);
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x, box.y - 2, box.w, box.h + 4);
    ctx.clip();
    if (showDens) {
      const area = () => {
        ctx.beginPath();
        xs.forEach((x, i) => (i === 0 ? ctx.moveTo(px(x), py(0)) : ctx.lineTo(px(x), py(0))));
        for (let i = xs.length - 1; i >= 0; i--) ctx.lineTo(px(xs[i]!), py(de[i]!));
        ctx.closePath();
      };
      area();
      ctx.fillStyle = col.densityFill;
      ctx.fill();
      // the probability: the area under |ψ|² between a and b, darker
      ctx.save();
      ctx.beginPath();
      ctx.rect(xa, box.y - 2, xb - xa, box.h + 4);
      ctx.clip();
      area();
      ctx.fillStyle = withAlpha(col.density, 0.5);
      ctx.fill();
      ctx.restore();
    }
    const stroke = (ys: number[], color: string, width: number, dash: number[]) => {
      ctx.beginPath();
      xs.forEach((x, i) => (i === 0 ? ctx.moveTo(px(x), py(ys[i]!)) : ctx.lineTo(px(x), py(ys[i]!))));
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineJoin = 'round';
      ctx.setLineDash(dash);
      ctx.stroke();
      ctx.setLineDash([]);
    };
    if (showDens) stroke(de, col.density, 1.6, []);
    if (showAmp) {
      stroke(im, col.psiIm, 2.2, [6, 4]);
      stroke(re, col.psiRe, 2.6, []);
    }
    ctx.restore();

    // ⟨x⟩ marker and the Δx bar
    const mx = px(r.mean);
    ctx.save();
    ctx.strokeStyle = col.ink;
    ctx.fillStyle = col.ink;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(mx, box.y + 22);
    ctx.lineTo(mx, box.y + box.h);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(mx, box.y + box.h - 1);
    ctx.lineTo(mx - 6, box.y + box.h + 8);
    ctx.lineTo(mx + 6, box.y + box.h + 8);
    ctx.closePath();
    ctx.fill();
    const by = box.y + 11;
    const bx0 = Math.max(px(r.mean - r.dx), box.x + 1);
    const bx1 = Math.min(px(r.mean + r.dx), box.x + box.w - 1);
    ctx.strokeStyle = col.ink;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(bx0, by);
    ctx.lineTo(bx1, by);
    ctx.stroke();
    ctx.lineWidth = 2;
    for (const x of [px(r.mean - r.dx), px(r.mean + r.dx)]) {
      if (x < box.x || x > box.x + box.w) continue;
      ctx.beginPath();
      ctx.moveTo(x, by - 5);
      ctx.lineTo(x, by + 5);
      ctx.stroke();
    }
    ctx.restore();
    // the handles a and b: lines through the panel and a grip above it
    for (const h of ['a', 'b'] as const) {
      const x = h === 'a' ? xa : xb;
      ctx.save();
      ctx.strokeStyle = col.accent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x, box.y - 2);
      ctx.lineTo(x, box.y + box.h);
      ctx.stroke();
      const gy = box.y - 9;
      ctx.beginPath();
      ctx.arc(x, gy, active.current === h ? 9 : 8, 0, Math.PI * 2);
      ctx.fillStyle = col.accent;
      ctx.fill();
      if (active.current === h) {
        ctx.strokeStyle = col.ink;
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
      ctx.restore();
      label(ctx, col, h, x, gy + 0.5, { align: 'center', color: col.paper, size: 12, weight: 700 });
    }

    // drawn after the handles so that its backing hides their lines; right-aligned, clear of the interval
    label(ctx, col, `⟨x⟩ ± Δx = ${fmt(r.mean, 2)} ± ${fmt(r.dx, 2)}`, box.x + box.w - 3, by + 14, { align: 'right', size: 11, bg: true });

    // title row and legend (left; the figure's reset and full-screen buttons cover the top-right corner)
    label(ctx, col, 'ψ(x)', box.x, 13, { size: 13, weight: 700 });
    ctx.save();
    ctx.font = `11px ${col.fontUi}`;
    const items: { text: string; draw: (x: number, y: number) => void; w: number }[] = [];
    const add = (text: string, sample: (x: number, y: number) => void) => items.push({ text, draw: sample, w: ctx.measureText(text).width });
    if (showAmp) {
      add('Re ψ', (x, y) => {
        ctx.strokeStyle = col.psiRe;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + 18, y);
        ctx.stroke();
      });
      add('Im ψ', (x, y) => {
        ctx.strokeStyle = col.psiIm;
        ctx.lineWidth = 2.2;
        ctx.setLineDash([5, 3]);
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + 18, y);
        ctx.stroke();
        ctx.setLineDash([]);
      });
    }
    if (showDens)
      add('|ψ|²', (x, y) => {
        ctx.fillStyle = col.densityFill;
        ctx.fillRect(x, y - 5, 18, 10);
        ctx.strokeStyle = col.density;
        ctx.lineWidth = 1.4;
        ctx.strokeRect(x, y - 5, 18, 10);
      });
    add('[a, b]', (x, y) => {
      ctx.fillStyle = withAlpha(col.accent, 0.25);
      ctx.fillRect(x, y - 5, 18, 10);
      ctx.strokeStyle = col.accent;
      ctx.lineWidth = 1.6;
      ctx.strokeRect(x, y - 5, 18, 10);
    });
    const limit = view.w - 84;
    let lx = box.x + 46;
    let ly = 13;
    for (const it of items) {
      const need = 18 + 5 + it.w + 14;
      if (lx + need > limit && lx > box.x + 46) {
        lx = box.x;
        ly += 17;
      }
      it.draw(lx, ly);
      ctx.fillStyle = col.ink2;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.direction = 'ltr';
      ctx.fillText(it.text, lx + 23, ly);
      lx += need;
    }
    ctx.restore();
    label(ctx, col, 'x [L₀]', box.x + box.w, box.y + box.h - 8, { align: 'right', size: 11, color: col.ink2, weight: 500, bg: true });
  };

  const { canvasRef, invalidate } = useFigureCanvas(draw, { worldWidth: 2, worldHeight: 1, animate: false });
  useEffect(invalidate, [s, wide]);
  useEffect(() => {
    const stage = canvasRef.current?.parentElement;
    if (!stage) return;
    const measure = () => setWide(stage.getBoundingClientRect().width >= WIDE_MIN);
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(stage);
    return () => ro.disconnect();
  }, []);

  // ----- editing a and b
  const setHandle = (h: 'a' | 'b', v: number) => {
    const cur = sRef.current;
    const q = Math.round(v / AB.step) * AB.step;
    const [a, b] = h === 'a' ? clampInterval(q, cur.b, 'b') : clampInterval(cur.a, q, 'a');
    userSet({ ...cur, a, b });
  };
  const xOf = (e: PointerEvent) => {
    const rect = (e.currentTarget as HTMLCanvasElement).getBoundingClientRect();
    const g = geo.current;
    return -VIEW + ((e.clientX - rect.left - g.boxX) / g.boxW) * 2 * VIEW;
  };
  const onPointerDown = (e: PointerEvent) => {
    const x = xOf(e);
    const cur = sRef.current;
    const h = Math.abs(x - cur.a) <= Math.abs(x - cur.b) ? 'a' : 'b';
    drag.current = h;
    active.current = h;
    (e.currentTarget as HTMLCanvasElement).setPointerCapture?.(e.pointerId);
    setHandle(h, x);
    invalidate();
  };
  const onPointerMove = (e: PointerEvent) => {
    if (drag.current) setHandle(drag.current, xOf(e));
  };
  const onPointerUp = () => {
    drag.current = null;
  };
  const onKeyDown = (e: KeyboardEvent) => {
    const cur = sRef.current;
    if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      e.preventDefault();
      active.current = e.key === 'ArrowUp' ? 'b' : 'a';
      invalidate();
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault();
      const d = (e.key === 'ArrowRight' ? 1 : -1) * AB.step * (e.shiftKey ? 20 : 2);
      setHandle(active.current, cur[active.current] + d);
    }
  };

  // ----- read-outs
  const out = (name: string, lead: string, shown: string, value: number, extra: Record<string, string> = {}) => (
    <span data-readout={name} dir="ltr" {...extra}>
      <M>{lead}</M>{' '}
      <b class="q">
        <span data-value data-num={String(value)}>
          <M>{shown}</M>
        </span>
      </b>
    </span>
  );
  const fl = F_LABEL[s.f];
  const readout = (
    <>
      {out('prob', '∫ₐᵇ|ψ|² =', fmt(r.prob), r.prob, { 'data-normalised': String(s.normalise) })}
      {out('norm', '∫|ψ|² =', fmt(r.norm), r.norm)}
      {!s.normalise && out('nconst', '1/√N =', fmt(r.nconst), r.nconst)}
      {out('mean', '⟨x⟩ =', `${fmt(r.mean, 2)} L₀`, r.mean)}
      {out('dx', 'Δx =', `${fmt(r.dx, 2)} L₀`, r.dx)}
      {out('meanf', `${fl.text} =`, `${fmt(r.meanf, 2)} ${fl.unit}`, r.meanf, { 'data-f': s.f })}
    </>
  );

  const offered = (props.presets ?? PRESETS).filter(isPreset);
  const col2 = { display: 'grid', gridTemplateColumns: wide ? 'repeat(2, minmax(0, 1fr))' : 'minmax(0, 1fr)', gap: '8px 24px', width: '100%' } as const;

  return (
    <SimShell
      fig={props.id}
      label={`איור חי: פונקציית גל ψ(x) על חלון של ${iso('−8 … 8')} ביחידות ${iso('L₀')}: ${PRESET_LABEL[s.preset]}. הקטע ${iso(`[a, b] = [${fmt(s.a, 2)}, ${fmt(s.b, 2)}]`)} מוצלל, ${iso(`∫|ψ|² = ${fmt(r.prob)}`)} בתוכו. ${iso(`⟨x⟩ = ${fmt(r.mean, 2)}`)}, ${iso(`Δx = ${fmt(r.dx, 2)}`)}. במקלדת: חצים ימינה ושמאלה מזיזים את הקצה הנבחר, חץ למעלה בוחר את b וחץ למטה בוחר את a.`}
      canvasRef={canvasRef}
      aspect={wide ? 2.3 : 1.05}
      live={live}
      tasks={tasks}
      cursor="ew-resize"
      onKeyDown={onKeyDown}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onReset={() => {
        const f = fresh(props);
        sRef.current = f;
        setS(f);
        gate.reset();
        k0Anchor.current = f.k0;
        active.current = 'a';
        setLive('האיור אופס.');
      }}
      readout={readout}
      controls={
        <>
          {offered.length > 1 && (
            <div class="group" role="group" aria-label="הצורה">
              {offered.map((id) => (
                <Toggle key={id} label={<MathText text={PRESET_LABEL[id]} />} on={s.preset === id} onChange={() => s.preset !== id && userSet({ ...s, preset: id })} />
              ))}
            </div>
          )}
          <div class="group" role="group" aria-label="מה מציירים">
            {SHOWS.map((id) => (
              <Toggle key={id} label={<MathText text={SHOW_LABEL[id]} />} on={s.show === id} onChange={() => s.show !== id && userSet({ ...s, show: id })} />
            ))}
            <Toggle label="נרמול" on={s.normalise} onChange={(v) => userSet({ ...s, normalise: v })} />
          </div>
          <div class="group" role="group" aria-label="הערך המצופה">
            <span>ערך תצפית של</span>
            {FKINDS.map((id) => (
              <Toggle key={id} label={<MathText text={iso(id === 'x2' ? 'x²' : id === 'abs' ? '|x|' : 'x³')} />} on={s.f === id} onChange={() => s.f !== id && userSet({ ...s, f: id })} />
            ))}
          </div>
          <div style={col2}>
            <WideSlider
              label={`${iso('a')}: הקצה השמאלי של הקטע (${iso('L₀')})`}
              value={s.a}
              min={-VIEW}
              max={VIEW}
              step={AB.step}
              format={(v) => fmt(v, 2)}
              onChange={(v) => setHandle('a', v)}
            />
            <WideSlider
              label={`${iso('b')}: הקצה הימני של הקטע (${iso('L₀')})`}
              value={s.b}
              min={-VIEW}
              max={VIEW}
              step={AB.step}
              format={(v) => fmt(v, 2)}
              onChange={(v) => setHandle('b', v)}
            />
            <WideSlider
              label={`${iso('σ')}: הרוחב של ${iso('|ψ|²')} (${iso('L₀')})`}
              value={s.sigma}
              min={SIGMA.min}
              max={SIGMA.max}
              step={SIGMA.step}
              format={(v) => fmt(v, 2)}
              onChange={(v) => userSet({ ...s, sigma: v })}
            />
            <WideSlider
              label={`${iso('x₀')}: המרכז (${iso('L₀')})`}
              value={s.x0}
              min={X0.min}
              max={X0.max}
              step={X0.step}
              format={(v) => fmt(v, 1)}
              onChange={(v) => userSet({ ...s, x0: v })}
            />
            {s.preset === 'phase-twist' && (
              <WideSlider
                label={`${iso('k₀')}: מספר הגל של הפאזה (${iso('1/L₀')})`}
                value={s.k0}
                min={K0.min}
                max={K0.max}
                step={K0.step}
                format={(v) => fmt(v, 1)}
                onChange={(v) => userSet({ ...s, k0: v })}
              />
            )}
            {s.preset === 'two-bumps' && (
              <WideSlider
                label={`המרחק בין שתי הפסגות (${iso('L₀')})`}
                value={s.sep}
                min={SEP.min}
                max={SEP.max}
                step={SEP.step}
                format={(v) => fmt(v, 1)}
                onChange={(v) => userSet({ ...s, sep: v })}
              />
            )}
          </div>
          <p class="sim-note" style={{ margin: 0, fontSize: '0.85em' }}>
            <MathText text={`הצירים: ${iso('x')} ביחידות ${iso('L₀')}; ${iso('|ψ|²')} ביחידות ${iso('1/L₀')} כש-${iso('ψ')} מנורמלת. האינטגרלים מחושבים לפי נוסחה סגורה על כל הציר, לא רק בחלון.`} />
          </p>
        </>
      }
    />
  );
}
