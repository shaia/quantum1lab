/**
 * PacketTunnel: a Gaussian wave packet tunnelling through (or reflecting above) a rectangular potential barrier
 * V(x) = V₀ on [0, a] (lesson 6.3). Two stacked panels.
 * Top: V(x) (ink, thick), the mean energy ⟨H⟩ (dashed level), the classically forbidden barrier region hatched when
 * ⟨H⟩ < V₀, |Ψ(x, t)|² (line over a filled area) and, on request, Re Ψ (solid), standing on the zero line with markers
 * at x = 0 and x = a. Bottom: P_right(t) (solid), P_left(t) (dash-dot) and P_in(t) (dashed) drawn up to the current
 * time, together with a dotted classical-style reference line for the exact monochromatic plane-wave transmission
 * T(⟨H⟩) from src/physics/scatter.ts. The evolution is the split-operator propagator of src/physics/packet.ts run by
 * packettunnel-model.ts; neither the propagator nor the transfer matrix is re-implemented here. The time evolution is a
 * numerical computation ("חישוב מספרי") and does not prove the lesson's derivations.
 *
 * UNITS. ħ = m = 1 and an arbitrary length L₀: x, a, σ in L₀; p₀ in ħ/L₀; E, V₀ in ħ²/(mL₀²); t in mL₀²/ħ.
 * Absorbing layers at |x| > 13 prevent periodic wrap-around; the norm read-out flags absorption once norm < 0.9995.
 *
 * Use:   <Spread figure={PacketTunnel} figureProps={{ V0: 3, a: 1, p0: 2, tasks: ['tunnel-through'] }}>
 *        <Step fig="fig-6-3b" set={{ a: 2.2, t: 0 }}>
 *
 * PROPS (all optional; `id` is added by the Spread)
 *   V0       0.5 … 8.0, step 0.1, default 3.0                                              (step)
 *   a        0.2 … 3.0, step 0.1, default 1.0                                              (step)
 *   p0       0.8 … 3.5, step 0.1, default 2.0                                              (step)
 *   sigma    0.6 … 2.5, step 0.1, default 1.2                                              (step)
 *   x0       −9.0 … −3.0, step 0.5, default −6.0                                           (step)
 *   showRe   draw Re Ψ, default false                                                      (step)
 *   t        0 … tMax (multiple of 0.02), default 0                                        (step)
 *   playing  boolean, default false                                                        (step)
 *   tasks    task ids below
 * STEP KEYS  all the props marked (step). A step that changes a physical parameter resets t to 0 unless `t` is given.
 *   A step never ticks a task, and neither does the exact state the last step produced.
 * CONTROLS   "Re Ψ" toggle, sliders for V₀, a, p₀, σ, x₀, play/pause (▶ הפעלה / ⏸ עצירה, disabled in still mode),
 *   and time slider t; keys ← → move t (Shift ×10), space plays/pauses; ↺ "איפוס" returns to initial props. Changing a
 *   physical parameter starts a new run from t = 0.
 * READ-OUTS  data-readout = key, formatted text in [data-value] and raw number in [data-num]:
 *   t, E (⟨H⟩), Eratio (⟨H⟩/V₀), Pleft, Pin, Pright, Tmono (exact T(⟨H⟩)), norm (data-absorbed="true" if < 0.9995).
 * TASKS (ticked only by the learner's own action; never by a step; see PacketTunnelGate in packettunnel-model.ts)
 *   tunnel-through         change a, V₀ or p₀ with ⟨H⟩ < V₀ and reach t ≥ tCollide with P_right > 0.02
 *   suppress-tunnel        increase a or V₀ above baseline with ⟨H⟩ < V₀ and reach t ≥ tCollide with P_right < 0.005
 *   above-barrier-reflect  increase p₀ or decrease V₀ so ⟨H⟩ > V₀ and reach t ≥ tCollide with P_left > 0.02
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
import { sci } from './core/format';
import { M, MathText } from './core/MathText';
import SimShell, { Toggle, WideSlider, type TaskDef } from './core/SimShell';
import {
  DEFAULTS,
  DT,
  PacketTunnelGate,
  RANGES,
  Run,
  SAMPLE_DT,
  STEPS_PER_FRAME,
  VIEW,
  decimal,
  fixed,
  indexOfT,
  normState,
  physKey,
  taskHolds,
  type State,
  type TaskFacts,
} from './packettunnel-model';

const FRAME_BUDGET_MS = 8;
const PLAY_SECONDS = 9;

const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const ltr = iso;

export interface PacketTunnelProps {
  id: string;
  V0?: number;
  a?: number;
  p0?: number;
  sigma?: number;
  x0?: number;
  showRe?: boolean;
  t?: number;
  playing?: boolean;
  tasks?: string[];
}

const PARAM_KEYS = ['V0', 'a', 'p0', 'sigma', 'x0'] as const;

function fresh(props: PacketTunnelProps): State {
  const s: State = {
    ...DEFAULTS,
    showRe: props.showRe === true,
    t: num(props.t) ? props.t : 0,
    playing: props.playing === true,
  };
  for (const k of PARAM_KEYS) if (num(props[k])) s[k] = props[k] as number;
  return normState(s);
}

function applyStep(prev: State, st: StepState): State {
  const next: State = { ...prev };
  for (const k of PARAM_KEYS) if (num(st[k])) next[k] = st[k] as number;
  if (typeof st.showRe === 'boolean') next.showRe = st.showRe;
  const changed = physKey(next) !== physKey(prev);
  if (changed) next.t = 0;
  if (num(st.t)) next.t = st.t;
  if (typeof st.playing === 'boolean') next.playing = st.playing;
  return normState(next);
}

function formatProb(v: number): string {
  if (!Number.isFinite(v)) return '—';
  if (v > 0 && v < 0.001) return sci(v, 2);
  return fixed(v, 3);
}

// ----------------------------------------------------------------------------------------------- drawing

interface Geo {
  top: Plot;
  bot: Plot;
}

interface Scales {
  vLo: number;
  vHi: number;
  peak0: number;
}

function scalesOf(run: Run, s: State): Scales {
  const vHi = Math.max(s.V0, run.energy0, 1.5) * 1.25;
  const vLo = s.showRe ? -0.36 * vHi : -0.07 * vHi;
  const snap0 = run.snapshot(0);
  let peak0 = 0;
  for (let j = 0; j < snap0.re.length; j++) peak0 = Math.max(peak0, snap0.re[j]! ** 2 + snap0.im[j]! ** 2);
  return { vLo, vHi, peak0: peak0 || 1 };
}

function geometry(view: View, sc: Scales, tMax: number): Geo {
  const narrow = view.w < 420;
  const l = narrow ? 42 : 54;
  const r = 14;
  const top = 18;
  const bottomPad = 30;
  const gap = 46;
  const wBox = view.w - l - r;
  const avail = view.h - top - bottomPad - gap;
  const hTop = Math.round(avail * 0.54);
  const fmt1 = (v: number) => decimal(v, 1);
  const fmtP = (v: number) => decimal(v, 2);
  const topBox: Box = { x: l, y: top, w: wBox, h: hTop };
  const botBox: Box = { x: l, y: top + hTop + gap, w: wBox, h: avail - hTop };
  const xticks = niceTicks(VIEW[0], VIEW[1], narrow ? 4 : 7);
  const tticks = niceTicks(0, tMax, narrow ? 4 : 6);
  const vticks = niceTicks(0, sc.vHi, 4);
  return {
    top: makePlot(topBox, { min: VIEW[0], max: VIEW[1], ticks: xticks, format: fmt1 }, { min: sc.vLo, max: sc.vHi, ticks: vticks, format: fmt1 }),
    bot: makePlot(botBox, { min: 0, max: tMax, ticks: tticks, format: fmt1 }, { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], format: fmtP }),
  };
}

function lab(
  ctx: CanvasRenderingContext2D,
  c: Palette,
  text: string,
  x: number,
  y: number,
  o: { align?: CanvasTextAlign; color?: string; size?: number; base?: CanvasTextBaseline; weight?: number; dir?: CanvasDirection; plate?: boolean } = {},
) {
  ctx.save();
  ctx.font = `${o.weight ?? 600} ${o.size ?? 12}px ${c.fontUi}`;
  ctx.direction = o.dir ?? 'ltr';
  ctx.textAlign = o.align ?? 'left';
  ctx.textBaseline = o.base ?? 'alphabetic';
  if (o.plate) {
    const w = ctx.measureText(text).width;
    const h = (o.size ?? 12) + 4;
    const bx = o.align === 'right' ? x - w - 3 : o.align === 'center' ? x - w / 2 - 3 : x - 3;
    const by = o.base === 'top' ? y - 2 : o.base === 'middle' ? y - h / 2 : y - h + 3;
    ctx.fillStyle = withAlpha(c.paper, 0.86);
    ctx.fillRect(bx, by, w + 6, h);
  }
  ctx.fillStyle = o.color ?? c.ink;
  ctx.fillText(text, x, y);
  ctx.restore();
}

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

function clipTo(ctx: CanvasRenderingContext2D, box: Box) {
  ctx.beginPath();
  ctx.rect(box.x, box.y - 2, box.w, box.h + 4);
  ctx.clip();
}

interface Frame {
  run: Run;
  idx: number;
  s: State;
  scales: Scales;
}

function drawTop(ctx: CanvasRenderingContext2D, col: Palette, plot: Plot, f: Frame, grid: Palette) {
  const { box, px, py } = plot;
  const { run, idx, s } = f;
  drawAxes(ctx, plot, grid);
  // keep the top-right corner clear for SimShell's ↺ / ⛶ buttons
  lab(ctx, col, 'V, ⟨H⟩  [ħ²/mL₀²]', box.x, box.y - 6, { color: col.ink2, size: 11 });
  lab(ctx, col, 'x  [L₀]', box.x + box.w, box.y + box.h + 28, { align: 'right', color: col.ink2, size: 11 });

  const e0 = run.energy0;
  const zero = py(0);
  const x0Px = px(0);
  const xaPx = px(s.a);

  ctx.save();
  clipTo(ctx, box);

  // classically forbidden region inside the barrier when ⟨H⟩ < V₀
  if (e0 < s.V0) {
    const yTop = py(s.V0);
    const yBot = py(e0);
    hatchRect(ctx, x0Px, yTop, xaPx - x0Px, yBot - yTop, col.forbidden);
  }

  // barrier edge markers at x = 0 and x = a
  ctx.strokeStyle = withAlpha(col.ink3, 0.55);
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(x0Px, py(s.V0));
  ctx.lineTo(x0Px, box.y + box.h);
  ctx.moveTo(xaPx, py(s.V0));
  ctx.lineTo(xaPx, box.y + box.h);
  ctx.stroke();
  ctx.setLineDash([]);

  // mean energy level ⟨H⟩
  ctx.strokeStyle = withAlpha(col.level, 0.9);
  ctx.lineWidth = 1.6;
  ctx.setLineDash([7, 5]);
  ctx.beginPath();
  ctx.moveTo(box.x, py(e0));
  ctx.lineTo(box.x + box.w, py(e0));
  ctx.stroke();
  ctx.setLineDash([]);

  // rectangular potential barrier V(x)
  ctx.strokeStyle = col.curve;
  ctx.lineWidth = 2.8;
  ctx.lineJoin = 'miter';
  ctx.beginPath();
  ctx.moveTo(px(VIEW[0]), zero);
  ctx.lineTo(x0Px, zero);
  ctx.lineTo(x0Px, py(s.V0));
  ctx.lineTo(xaPx, py(s.V0));
  ctx.lineTo(xaPx, zero);
  ctx.lineTo(px(VIEW[1]), zero);
  ctx.stroke();

  // wave packet |Ψ(x, t)|² (and optional Re Ψ) on the zero line in free scale
  const aDen = (zero - box.y) * 0.62;
  const aRe = Math.min((box.y + box.h - zero) * 0.85, (zero - box.y) * 0.34);
  const snap = run.snapshot(idx);
  const xs = run.grid.x;
  const i0 = Math.max(0, Math.floor((VIEW[0] - run.grid.xmin) / run.grid.dx) - 1);
  const i1 = Math.min(run.grid.n - 1, Math.ceil((VIEW[1] - run.grid.xmin) / run.grid.dx) + 1);
  const sDen = aDen / f.scales.peak0;
  const sRe = aRe / Math.sqrt(f.scales.peak0);

  ctx.beginPath();
  ctx.moveTo(px(xs[i0]!), zero);
  for (let j = i0; j <= i1; j++) ctx.lineTo(px(xs[j]!), zero - sDen * (snap.re[j]! ** 2 + snap.im[j]! ** 2));
  ctx.lineTo(px(xs[i1]!), zero);
  ctx.closePath();
  ctx.fillStyle = col.densityFill;
  ctx.fill();

  ctx.beginPath();
  for (let j = i0; j <= i1; j++) {
    const y = zero - sDen * (snap.re[j]! ** 2 + snap.im[j]! ** 2);
    if (j === i0) ctx.moveTo(px(xs[j]!), y);
    else ctx.lineTo(px(xs[j]!), y);
  }
  ctx.strokeStyle = col.density;
  ctx.lineWidth = 2;
  ctx.stroke();

  if (s.showRe) {
    ctx.strokeStyle = withAlpha(col.ink3, 0.7);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(box.x, zero);
    ctx.lineTo(box.x + box.w, zero);
    ctx.stroke();

    ctx.beginPath();
    for (let j = i0; j <= i1; j++) {
      const y = zero - sRe * snap.re[j]!;
      if (j === i0) ctx.moveTo(px(xs[j]!), y);
      else ctx.lineTo(px(xs[j]!), y);
    }
    ctx.strokeStyle = col.psiRe;
    ctx.lineWidth = 1.8;
    ctx.stroke();
  }

  // concise markers for x = 0 and x = a near the barrier top
  const barLabelY = Math.max(box.y + 13, py(s.V0) - 5);
  if (xaPx - x0Px >= 18) {
    lab(ctx, col, '0', x0Px - 3, barLabelY, { align: 'right', color: col.ink2, size: 10, plate: true });
    lab(ctx, col, 'a', xaPx + 3, barLabelY, { align: 'left', color: col.ink2, size: 10, plate: true });
  } else {
    lab(ctx, col, '[0, a]', (x0Px + xaPx) / 2, barLabelY, { align: 'center', color: col.ink2, size: 10, plate: true });
  }

  ctx.restore();
}

function drawBottom(ctx: CanvasRenderingContext2D, col: Palette, plot: Plot, f: Frame, grid: Palette) {
  const { box, px, py } = plot;
  const { run, idx } = f;
  const ser = run.series();
  drawAxes(ctx, plot, grid);
  lab(ctx, col, 'P(t)', box.x, box.y - 6, { color: col.ink2, size: 11 });
  lab(ctx, col, 't  [mL₀²/ħ]', box.x + box.w, box.y + box.h + 28, { align: 'right', color: col.ink2, size: 11 });

  ctx.save();
  clipTo(ctx, box);

  // monochromatic plane-wave reference T(⟨H⟩), dotted
  const yMono = py(run.Tmono);
  ctx.strokeStyle = col.classical;
  ctx.lineWidth = 2.2;
  ctx.setLineDash([2, 5]);
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(box.x, yMono);
  ctx.lineTo(box.x + box.w, yMono);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.lineCap = 'butt';

  const monoAbove = run.Tmono < 0.84;
  lab(ctx, col, 'T(⟨H⟩)', box.x + 6, monoAbove ? yMono - 5 : yMono + 13, {
    align: 'left',
    dir: 'ltr',
    color: col.classical,
    size: 10.5,
    plate: true,
  });

  // P_left(t): dash-dot psiIm
  ctx.strokeStyle = col.psiIm;
  ctx.lineWidth = 2.1;
  ctx.setLineDash([8, 4, 2, 4]);
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 0; i <= idx; i++) (i === 0 ? ctx.moveTo : ctx.lineTo).call(ctx, px(i * SAMPLE_DT), py(ser.Pleft[i]!));
  ctx.stroke();

  // P_in(t): dashed density
  ctx.strokeStyle = col.density;
  ctx.lineWidth = 2.0;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  for (let i = 0; i <= idx; i++) (i === 0 ? ctx.moveTo : ctx.lineTo).call(ctx, px(i * SAMPLE_DT), py(ser.Pin[i]!));
  ctx.stroke();

  // P_right(t): solid psiRe
  ctx.strokeStyle = col.psiRe;
  ctx.lineWidth = 2.6;
  ctx.setLineDash([]);
  ctx.beginPath();
  for (let i = 0; i <= idx; i++) (i === 0 ? ctx.moveTo : ctx.lineTo).call(ctx, px(i * SAMPLE_DT), py(ser.Pright[i]!));
  ctx.stroke();

  // present-time vertical cursor and markers
  const X = px(idx * SAMPLE_DT);
  ctx.strokeStyle = withAlpha(col.ink2, 0.55);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(X, box.y);
  ctx.lineTo(X, box.y + box.h);
  ctx.stroke();

  const dotAt = (yVal: number, fill: string) => {
    ctx.beginPath();
    ctx.arc(X, py(yVal), 4, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = col.ink;
    ctx.lineWidth = 1.2;
    ctx.stroke();
  };
  dotAt(ser.Pleft[idx]!, col.psiIm);
  dotAt(ser.Pin[idx]!, col.density);
  dotAt(ser.Pright[idx]!, col.psiRe);

  ctx.restore();
}

// ----------------------------------------------------------------------------------------------- hooks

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

export default function PacketTunnel(props: PacketTunnelProps) {
  const [s, setS] = useState<State>(() => fresh(props));
  const [, setTick] = useState(0);
  const [live, setLive] = useState('');
  const learnerActed = useRef(false);
  const prevFacts = useRef<TaskFacts | null>(null);
  const gate = useRef<PacketTunnelGate | null>(null);
  if (!gate.current) {
    gate.current = new PacketTunnelGate();
    gate.current.step(s);
  }
  const narrow = useNarrow();
  const motion = useMotion();

  const key = physKey(s);
  const run = useMemo(() => new Run(s), [key]);
  const runRef = useRef(run);
  runRef.current = run;
  const target = indexOfT(s.t, run.tMax);
  const reached = run.ensure(target, FRAME_BUDGET_MS);
  const idx = Math.min(target, reached);
  useEffect(() => {
    if (runRef.current.reached >= target) return;
    const raf = requestAnimationFrame(() => setTick((n) => n + 1));
    return () => cancelAnimationFrame(raf);
  });

  const sm = run.sample(idx);
  const tasks: TaskDef[] = (props.tasks ?? []).map((id) => ({ id, label: <MathText text={TASK_LABEL[id] ?? id} /> }));

  const userSet = (next: State) => {
    learnerActed.current = true;
    const n = normState(next);
    gate.current!.learner(s, n);
    setS(n);
  };
  const userParam = (patch: Partial<State>) => userSet({ ...s, ...patch, t: 0 });

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        setS((prev) => {
          const next = applyStep(prev, st);
          gate.current!.step(next);
          learnerActed.current = false;
          return next;
        });
      }),
    [props.id],
  );

  // time runs over the axis in PLAY_SECONDS and loops; at most STEPS_PER_FRAME engine steps per frame
  useEffect(() => {
    if (!s.playing || !motion) return;
    let raf = 0;
    let last = performance.now();
    let visible = true;
    const el = canvasRef.current?.closest('.sim') ?? canvasRef.current;
    const io = el ? new IntersectionObserver((es) => (visible = es.some((e) => e.isIntersecting))) : null;
    if (el && io) io.observe(el);
    const tick = (now: number) => {
      raf = requestAnimationFrame(tick);
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      if (!visible) return;
      setS((prev) => {
        // a frame queued before the pause click must not move t after it
        if (!prev.playing) return prev;
        const r = runRef.current;
        if (r.reached < indexOfT(prev.t, r.tMax) - 2) return prev;
        let t = prev.t + Math.min((dt * r.tMax) / PLAY_SECONDS, STEPS_PER_FRAME * DT);
        if (t > r.tMax) t -= r.tMax;
        return { ...prev, t };
      });
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      io?.disconnect();
    };
  }, [s.playing, motion]);

  const facts: TaskFacts = {
    V0: s.V0,
    a: s.a,
    p0: s.p0,
    E: run.energy0,
    t: sm.t,
    tCollide: run.tCollide,
    Pleft: sm.Pleft,
    Pright: sm.Pright,
    base: gate.current.baseline(),
  };

  useEffect(() => {
    const prev = prevFacts.current;
    prevFacts.current = facts;
    if (!prev || !learnerActed.current || !props.tasks?.length) return;
    for (const id of props.tasks) {
      if (gate.current!.allows(id, s) && taskHolds(id, facts) && !taskHolds(id, prev)) markTask(`${props.id}:${id}`);
    }
  });

  useEffect(() => {
    const id = setTimeout(() => {
      setLive(
        `מחסום מלבני בגובה ${decimal(s.V0, 1)} וברוחב ${decimal(s.a, 1)}. זמן ${decimal(sm.t, 2)}, אנרגיה ממוצעת ${decimal(run.energy0, 2)}, הסתברות מעבר ${fixed(sm.Pright, 3)}, הסתברות החזרה ${fixed(sm.Pleft, 3)}.`,
      );
    }, 300);
    return () => clearTimeout(id);
  }, [idx, s.V0, s.a, s.p0, s.sigma, s.x0]);

  // ----- drawing
  const scales = useMemo(() => scalesOf(run, s), [run, s.showRe]);
  const draw = ({ ctx, view, palette: col }: FrameInfo) => {
    const geo = geometry(view, scales, run.tMax);
    const grid = { ...col, rule: withAlpha(col.ink3, 0.18) };
    const frame: Frame = { run, idx, s, scales };
    drawTop(ctx, col, geo.top, frame, grid);
    drawBottom(ctx, col, geo.bot, frame, grid);
  };
  const { canvasRef, invalidate } = useFigureCanvas(draw, { worldWidth: 1.6, worldHeight: 1, animate: false });
  useEffect(invalidate, [s, narrow, idx, run]);

  const onKeyDown = (e: KeyboardEvent) => {
    const k = e.shiftKey ? 10 : 1;
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      userSet({ ...s, t: s.t + (e.key === 'ArrowRight' ? 1 : -1) * k * SAMPLE_DT });
    } else if (e.key === ' ') {
      e.preventDefault();
      if (motion) userSet({ ...s, playing: !s.playing });
    }
  };

  // ----- read-outs
  const ro = (name: string, lead: string, text: string, value?: number | null, extra: Record<string, string> = {}, tail?: ComponentChildren) => {
    const val = (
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
    );
    return (
      <span data-readout={name} {...extra}>
        {lead ? (
          <bdi dir="ltr" style={{ whiteSpace: 'nowrap' }}>
            {lead} {val}
          </bdi>
        ) : (
          val
        )}
        {tail}
      </span>
    );
  };

  const eRatio = s.V0 > 0 ? run.energy0 / s.V0 : Infinity;
  const absorbed = sm.norm < 0.9995;
  const readout = (
    <>
      {ro('t', '', `t = ${decimal(sm.t, 2)}`, sm.t)}
      {ro('E', '⟨H⟩ =', decimal(run.energy0, 3), run.energy0)}
      {ro('Eratio', '⟨H⟩/V₀ =', decimal(eRatio, 3), eRatio)}
      {ro('Pleft', 'P_left =', fixed(sm.Pleft, 3), sm.Pleft)}
      {ro('Pin', 'P_in =', fixed(sm.Pin, 3), sm.Pin)}
      {ro('Pright', 'P_right =', fixed(sm.Pright, 3), sm.Pright)}
      {ro('Tmono', 'T(⟨H⟩) =', formatProb(run.Tmono), run.Tmono)}
      {ro('norm', '∫|Ψ|² =', fixed(sm.norm, 3), sm.norm, { 'data-absorbed': String(absorbed) }, absorbed ? <> (החבילה הגיעה לקצה החלון)</> : undefined)}
      <span data-readout="units" style={{ flexBasis: '100%', fontSize: '0.82rem', color: 'var(--ink-2)' }}>
        חישוב מספרי, ב-<M>ħ = m = 1</M>: <M>x, a, σ</M> ב-<M>L₀</M>, <M>p₀</M> ב-<M>ħ/L₀</M>, <M>E, V₀</M> ב-<M>ħ²/(mL₀²)</M>, <M>t</M> ב-<M>mL₀²/ħ</M>.
      </span>
    </>
  );

  // ----- legend and controls
  const swatch = (children: ComponentChildren) => (
    <svg width="28" height="12" viewBox="0 0 28 12" aria-hidden="true" style={{ flex: 'none' }}>
      {children}
    </svg>
  );
  const legendItem = (k: string, sw: ComponentChildren, text: ComponentChildren) => (
    <li key={k} style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
      {swatch(sw)}
      <span>{text}</span>
    </li>
  );
  const legend = (
    <ul
      aria-label="מקרא"
      style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 16px', margin: 0, padding: 0, listStyle: 'none', fontSize: '0.82rem', color: 'var(--ink-2)', width: '100%' }}
    >
      {legendItem('v', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--curve)', strokeWidth: 3 }} />, <>פוטנציאל <M>V(x)</M></>)}
      {legendItem('e', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--level)', strokeWidth: 2, strokeDasharray: '6 4' }} />, <>אנרגיה ממוצעת <M>⟨H⟩</M></>)}
      {run.energy0 < s.V0 &&
        legendItem(
          'forb',
          <>
            <rect x="1" y="1" width="26" height="10" style={{ fill: 'none', stroke: 'var(--forbidden)', strokeWidth: 1 }} />
            <path d="M1 11 L11 1 M7 11 L17 1 M13 11 L23 1 M19 11 L27 3" style={{ stroke: 'var(--forbidden)', strokeWidth: 1.2 }} />
          </>,
          'אזור אסור קלאסית',
        )}
      {legendItem(
        'd',
        <>
          <rect x="1" y="2" width="26" height="9" style={{ fill: 'var(--density-fill)' }} />
          <line x1="1" y1="2" x2="27" y2="2" style={{ stroke: 'var(--density)', strokeWidth: 2 }} />
        </>,
        <><M>|Ψ(x, t)|²</M> (קנה מידה חופשי)</>,
      )}
      {s.showRe && legendItem('re', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--psi-re)', strokeWidth: 2.2 }} />, <M>Re Ψ</M>)}
      {legendItem('pr', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--psi-re)', strokeWidth: 2.6 }} />, <><M>P_right</M> (מעבר)</>)}
      {legendItem('pl', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--psi-im)', strokeWidth: 2.2, strokeDasharray: '7 3 2 3' }} />, <><M>P_left</M> (החזרה)</>)}
      {legendItem('pi', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--density)', strokeWidth: 2, strokeDasharray: '5 3' }} />, <><M>P_in</M> (במחסום)</>)}
      {legendItem('tm', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--classical)', strokeWidth: 2.2, strokeDasharray: '2 4', strokeLinecap: 'round' }} />, <>גל מישורי <M>T(⟨H⟩)</M></>)}
    </ul>
  );

  const controls = (
    <>
      {legend}
      <div class="group" role="group" aria-label="תצוגת הגל">
        <Toggle label={<bdi dir="ltr">Re Ψ</bdi>} on={s.showRe} onChange={(v) => userSet({ ...s, showRe: v })} />
      </div>
      <WideSlider label="V₀: גובה המחסום" value={s.V0} min={RANGES.V0[0]} max={RANGES.V0[1]} step={0.1} format={(v) => decimal(v, 1)} onChange={(v) => userParam({ V0: v })} />
      <WideSlider label="a: רוחב המחסום" value={s.a} min={RANGES.a[0]} max={RANGES.a[1]} step={0.1} format={(v) => decimal(v, 1)} onChange={(v) => userParam({ a: v })} />
      <WideSlider label="p₀: התנע ההתחלתי" value={s.p0} min={RANGES.p0[0]} max={RANGES.p0[1]} step={0.1} format={(v) => decimal(v, 1)} onChange={(v) => userParam({ p0: v })} />
      <WideSlider label="σ: רוחב החבילה (Δx בזמן 0)" value={s.sigma} min={RANGES.sigma[0]} max={RANGES.sigma[1]} step={0.1} format={(v) => decimal(v, 1)} onChange={(v) => userParam({ sigma: v })} />
      <WideSlider label="x₀: המקום ההתחלתי" value={s.x0} min={RANGES.x0[0]} max={RANGES.x0[1]} step={0.5} format={(v) => decimal(v, 1)} onChange={(v) => userParam({ x0: v })} />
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
      </div>
      <WideSlider
        label="t: הזמן"
        value={Math.round(s.t / SAMPLE_DT) * SAMPLE_DT}
        min={0}
        max={run.tMax}
        step={SAMPLE_DT}
        format={(v) => decimal(v, 2)}
        onChange={(v) => userSet({ ...s, t: v, playing: false })}
      />
    </>
  );

  return (
    <SimShell
      fig={props.id}
      label={`איור חי: מנהור של חבילת גלים מבעד למחסום פוטנציאל מלבני בגובה ${decimal(s.V0, 1)} וברוחב ${decimal(s.a, 1)}. למעלה הפוטנציאל, האנרגיה הממוצעת וצפיפות ההסתברות של החבילה; למטה ההסתברויות מימין, משמאל ובתוך המחסום כפונקציה של הזמן, מול מקדם המעבר של גל מישורי. זמן ${decimal(sm.t, 2)}, הסתברות מעבר ${fixed(sm.Pright, 3)}. במקלדת: חצים ימינה ושמאלה מזיזים את הזמן, רווח מפעיל.`}
      canvasRef={canvasRef}
      aspect={narrow ? 0.8 : 1.15}
      live={live}
      tasks={tasks}
      onKeyDown={onKeyDown}
      onReset={() => {
        const f = fresh(props);
        gate.current!.reset();
        gate.current!.step(f);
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
  'tunnel-through': `שנו את ${ltr('a')}, את ${ltr('V₀')} או את ${ltr('p₀')} כך ש-${ltr('⟨H⟩ < V₀')}, והריצו את הזמן מעבר להתנגשות עד ש-${ltr('P_right > 0.02')}.`,
  'suppress-tunnel': `הגדילו את ${ltr('a')} או את ${ltr('V₀')} (עם ${ltr('⟨H⟩ < V₀')}), והריצו את הזמן מעבר להתנגשות עד שהמעבר נבלם (${ltr('P_right < 0.005')}).`,
  'above-barrier-reflect': `הגדילו את ${ltr('p₀')} או הקטינו את ${ltr('V₀')} כך ש-${ltr('⟨H⟩ > V₀')}, והריצו את הזמן מעבר להתנגשות וצפו בהחזרה חלקית (${ltr('P_left > 0.02')}).`,
};
