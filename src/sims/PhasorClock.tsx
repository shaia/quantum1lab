/**
 * PhasorClock: the time evolution of a state in the energy basis (lesson 3.4). Top: one phasor dial per level (2 or 3),
 * each showing the coefficient c_k e^{−iE_k t}; the dial turns CLOCKWISE for E_k > 0 (the sign of e^{−iEt} is drawn: a
 * curved arrow with its head clockwise beside the dial, reversed for E < 0, and a faint dashed arrow at the t = 0 position).
 * Middle: the bars |c_k|² (they never move). Bottom: ⟨A⟩(t) for the chosen Hermitian A, with a cursor at the current t.
 * Every number comes from phasorclock-model.ts (ħ = 1, src/physics `expectation`); the figure re-implements none of it.
 *
 * UNITS. ħ = 1: energies in an arbitrary ε, times in ħ/ε. The time axis spans 2.5 periods 2π/(E₂−E₁). The phasors turn at
 * E_k + globalShift; ⟨A⟩, |c_k|², the relative phase and the period do not depend on the shift.
 *
 * Use:   <Spread figure={PhasorClock} figureProps={{ levels: 2, E: [1, 3], c: [[1, 0], [1, 0]], observable: 'offdiag', tasks: ['beat-period'] }}>
 *        <Step fig="fig-3-4a" set={{ globalShift: 2, playing: true }}>
 *
 * PROPS (all optional; `id` is added by the Spread)
 *   levels       2 | 3                                                                                                  (step)
 *   E            [E₁, E₂, E₃] in ε, ascending with a gap ≥ 0.25 (the figure pushes the higher ones up); default [1, 3, 5] (step)
 *   c            [[re, im], …] of the levels; the figure normalises them; default [[1,0],[1,0],[0,0]]                  (step)
 *   observable   'diag' (diagonal in the energy basis: ⟨A⟩ constant) | 'offdiag' (σₓ on levels 1,2) | 'offdiag-y' (σ_y)  (step)
 *   t, playing   the time in ħ/ε (0 … 2.5 periods) and whether it runs                                                  (step)
 *   globalShift  a constant added to every energy (−5 … 5)                                                              (step)
 *   observables  the observable chips offered (default all)
 *   tasks        task ids below
 * STEP KEYS  levels, E, c, observable, t, playing, globalShift. A step never ticks a task, and neither does the exact state
 *   the last step produced.
 * CONTROLS   chips for the number of levels, the observable and a starting state; sliders for E₁ … E₃, for the weight and
 *   phase of every coefficient, for globalShift and for t (← → on the canvas, Shift ×10); ▶ / ⏸ "הפעלה" / "עצירה"
 *   (disabled in still mode; Space on the canvas); reset ↺ "איפוס" returns to the props.
 * READ-OUTS  data-readout = key, the number in [data-value] with its raw value in [data-num]:
 *   t        the time (ħ/ε)
 *   probs    |c_k|² of every level, listed; data-num is their sum, data-probs the comma-separated list (constant in time)
 *   expect   ⟨A⟩(t)
 *   period   2πħ/(E₂−E₁), the period of ⟨A⟩ for an off-diagonal observable
 *   relPhase the phase of c₂/c₁ at time t, in (−π, π] (0 when a coefficient is zero; data-defined "false" then)
 *   norm     Σ|c_k|², stays 1.000
 * TASKS (ticked only by the learner's own action; never by a step)
 *   stationary       a state in a single level, off-diagonal observable: ⟨A⟩ flat
 *   beat-period      t within 2% of the period 2π/(E₂−E₁), a real superposition of levels 1 and 2, off-diagonal observable
 *   shift-invariant  |globalShift| ≥ 1 at t ≥ 0.5 (⟨A⟩(t) is the same curve as without it)
 */

import { useEffect, useRef, useState } from 'preact/hooks';
import { Fragment } from 'preact';
import type { ComponentChildren } from 'preact';
import { markTask } from '~/progress/store';
import { motionAllowed } from '~/progress/settings';
import { subscribeSteps, type StepState } from '~/ui/steps';
import { useFigureCanvas, type FrameInfo, type Palette } from './core/canvas';
import { arrow, withAlpha } from './core/ink';
import { drawAxes, makePlot, niceTicks, type Box } from './core/plot';
import { drawPhasor, formatPhase } from './core/phasor';
import { iso } from './core/iso';
import { M, MathText } from './core/MathText';
import SimShell, { Toggle, WideSlider, type TaskDef } from './core/SimShell';
import { decimal, fixed } from './wellexplorer-model';
import {
  DEFAULT_E,
  E_MAX,
  E_MIN,
  OBSERVABLE_IDS,
  OBSERVABLE_LABEL,
  SHIFT_RANGE,
  amplitudesAt,
  effectiveEnergies,
  expectAt,
  factsOf,
  normAt,
  normalised,
  normalizeEnergies,
  periodOf,
  probabilities,
  relPhaseAt,
  tMaxOf,
  taskHolds,
  type Amp,
  type ClockParams,
  type LevelCount,
  type ObservableId,
} from './phasorclock-model';

const T_POS_MAX = 300;
const LOOP_SECONDS = 6;
const SUB = '₀₁₂₃₄₅₆₇₈₉';
const sub = (n: number) => String(n).replace(/\d/g, (d) => SUB[Number(d)]!);
const ltr = iso;

const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const isObservable = (v: unknown): v is ObservableId => typeof v === 'string' && (OBSERVABLE_IDS as string[]).includes(v);
const isLevels = (v: unknown): v is LevelCount => v === 2 || v === 3;
function isAmps(v: unknown): v is number[][] {
  return Array.isArray(v) && v.length >= 1 && v.every((c) => Array.isArray(c) && c.length >= 2 && num(c[0]) && num(c[1]));
}

/** a coefficient as weight m ≥ 0 and phase φ, so a slider can change one without losing the other */
interface Polar {
  m: number;
  phi: number;
}

interface State {
  levels: LevelCount;
  E: number[];
  amps: Polar[];
  observable: ObservableId;
  t: number;
  playing: boolean;
  globalShift: number;
}

export interface PhasorClockProps {
  id: string;
  levels?: number;
  E?: number[];
  c?: number[][];
  observable?: string;
  observables?: string[];
  t?: number;
  playing?: boolean;
  globalShift?: number;
  tasks?: string[];
}

const toPolar = (c: number[][]): Polar[] =>
  [0, 1, 2].map((k) => (c[k] ? { m: Math.hypot(c[k]![0]!, c[k]![1]!), phi: Math.atan2(c[k]![1]!, c[k]![0]!) } : { m: 0, phi: 0 }));
const toAmps = (a: Polar[]): Amp[] => a.map((p) => [p.m * Math.cos(p.phi), p.m * Math.sin(p.phi)] as Amp);

const paramsOf = (s: State): ClockParams => ({ levels: s.levels, E: s.E, c: toAmps(s.amps), globalShift: s.globalShift });

const tMaxOfState = (s: State) => tMaxOf(periodOf(s.E));

/** every field in its range; the weights are relative and scaled into [0, 1] (the drawn state is normalised anyway) */
function norm(s: State): State {
  const E = normalizeEnergies(s.E);
  const top = Math.max(1, ...s.amps.map((a) => a.m));
  return {
    ...s,
    E,
    amps: s.amps.map((a) => ({ m: clamp(a.m / top, 0, 1), phi: a.phi })),
    globalShift: clamp(s.globalShift, SHIFT_RANGE[0], SHIFT_RANGE[1]),
    t: clamp(s.t, 0, tMaxOf(periodOf(E))),
  };
}

function fresh(props: PhasorClockProps): State {
  const levels: LevelCount = isLevels(props.levels) ? props.levels : 2;
  return norm({
    levels,
    E: normalizeEnergies(Array.isArray(props.E) ? props.E : DEFAULT_E),
    amps: toPolar(isAmps(props.c) ? props.c : [[1, 0], [1, 0], [0, 0]]),
    observable: isObservable(props.observable) ? props.observable : 'offdiag',
    t: num(props.t) ? props.t : 0,
    playing: props.playing === true,
    globalShift: num(props.globalShift) ? props.globalShift : 0,
  });
}

function applyStep(prev: State, st: StepState): State {
  const next = { ...prev };
  if (isLevels(st.levels)) next.levels = st.levels;
  if (Array.isArray(st.E)) next.E = normalizeEnergies(st.E as number[]);
  if (isAmps(st.c)) next.amps = toPolar(st.c);
  if (isObservable(st.observable)) next.observable = st.observable;
  if (num(st.t)) next.t = st.t;
  if (typeof st.playing === 'boolean') next.playing = st.playing;
  if (num(st.globalShift)) next.globalShift = st.globalShift;
  return norm(next);
}

const keyOf = (s: State) =>
  [s.levels, s.E.map((e) => e.toFixed(6)).join(','), s.amps.map((a) => `${a.m.toFixed(6)}:${a.phi.toFixed(6)}`).join(','), s.observable, s.t.toFixed(6), s.playing, s.globalShift].join('|');

// --------------------------------------------------------------------------------------------- drawing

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

interface Layout {
  narrow: boolean;
  colW: number;
  r: number;
  cy: number;
  barsTop: number;
  plotBox: Box;
  barX: number;
  barW: number;
}

function layoutOf(w: number, h: number, levels: number): Layout {
  const narrow = w < 420;
  const rowH = h * 0.4;
  const colW = w / levels;
  const r = Math.max(18, Math.min(colW * 0.3, (rowH - 34 - 52) / 2.2));
  const cy = 34 + 1.2 * r;
  const barsTop = Math.max(rowH, cy + r + 52) + 4;
  const barsH = levels * 19 + 6;
  const l = narrow ? 40 : 54;
  const top = barsTop + barsH + 24;
  const plotBox: Box = { x: l, y: top, w: w - l - 14, h: Math.max(60, h - top - 34) };
  return { narrow, colW, r, cy, barsTop, plotBox, barX: l, barW: w - l - 60 };
}

/** the energy's sense of rotation: an arc over the dial with its head clockwise on the screen for E > 0 */
function drawSense(ctx: CanvasRenderingContext2D, c: Palette, cx: number, cy: number, r: number, E: number) {
  if (Math.abs(E) < 1e-9) return;
  const R = r * 1.2;
  const a0 = (-125 * Math.PI) / 180;
  const a1 = (-55 * Math.PI) / 180;
  const cw = E > 0;
  const from = cw ? a0 : a1;
  const to = cw ? a1 : a0;
  ctx.save();
  ctx.strokeStyle = c.ink2;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.arc(cx, cy, R, from, to, !cw);
  ctx.stroke();
  ctx.restore();
  const hx = cx + R * Math.cos(to);
  const hy = cy + R * Math.sin(to);
  // the tangent at the head: clockwise on the screen is the direction of increasing angle
  const s = cw ? 1 : -1;
  const tx = -Math.sin(to) * s;
  const ty = Math.cos(to) * s;
  arrow(ctx, hx - tx * 5, hy - ty * 5, hx + tx * 5, hy + ty * 5, { color: c.ink2, width: 1.8, head: 10 });
}

function drawAll(ctx: CanvasRenderingContext2D, col: Palette, view: { w: number; h: number }, s: State, narrowHint: boolean) {
  const p = paramsOf(s);
  const L = layoutOf(view.w, view.h, s.levels);
  const E = effectiveEnergies(p);
  const v = amplitudesAt(p, s.t);
  const c0 = normalised(p.c, s.levels);
  const probs = probabilities(p);

  // dials
  for (let k = 0; k < s.levels; k++) {
    const cx = L.colW * (k + 0.5);
    // the position at t = 0, faint and dashed
    ctx.save();
    ctx.strokeStyle = withAlpha(col.ink3, 0.8);
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(cx, L.cy);
    ctx.lineTo(cx + c0[k]![0] * L.r, L.cy - c0[k]![1] * L.r);
    ctx.stroke();
    ctx.restore();
    drawSense(ctx, col, cx, L.cy, L.r, E[k]!);
    drawPhasor(ctx, cx, L.cy, v.re[k]!, v.im[k]!, col, { radius: L.r, caption: `|${k + 1}⟩`, color: col.psiRe });
    lab(ctx, col, `E${sub(k + 1)} = ${decimal(E[k]!, 2)}`, cx, L.cy + L.r + 15 + 14 + 15, { align: 'center', color: col.ink2, size: narrowHint ? 11 : 12 });
  }

  // the bars |c_k|²
  lab(ctx, col, '|c|²', 6, L.barsTop + 11, { color: col.ink2, size: 11 });
  for (let k = 0; k < s.levels; k++) {
    const y = L.barsTop + k * 19 + 2;
    const wBar = probs[k]! * L.barW;
    lab(ctx, col, `|${k + 1}⟩`, L.barX - 6, y + 12, { align: 'right', color: col.ink2, size: 11 });
    ctx.save();
    ctx.fillStyle = col.densityFill;
    ctx.fillRect(L.barX, y, wBar, 14);
    ctx.strokeStyle = col.density;
    ctx.lineWidth = 1.6;
    ctx.strokeRect(L.barX, y, Math.max(wBar, 0.5), 14);
    ctx.strokeStyle = withAlpha(col.ink3, 0.7);
    ctx.setLineDash([2, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(L.barX + L.barW, y - 1);
    ctx.lineTo(L.barX + L.barW, y + 15);
    ctx.stroke();
    ctx.restore();
    lab(ctx, col, decimal(probs[k]!, 2), L.barX + L.barW + 8, y + 12, { color: col.ink, size: 11 });
  }

  // ⟨A⟩(t)
  const tMax = tMaxOfState(s);
  const box = L.plotBox;
  const fmt = (x: number) => decimal(x, 1);
  const plot = makePlot(box, { min: 0, max: tMax, ticks: niceTicks(0, tMax, L.narrow ? 4 : 6), format: fmt }, { min: -1.2, max: 1.2, ticks: [-1, 0, 1], format: fmt });
  drawAxes(ctx, plot, { ...col, rule: withAlpha(col.ink3, 0.18) });
  lab(ctx, col, '⟨A⟩', box.x, box.y - 7, { color: col.ink2, size: 11 });
  lab(ctx, col, 't [ħ/ε]', box.x + box.w, box.y + box.h + 28, { align: 'right', color: col.ink2, size: 11 });
  ctx.save();
  ctx.beginPath();
  ctx.rect(box.x, box.y - 2, box.w, box.h + 4);
  ctx.clip();
  const n = Math.max(120, Math.round(box.w));
  ctx.beginPath();
  for (let i = 0; i <= n; i++) {
    const t = (tMax * i) / n;
    const X = plot.px(t);
    const Y = plot.py(expectAt(p, s.observable, t));
    if (i === 0) ctx.moveTo(X, Y);
    else ctx.lineTo(X, Y);
  }
  ctx.strokeStyle = col.curve;
  ctx.lineWidth = 2.2;
  ctx.stroke();
  // the cursor
  ctx.strokeStyle = col.classical;
  ctx.lineWidth = 1.6;
  ctx.setLineDash([2, 4]);
  ctx.beginPath();
  ctx.moveTo(plot.px(s.t), box.y);
  ctx.lineTo(plot.px(s.t), box.y + box.h);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.restore();
  ctx.save();
  ctx.fillStyle = col.accent;
  ctx.beginPath();
  ctx.arc(plot.px(s.t), plot.py(expectAt(p, s.observable, s.t)), 4.5, 0, 2 * Math.PI);
  ctx.fill();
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

const tPos = (t: number, tMax: number) => Math.round((T_POS_MAX * t) / tMax);
const tOfPos = (v: number, tMax: number) => (tMax * v) / T_POS_MAX;
const deg = (rad: number) => Math.round((rad * 180) / Math.PI);

export default function PhasorClock(props: PhasorClockProps) {
  const [s, setS] = useState<State>(() => fresh(props));
  const [live, setLive] = useState('');
  const stepKey = useRef<string | null>(null);
  const learnerActed = useRef(false);
  const prevState = useRef<State | null>(null);
  const narrow = useNarrow();
  const motion = useMotion();

  const p = paramsOf(s);
  const period = periodOf(s.E);
  const tMax = tMaxOf(period);
  const probs = probabilities(p);
  const expectNow = expectAt(p, s.observable, s.t);
  const relPhase = relPhaseAt(p, s.t);
  const defined = probs.length >= 2 && probs[0]! > 1e-9 && probs[1]! > 1e-9;
  const offered = (props.observables ?? OBSERVABLE_IDS).filter(isObservable);
  const tasks: TaskDef[] = (props.tasks ?? []).map((id) => ({ id, label: <MathText text={TASK_LABEL[id] ?? id} /> }));

  const userSet = (next: State) => {
    learnerActed.current = true;
    setS(norm(next));
  };

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        setS((prev) => {
          const next = applyStep(prev, st);
          stepKey.current = keyOf(next);
          learnerActed.current = false;
          return next;
        });
      }),
    [props.id],
  );

  // a task ticks when its condition turns from false to true through the learner's own action (a control, a key, or the
  // animation the learner started); never in a step's state, nor in the exact state the last step produced
  useEffect(() => {
    const prev = prevState.current;
    prevState.current = s;
    if (!prev || !learnerActed.current || !props.tasks?.length) return;
    if (keyOf(s) === stepKey.current) return;
    const now = factsOf(paramsOf(s), s.observable, s.t);
    const before = factsOf(paramsOf(prev), prev.observable, prev.t);
    for (const id of props.tasks) if (taskHolds(id, now) && !taskHolds(id, before)) markTask(`${props.id}:${id}`);
  }, [s]);

  // real time: one period of ⟨A⟩ in LOOP_SECONDS, looping at the end of the axis
  useEffect(() => {
    if (!s.playing || !motion) return;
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
        const P = periodOf(prev.E);
        let t = prev.t + (step * P) / LOOP_SECONDS;
        if (t > tMaxOf(P)) t -= tMaxOf(P);
        return { ...prev, t };
      });
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      io?.disconnect();
    };
  }, [s.playing, motion]);

  useEffect(() => {
    const id = setTimeout(() => {
      setLive(`זמן ${decimal(s.t, 2)}, ⟨A⟩ = ${decimal(expectNow, 3)}, מחזור ${decimal(period, 3)}.`);
    }, 300);
    return () => clearTimeout(id);
  }, [s.t, s.observable, s.levels, s.globalShift]);

  const draw = ({ ctx, view, palette: col }: FrameInfo) => drawAll(ctx, col, view, s, narrow);
  const { canvasRef, invalidate } = useFigureCanvas(draw, { worldWidth: 1.2, worldHeight: 1, animate: false });
  useEffect(invalidate, [s, narrow]);

  const onKeyDown = (e: KeyboardEvent) => {
    const k = e.shiftKey ? 10 : 1;
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      userSet({ ...s, t: s.t + ((e.key === 'ArrowRight' ? 1 : -1) * k * tMax) / T_POS_MAX });
    } else if (e.key === ' ') {
      e.preventDefault();
      userSet({ ...s, playing: !s.playing });
    }
  };

  // ----- read-outs
  const ro = (name: string, lead: string, text: string, value: number, extra: Record<string, string> = {}, tail?: ComponentChildren) => (
    <span data-readout={name} {...extra}>
      {lead}{' '}
      <b class="q">
        <span data-value data-num={String(value)}>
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

  const readout = (
    <>
      {ro('t', '', `t = ${decimal(s.t, 3)}`, s.t, {}, <> <M>ħ/ε</M></>)}
      {ro('expect', '⟨A⟩ =', decimal(expectNow, 3), expectNow)}
      {ro('period', 'מחזור 2πħ/(E₂−E₁) =', decimal(period, 3), period, {}, <> <M>ħ/ε</M></>)}
      {ro('relPhase', 'הפאזה של c₂/c₁:', defined ? formatPhase(relPhase) : 'לא מוגדרת', relPhase, { 'data-defined': String(defined) })}
      {ro(
        'probs',
        '',
        probs.map((x, k) => `|c${sub(k + 1)}|² = ${x.toFixed(2)}`).join(', '),
        probs.reduce((a, b) => a + b, 0),
        { 'data-probs': probs.map((x) => x.toFixed(6)).join(',') },
      )}
      {ro('norm', 'נורמה Σ|c|² =', fixed(normAt(p, s.t), 3), normAt(p, s.t))}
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
      {legendItem('a', <line x1="2" y1="6" x2="24" y2="6" style={{ stroke: 'var(--psi-re)', strokeWidth: 2.5 }} />, <>המקדם <M>cₖ e^(−iEₖt)</M></>)}
      {legendItem('d', <line x1="2" y1="6" x2="24" y2="6" style={{ stroke: 'var(--ink-3)', strokeWidth: 1.5, strokeDasharray: '3 3' }} />, 'המקדם ב-t = 0')}
      {legendItem('s', <path d="M4 10 A9 9 0 0 1 22 10" style={{ stroke: 'var(--ink-2)', strokeWidth: 1.6, fill: 'none' }} />, 'כיוון הסיבוב: אנרגיה חיובית מסובבת עם כיוון השעון')}
      {legendItem('p', <rect x="2" y="2" width="24" height="8" style={{ fill: 'var(--density-fill)', stroke: 'var(--density)', strokeWidth: 1.6 }} />, <M>|cₖ|²</M>)}
      {legendItem('e', <line x1="2" y1="6" x2="24" y2="6" style={{ stroke: 'var(--curve)', strokeWidth: 2.5 }} />, <M>⟨A⟩(t)</M>)}
    </ul>
  );

  const setAmps = (amps: Polar[]) => userSet({ ...s, amps });
  const start = (k: number | 'equal') => {
    const a = s.amps.map((x) => ({ m: 0, phi: x.phi }));
    if (k === 'equal') for (let i = 0; i < s.levels; i++) a[i]!.m = 1;
    else a[k]!.m = 1;
    setAmps(a);
  };
  const updAmp = (k: number, patch: Partial<Polar>) => {
    const a = s.amps.map((x, i) => (i === k ? { ...x, ...patch } : { ...x }));
    // the weights are relative: keep them all in [0, 1] without renormalising the others under the slider
    userSet({ ...s, amps: a });
  };
  const updE = (k: number, v: number) => {
    const E = [...s.E];
    E[k] = v;
    userSet({ ...s, E });
  };

  const controls = (
    <>
      {legend}
      <div class="group" role="group" aria-label="מספר הרמות והגודל הנצפה">
        <Toggle label="2 רמות" on={s.levels === 2} onChange={() => userSet({ ...s, levels: 2 })} />
        <Toggle label="3 רמות" on={s.levels === 3} onChange={() => userSet({ ...s, levels: 3 })} />
        {offered.length > 1 && <span class="sep" aria-hidden="true" />}
        {offered.length > 1 &&
          offered.map((id) => <Toggle key={id} label={<bdi dir="auto">{OBSERVABLE_LABEL[id]}</bdi>} on={s.observable === id} onChange={() => userSet({ ...s, observable: id })} />)}
      </div>
      <div class="group" role="group" aria-label="מצב התחלתי">
        <Toggle label="רמה 1 בלבד" on={false} onChange={() => start(0)} />
        <Toggle label="רמה 2 בלבד" on={false} onChange={() => start(1)} />
        <Toggle label="צירוף שווה" on={false} onChange={() => start('equal')} />
      </div>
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
        value={tPos(s.t, tMax)}
        min={0}
        max={T_POS_MAX}
        step={1}
        format={(v) => decimal(v === tPos(s.t, tMax) ? s.t : tOfPos(v, tMax), 2)}
        onChange={(v) => userSet({ ...s, t: tOfPos(v, tMax), playing: false })}
      />
      {Array.from({ length: s.levels }, (_, k) => (
        <WideSlider key={`E${k}`} label={`E${sub(k + 1)}: אנרגיית רמה ${k + 1} (ב-ε)`} value={s.E[k]!} min={E_MIN} max={E_MAX} step={0.05} format={(v) => decimal(v, 2)} onChange={(v) => updE(k, v)} />
      ))}
      <WideSlider
        label="הזזה כללית של כל האנרגיות (ב-ε)"
        value={s.globalShift}
        min={SHIFT_RANGE[0]}
        max={SHIFT_RANGE[1]}
        step={0.1}
        format={(v) => decimal(v, 1)}
        onChange={(v) => userSet({ ...s, globalShift: v })}
      />
      {Array.from({ length: s.levels }, (_, k) => (
        <Fragment key={`c${k}`}>
          <WideSlider
            label={`משקל המקדם c${sub(k + 1)}`}
            value={Math.round(s.amps[k]!.m * 100) / 100}
            min={0}
            max={1}
            step={0.01}
            format={(v) => decimal(v, 2)}
            onChange={(v) => updAmp(k, { m: v })}
          />
          <WideSlider
            label={`הפאזה של c${sub(k + 1)} (במעלות)`}
            value={deg(s.amps[k]!.phi)}
            min={-180}
            max={180}
            step={5}
            format={(v) => `${decimal(v, 0)}°`}
            onChange={(v) => updAmp(k, { phi: (v * Math.PI) / 180 })}
          />
        </Fragment>
      ))}
    </>
  );

  return (
    <SimShell
      fig={props.id}
      label={`איור חי: שעון הפאזות. למעלה ${s.levels} חוגות, אחת לכל רמה, שמסתובבות עם כיוון השעון כשהאנרגיה חיובית. באמצע ההסתברויות |c|² שאינן משתנות. למטה ⟨A⟩ כפונקציה של הזמן. הזמן ${decimal(s.t, 2)}, ⟨A⟩ = ${decimal(expectNow, 3)}. במקלדת: חצים ימינה ושמאלה מזיזים את הזמן, רווח מפעיל.`}
      canvasRef={canvasRef}
      aspect={narrow ? 0.78 : 1.0}
      live={live}
      tasks={tasks}
      onKeyDown={onKeyDown}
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
  stationary: `בחרו מצב שכולו ברמה אחת (למשל "רמה 1 בלבד") וראו מה קורה ל-${ltr('⟨A⟩(t)')} של הגודל עם האיברים מחוץ לאלכסון.`,
  'beat-period': `בגודל עם האיברים מחוץ לאלכסון ובצירוף של שתי רמות: הזיזו את ${ltr('t')} עד ש-${ltr('⟨A⟩')} חוזר לראשונה לערכו ההתחלתי, ורשמו את הזמן הזה.`,
  'shift-invariant': `הזיזו את ההזזה הכללית של האנרגיות (לפחות ב-${ltr('1')}) כשהזמן גדול מ-${ltr('0.5')}, והשוו את החוגות ואת ${ltr('⟨A⟩(t)')} לפני ההזזה ואחריה.`,
};
