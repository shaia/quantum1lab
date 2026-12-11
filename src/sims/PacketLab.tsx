/**
 * PacketLab: a Gaussian wave packet evolving in time (lessons 4.3-4.5). Two stacked panels.
 * Top: the potential V(x) (ink, thick), the mean energy ⟨H⟩ (dashed level), |Ψ(x, t)|² (line over a filled area) and, on
 * request, Re Ψ (solid), both standing on a zero line at the foot of the panel in free scale; on that line a diamond marks
 * ⟨x⟩ and a hollow circle the classical position x_cl. Bottom: one of ⟨x⟩(t) (solid) against x_cl(t) (dotted),
 * ⟨p⟩(t) against p_cl(t), or Δx(t) (against σ√(1+(t/τ)²) for the free packet), drawn up to the current time, with a marker.
 * The evolution is the split-operator propagator of src/physics/packet.ts, run by packetlab-model.ts (grid, time step, the
 * several small steps per frame and the per-frame time budget are described in the header of that file); the figure
 * re-implements none of it. The numbers are a numerical computation ("חישוב מספרי"), the classical trajectory a Newton
 * integration; neither proves anything the lesson derives.
 *
 * UNITS. ħ = m = 1 and an arbitrary length L₀ (the engine's): x in L₀, p in ħ/L₀, t in mL₀²/ħ, V and E in ħ²/mL₀².
 * V = 0 (free); V = −Fx (force); V = ½ω²x² (harmonic); V = ½ω²x² + ¼λx⁴ (quartic); V = −½ω²x² + ¼λx⁴ (double well).
 * The packet is ψ = (2πσ²)^{−1/4} e^{−(x−x₀)²/4σ²} e^{ip₀x}: ⟨x⟩ = x₀, ⟨p⟩ = p₀, Δx = σ, Δp = 1/2σ at t = 0.
 * The edges of the window (|x| > 13) absorb; the norm read-out drops, and says so, only if the packet gets there.
 *
 * Use:   <Spread figure={PacketLab} figureProps={{ mode: 'free', sigma: 0.8, p0: 2, tasks: ['spread-double'] }}>
 *        <Step fig="fig-4-3a" set={{ sigma: 0.5, t: 0 }}>
 *
 * PROPS (all optional; `id` is added by the Spread)
 *   mode        'free' | 'ehrenfest'  (default: 'ehrenfest' when `potential` is given and not 'free', else 'free')  (step)
 *   modes       the modes the learner may switch between (default both; one: no chips)
 *   potential   'free' | 'force' | 'harmonic' | 'quartic' | 'double-well'; the free mode uses only 'free', so a
 *               potential other than 'free' puts the figure in 'ehrenfest' mode, 'free' in 'free' mode            (step)
 *   potentials  the potentials offered as chips in 'ehrenfest' mode (default: all four)
 *   sigma       0.4 … 1.5 (the width of |ψ|², Δx at t = 0)                                                         (step)
 *   x0          −6 … 6 (⟨x⟩ at t = 0)      p0  −4 … 4 (⟨p⟩ at t = 0)                                                (step)
 *   F           −1.5 … 1.5 (force)         omega  0.3 … 2 (ω)         lambda  0.02 … 0.6 (λ, quartic and double well) (step)
 *   t, playing  the time (a multiple of 0.02) and whether it runs                                                 (step)
 *   showRe      draw Re Ψ                                                                                        (step)
 *   bottom      'x' | 'p' | 'dx': what the bottom panel draws (default 'x')                                       (step)
 *   tasks       task ids below
 * STEP KEYS  all the props marked (step). A step that changes the potential first takes that potential's defaults
 *   (σ, x₀, p₀, F, ω, λ), then applies its own keys; a step that changes a parameter and sets no `t` puts t at 0. A step
 *   never ticks a task, and neither does the exact state the last step produced.
 * CONTROLS   mode chips, potential chips, "Re Ψ" and bottom-panel chips, sliders for σ, x₀, p₀ (and F, ω, λ where the
 *   potential has them) and for t; ▶ / ⏸ "הפעלה" / "עצירה" (disabled in still mode; the time runs over the axis in
 *   10 s and loops); keys ← → move t (Shift ×10), space plays; ↺ "איפוס" returns to the props. A parameter the learner
 *   changes puts t back at 0 (a new run).
 * READ-OUTS  data-readout = key, the number in [data-value] (formatted) with its raw value in [data-num]:
 *   t (the sample shown), meanx ⟨x⟩, meanp ⟨p⟩, dx Δx, dp Δp, xcl x_cl, gap |⟨x⟩ − x_cl|, norm ∫|Ψ|² ("1.000"; data-absorbed
 *   "true" once it has dropped below 0.9995), and in the free mode vg = p₀/m and tau = 2mσ²/ħ.
 * TASKS (ticked only by the learner's own action: a control, a key; never by a step; see PacketGate in packetlab-model.ts)
 *   spread-double    free: after changing σ, stop at t = √3τ ± 2%
 *   narrow-fast      free: after reducing σ, play past 2τ
 *   ehrenfest-exact  harmonic: after changing x₀ or p₀, ⟨x⟩ stays within 10⁻³ of x_cl through a whole period
 *   ehrenfest-fails  quartic or double well: after widening σ, the gap passes 0.2
 *   force-drift      force: after setting F ≠ 0, play past t = 2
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
  BOTTOM_IDS,
  DEFAULTS,
  DT,
  MODE_IDS,
  PacketGate,
  POTENTIAL_IDS,
  POTENTIAL_LABEL,
  RANGES,
  Run,
  SAMPLE_DT,
  STEPS_PER_FRAME,
  VIEW,
  decimal,
  fieldOf,
  fixed,
  indexOfT,
  normState,
  physKey,
  potentialFor,
  tauOf,
  taskHolds,
  widthAt,
  type BottomId,
  type ModeId,
  type PotentialId,
  type State,
  type TaskFacts,
} from './packetlab-model';

const FRAME_BUDGET_MS = 8;
const PLAY_SECONDS = 10;

const isMode = (v: unknown): v is ModeId => typeof v === 'string' && (MODE_IDS as readonly string[]).includes(v);
const isPotential = (v: unknown): v is PotentialId => typeof v === 'string' && (POTENTIAL_IDS as readonly string[]).includes(v);
const isBottom = (v: unknown): v is BottomId => typeof v === 'string' && (BOTTOM_IDS as readonly string[]).includes(v);
const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const ltr = iso;

export interface PacketLabProps {
  id: string;
  mode?: string;
  modes?: string[];
  potential?: string;
  potentials?: string[];
  sigma?: number;
  x0?: number;
  p0?: number;
  F?: number;
  omega?: number;
  lambda?: number;
  t?: number;
  playing?: boolean;
  showRe?: boolean;
  bottom?: string;
  tasks?: string[];
}

const PARAM_KEYS = ['sigma', 'x0', 'p0', 'F', 'omega', 'lambda'] as const;

function fresh(props: PacketLabProps): State {
  const wanted = isPotential(props.potential) ? props.potential : null;
  const mode: ModeId = isMode(props.mode) ? props.mode : wanted && wanted !== 'free' ? 'ehrenfest' : 'free';
  const potential = potentialFor(mode, wanted ?? (mode === 'free' ? 'free' : 'harmonic'));
  const s: State = { ...DEFAULTS[potential], mode, bottom: isBottom(props.bottom) ? props.bottom : 'x', showRe: props.showRe === true, t: num(props.t) ? props.t : 0, playing: props.playing === true };
  for (const k of PARAM_KEYS) if (num(props[k])) s[k] = props[k] as number;
  return normState(s);
}

function applyStep(prev: State, st: StepState): State {
  let next: State = { ...prev };
  const pot = isPotential(st.potential) ? st.potential : null;
  const mode: ModeId = isMode(st.mode) ? st.mode : pot ? (pot === 'free' ? 'free' : 'ehrenfest') : prev.mode;
  const potential = potentialFor(mode, pot ?? prev.potential);
  if (potential !== prev.potential) next = { ...next, ...DEFAULTS[potential], t: 0 };
  next.mode = mode;
  next.potential = potential;
  for (const k of PARAM_KEYS) if (num(st[k])) next[k] = st[k] as number;
  if (isBottom(st.bottom)) next.bottom = st.bottom;
  if (typeof st.showRe === 'boolean') next.showRe = st.showRe;
  const changed = physKey(next) !== physKey(prev);
  if (changed) next.t = 0;
  if (num(st.t)) next.t = st.t;
  if (typeof st.playing === 'boolean') next.playing = st.playing;
  return normState(next);
}

// ----------------------------------------------------------------------------------------------- drawing

interface Geo {
  top: Plot;
  bot: Plot;
}

interface Scales {
  vLo: number;
  vHi: number;
  bLo: number;
  bHi: number;
  peak0: number;
}

function geometry(view: View, sc: Scales, tMax: number): Geo {
  const narrow = view.w < 420;
  const l = narrow ? 42 : 56;
  const r = 14;
  const top = 18;
  const bottomPad = 30;
  const gap = 46;
  const wBox = view.w - l - r;
  const avail = view.h - top - bottomPad - gap;
  const hTop = Math.round(avail * 0.52);
  const fmt = (v: number) => decimal(v, 1);
  const topBox: Box = { x: l, y: top, w: wBox, h: hTop };
  const botBox: Box = { x: l, y: top + hTop + gap, w: wBox, h: avail - hTop };
  const xticks = niceTicks(VIEW[0], VIEW[1], narrow ? 4 : 7);
  const tticks = niceTicks(0, tMax, narrow ? 4 : 6);
  return {
    top: makePlot(topBox, { min: VIEW[0], max: VIEW[1], ticks: xticks, format: fmt }, { min: sc.vLo, max: sc.vHi, ticks: niceTicks(sc.vLo, sc.vHi, 4), format: fmt }),
    bot: makePlot(botBox, { min: 0, max: tMax, ticks: tticks, format: fmt }, { min: sc.bLo, max: sc.bHi, ticks: niceTicks(sc.bLo, sc.bHi, 4), format: fmt }),
  };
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
  lab(ctx, col, 'V, ⟨H⟩  [ħ²/mL₀²]', box.x, box.y - 6, { color: col.ink2, size: 11 });
  lab(ctx, col, 'x  [L₀]', box.x + box.w, box.y + box.h + 28, { align: 'right', color: col.ink2, size: 11 });
  const field = fieldOf(run.params);
  const e0 = run.energy0;

  ctx.save();
  clipTo(ctx, box);
  // the mean energy
  ctx.strokeStyle = withAlpha(col.level, 0.85);
  ctx.lineWidth = 1.5;
  ctx.setLineDash([7, 5]);
  ctx.beginPath();
  ctx.moveTo(box.x, py(e0));
  ctx.lineTo(box.x + box.w, py(e0));
  ctx.stroke();
  ctx.setLineDash([]);
  // the potential
  ctx.strokeStyle = col.curve;
  ctx.lineWidth = 2.8;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  const m = 240;
  for (let k = 0; k <= m; k++) {
    const x = VIEW[0] + ((VIEW[1] - VIEW[0]) * k) / m;
    if (k === 0) ctx.moveTo(px(x), py(field.V(x)));
    else ctx.lineTo(px(x), py(field.V(x)));
  }
  ctx.stroke();

  // the packet, on its zero line
  const zero = box.y + box.h * (s.showRe ? 0.72 : 0.96);
  const aDen = box.h * 0.5;
  const aRe = box.h * 0.26;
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

  // ⟨x⟩ (diamond) and x_cl (hollow circle) on the zero line
  const sm = run.sample(idx);
  const X = px(sm.x);
  ctx.beginPath();
  ctx.moveTo(X, zero - 7);
  ctx.lineTo(X + 6, zero);
  ctx.lineTo(X, zero + 7);
  ctx.lineTo(X - 6, zero);
  ctx.closePath();
  ctx.fillStyle = col.density;
  ctx.fill();
  ctx.strokeStyle = col.ink;
  ctx.lineWidth = 1.4;
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(px(run.xcl[idx]!), zero, 5, 0, Math.PI * 2);
  ctx.fillStyle = col.paper;
  ctx.fill();
  ctx.strokeStyle = col.classical;
  ctx.lineWidth = 2.2;
  ctx.stroke();
  ctx.restore();
}

function drawBottom(ctx: CanvasRenderingContext2D, col: Palette, plot: Plot, f: Frame, grid: Palette) {
  const { box, px, py } = plot;
  const { run, idx, s } = f;
  const ser = run.series();
  drawAxes(ctx, plot, grid);
  lab(ctx, col, 't  [mL₀²/ħ]', box.x + box.w, box.y + box.h + 28, { align: 'right', color: col.ink2, size: 11 });
  const name = s.bottom === 'x' ? '⟨x⟩, x_cl  [L₀]' : s.bottom === 'p' ? '⟨p⟩, p_cl  [ħ/L₀]' : 'Δx  [L₀]';
  lab(ctx, col, name, box.x, box.y - 6, { color: col.ink2, size: 11 });
  const qv = s.bottom === 'x' ? ser.x : s.bottom === 'p' ? ser.p : ser.dx;
  const cv = s.bottom === 'x' ? run.xcl : s.bottom === 'p' ? run.pcl : null;
  ctx.save();
  clipTo(ctx, box);
  if (s.bottom !== 'dx' && box.h > 0) {
    ctx.strokeStyle = withAlpha(col.ink3, 0.5);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(box.x, py(0));
    ctx.lineTo(box.x + box.w, py(0));
    ctx.stroke();
  }
  // the classical reference, dotted: the trajectory, or for Δx of the free packet the closed form
  ctx.strokeStyle = col.classical;
  ctx.lineWidth = 2.4;
  ctx.setLineDash([2, 5]);
  ctx.lineCap = 'round';
  ctx.beginPath();
  if (cv) {
    for (let i = 0; i < run.count; i++) (i === 0 ? ctx.moveTo : ctx.lineTo).call(ctx, px(i * SAMPLE_DT), py(cv[i]!));
  } else if (s.potential === 'free') {
    for (let i = 0; i < run.count; i++) (i === 0 ? ctx.moveTo : ctx.lineTo).call(ctx, px(i * SAMPLE_DT), py(widthAt(s.sigma, i * SAMPLE_DT)));
  }
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.lineCap = 'butt';
  // the quantum curve up to the time shown
  ctx.strokeStyle = col.density;
  ctx.lineWidth = 2.6;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 0; i <= idx; i++) (i === 0 ? ctx.moveTo : ctx.lineTo).call(ctx, px(i * SAMPLE_DT), py(qv[i]!));
  ctx.stroke();
  // the present
  const X = px(idx * SAMPLE_DT);
  ctx.strokeStyle = withAlpha(col.ink2, 0.6);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(X, box.y);
  ctx.lineTo(X, box.y + box.h);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(X, py(qv[idx]!), 4.5, 0, Math.PI * 2);
  ctx.fillStyle = col.density;
  ctx.fill();
  ctx.strokeStyle = col.ink;
  ctx.lineWidth = 1.4;
  ctx.stroke();
  if (cv) {
    ctx.beginPath();
    ctx.arc(X, py(cv[idx]!), 4.5, 0, Math.PI * 2);
    ctx.fillStyle = col.paper;
    ctx.fill();
    ctx.strokeStyle = col.classical;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  ctx.restore();
}

/** the vertical ranges of the two panels (stable while the time runs, except that Δx may need more room) */
function scalesOf(run: Run, s: State): Scales {
  const field = fieldOf(run.params);
  let vmin = Infinity;
  for (let k = 0; k <= 200; k++) vmin = Math.min(vmin, field.V(VIEW[0] + ((VIEW[1] - VIEW[0]) * k) / 200));
  const e0 = run.energy0;
  const down = clamp(e0 - vmin, 0.4, 6);
  const vLo = e0 - down * 1.15;
  const vHi = e0 + Math.max(0.9, 0.9 * down);
  let lo: number;
  let hi: number;
  if (s.bottom === 'dx') {
    lo = 0;
    const far = run.series();
    let top = s.potential === 'free' ? widthAt(s.sigma, run.tMax) : 2.2 * s.sigma;
    for (let i = 0; i < far.n; i++) top = Math.max(top, far.dx[i]!);
    hi = Math.max(top * 1.12, 1);
  } else {
    const cv = s.bottom === 'x' ? run.xcl : run.pcl;
    lo = Infinity;
    hi = -Infinity;
    for (let i = 0; i < cv.length; i++) {
      lo = Math.min(lo, cv[i]!);
      hi = Math.max(hi, cv[i]!);
    }
    const start = s.bottom === 'x' ? s.x0 : s.p0;
    lo = Math.min(lo, start);
    hi = Math.max(hi, start);
    const pad = Math.max(0.6, 0.2 * (hi - lo));
    lo -= pad;
    hi += pad;
  }
  const snap0 = run.snapshot(0);
  let peak0 = 0;
  for (let j = 0; j < snap0.re.length; j++) peak0 = Math.max(peak0, snap0.re[j]! ** 2 + snap0.im[j]! ** 2);
  return { vLo, vHi, bLo: lo, bHi: hi, peak0 };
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

export default function PacketLab(props: PacketLabProps) {
  const [s, setS] = useState<State>(() => fresh(props));
  const [, setTick] = useState(0);
  const [live, setLive] = useState('');
  const learnerActed = useRef(false);
  const prevFacts = useRef<TaskFacts | null>(null);
  const gate = useRef<PacketGate | null>(null);
  if (!gate.current) {
    gate.current = new PacketGate();
    gate.current.step(s);
  }
  const narrow = useNarrow();
  const motion = useMotion();

  // the run of the current parameters; the history is kept while the learner moves t, rebuilt when a parameter changes
  const key = physKey(s);
  const run = useMemo(() => new Run(s), [key]);
  const runRef = useRef(run);
  runRef.current = run;
  const target = indexOfT(s.t, run.tMax);
  // a frame's work is capped: a jump of t far ahead is reached over a few frames, the last computed sample shown meanwhile
  const reached = run.ensure(target, FRAME_BUDGET_MS);
  const idx = Math.min(target, reached);
  useEffect(() => {
    if (runRef.current.reached >= target) return;
    const raf = requestAnimationFrame(() => setTick((n) => n + 1));
    return () => cancelAnimationFrame(raf);
  });

  const sm = run.sample(idx);
  const free = s.potential === 'free';
  const modes = (props.modes ?? [...MODE_IDS]).filter(isMode);
  const offered = (props.potentials ?? POTENTIAL_IDS.filter((p) => p !== 'free')).filter((p): p is PotentialId => isPotential(p) && p !== 'free');
  const tasks: TaskDef[] = (props.tasks ?? []).map((id) => ({ id, label: <MathText text={TASK_LABEL[id] ?? id} /> }));

  /** the learner's own change: the only path that can tick a task (see the task effect below) */
  const userSet = (next: State, opts: { newRun?: boolean } = {}) => {
    learnerActed.current = true;
    const n = normState(next);
    if (opts.newRun) gate.current!.step(n);
    else gate.current!.learner(s, n);
    setS(n);
  };
  /** the learner changed a parameter: a new run from t = 0 */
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

  // the time runs over the axis in PLAY_SECONDS and loops; at most STEPS_PER_FRAME engine steps per frame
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
        // never run ahead of what has been computed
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

  const maxGap = run.maxGap(idx);
  const facts: TaskFacts = {
    potential: s.potential,
    sigma: s.sigma,
    baseSigma: gate.current.baseline()?.sigma ?? null,
    F: s.F,
    omega: s.omega,
    t: sm.t,
    playing: s.playing,
    maxGap,
  };
  // a task ticks when its condition turns from false to true through the learner's own action (a control, a key, or the
  // animation the learner started) after the learner changed a parameter it is about; never in a step's state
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
      setLive(`${POTENTIAL_LABEL[s.potential]}. זמן ${decimal(sm.t, 2)}, מקום ממוצע ${decimal(sm.x, 2)}, תנע ממוצע ${decimal(sm.p, 2)}, רוחב ${decimal(sm.dx, 2)}.`);
    }, 300);
    return () => clearTimeout(id);
  }, [s.potential, idx, s.sigma, s.x0, s.p0]);

  // ----- drawing
  const scales = useMemo(() => scalesOf(run, s), [run, s.bottom, idx]);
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
    // a read-out with a formula for a lead reads left to right as one unit: "Δx = 1.123"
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
  const gap = run.gap(idx);
  const absorbed = sm.norm < 0.9995;
  const readout = (
    <>
      {ro('t', '', `t = ${decimal(sm.t, 2)}`, sm.t)}
      {ro('meanx', '⟨x⟩ =', decimal(sm.x, 3), sm.x)}
      {ro('meanp', '⟨p⟩ =', decimal(sm.p, 3), sm.p)}
      {ro('dx', 'Δx =', decimal(sm.dx, 3), sm.dx)}
      {ro('dp', 'Δp =', decimal(sm.dp, 3), sm.dp)}
      {ro('xcl', 'x_cl =', decimal(run.xcl[idx]!, 3), run.xcl[idx]!)}
      {ro('gap', '|⟨x⟩ − x_cl| =', sci(gap, 2), gap)}
      {free && ro('vg', 'v = p₀/m =', decimal(s.p0, 2), s.p0)}
      {free && ro('tau', 'τ = 2mσ²/ħ =', decimal(tauOf(s.sigma), 3), tauOf(s.sigma))}
      {ro('norm', '∫|Ψ|² =', fixed(sm.norm, 3), sm.norm, { 'data-absorbed': String(absorbed) }, absorbed ? <> (החבילה הגיעה לקצה החלון ונספגת)</> : undefined)}
      <span data-readout="units" style={{ flexBasis: '100%', fontSize: '0.82rem', color: 'var(--ink-2)' }}>
        חישוב מספרי, ב-<M>ħ = m = 1</M>: <M>x</M> ב-<M>L₀</M>, <M>p</M> ב-<M>ħ/L₀</M>, <M>t</M> ב-<M>mL₀²/ħ</M>, <M>V</M> ו-<M>E</M> ב-<M>ħ²/mL₀²</M>.
      </span>
    </>
  );

  // ----- controls
  const swatch = (children: ComponentChildren) => (
    <svg width="28" height="12" viewBox="0 0 28 12" aria-hidden="true" style={{ flex: 'none' }}>
      {children}
    </svg>
  );
  const legendItem = (k: string, sw: ComponentChildren, text: string) => (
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
      {legendItem('v', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--curve)', strokeWidth: 3 }} />, 'פוטנציאל V(x)')}
      {legendItem('e', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--level)', strokeWidth: 2, strokeDasharray: '6 4' }} />, 'האנרגיה הממוצעת ⟨H⟩')}
      {legendItem(
        'd',
        <>
          <rect x="1" y="2" width="26" height="9" style={{ fill: 'var(--density-fill)' }} />
          <line x1="1" y1="2" x2="27" y2="2" style={{ stroke: 'var(--density)', strokeWidth: 2 }} />
        </>,
        '|Ψ(x, t)|² (קנה מידה חופשי)',
      )}
      {s.showRe && legendItem('re', <line x1="1" y1="6" x2="27" y2="6" style={{ stroke: 'var(--psi-re)', strokeWidth: 2.5 }} />, 'Re Ψ')}
      {legendItem('x', <path d="M14 0 L20 6 L14 12 L8 6 Z" style={{ fill: 'var(--density)', stroke: 'var(--ink)', strokeWidth: 1.2 }} />, 'המקום הממוצע ⟨x⟩, והקו המלא בלוח התחתון')}
      {legendItem('c', <circle cx="14" cy="6" r="4.5" style={{ fill: 'var(--paper)', stroke: 'var(--classical)', strokeWidth: 2 }} />, 'החלקיק הקלאסי x_cl, והקו המנוקד')}
    </ul>
  );

  const included = (id: PotentialId) => s.potential === id;
  const hasW = s.potential === 'harmonic' || s.potential === 'quartic' || s.potential === 'double-well';
  const hasL = s.potential === 'quartic' || s.potential === 'double-well';

  const controls = (
    <>
      {legend}
      {modes.length > 1 && (
        <div class="group" role="group" aria-label="סוג החלקיק">
          <Toggle
            label="חלקיק חופשי"
            on={s.mode === 'free'}
            onChange={() => s.mode !== 'free' && userSet(applyStep(s, { mode: 'free' }), { newRun: true })}
          />
          <Toggle
            label="חלקיק בפוטנציאל"
            on={s.mode === 'ehrenfest'}
            onChange={() => s.mode !== 'ehrenfest' && userSet(applyStep(s, { mode: 'ehrenfest' }), { newRun: true })}
          />
        </div>
      )}
      {s.mode === 'ehrenfest' && offered.length > 1 && (
        <div class="group" role="group" aria-label="הפוטנציאל">
          {offered.map((id) => (
            <Toggle key={id} label={<bdi dir="auto">{POTENTIAL_LABEL[id]}</bdi>} on={included(id)} onChange={() => !included(id) && userSet(applyStep(s, { potential: id }), { newRun: true })} />
          ))}
        </div>
      )}
      <div class="group" role="group" aria-label="מה מציירים">
        <Toggle label={<bdi dir="ltr">Re Ψ</bdi>} on={s.showRe} onChange={(v) => userSet({ ...s, showRe: v })} />
        <span class="sep" aria-hidden="true" />
        <Toggle label={<bdi dir="ltr">⟨x⟩, x_cl</bdi>} on={s.bottom === 'x'} onChange={() => userSet({ ...s, bottom: 'x' })} />
        <Toggle label={<bdi dir="ltr">⟨p⟩, p_cl</bdi>} on={s.bottom === 'p'} onChange={() => userSet({ ...s, bottom: 'p' })} />
        <Toggle label={<bdi dir="ltr">Δx</bdi>} on={s.bottom === 'dx'} onChange={() => userSet({ ...s, bottom: 'dx' })} />
      </div>
      <WideSlider label="σ: רוחב החבילה (Δx בזמן 0)" value={s.sigma} min={RANGES.sigma[0]} max={RANGES.sigma[1]} step={0.05} format={(v) => decimal(v, 2)} onChange={(v) => userParam({ sigma: v })} />
      <WideSlider label="x₀: המקום ההתחלתי" value={s.x0} min={RANGES.x0[0]} max={RANGES.x0[1]} step={0.1} format={(v) => decimal(v, 1)} onChange={(v) => userParam({ x0: v })} />
      <WideSlider label="p₀: התנע ההתחלתי" value={s.p0} min={RANGES.p0[0]} max={RANGES.p0[1]} step={0.1} format={(v) => decimal(v, 1)} onChange={(v) => userParam({ p0: v })} />
      {s.potential === 'force' && (
        <WideSlider label="F: הכוח" value={s.F} min={RANGES.F[0]} max={RANGES.F[1]} step={0.05} format={(v) => decimal(v, 2)} onChange={(v) => userParam({ F: v })} />
      )}
      {hasW && (
        <WideSlider label="ω: התדירות" value={s.omega} min={RANGES.omega[0]} max={RANGES.omega[1]} step={0.05} format={(v) => decimal(v, 2)} onChange={(v) => userParam({ omega: v })} />
      )}
      {hasL && (
        <WideSlider label="λ: עוצמת האיבר הרביעי" value={s.lambda} min={RANGES.lambda[0]} max={RANGES.lambda[1]} step={0.01} format={(v) => decimal(v, 2)} onChange={(v) => userParam({ lambda: v })} />
      )}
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
      label={`איור חי: ${POTENTIAL_LABEL[s.potential]}. למעלה הפוטנציאל וצפיפות ההסתברות של חבילת הגלים, למטה המקום הממוצע (או התנע, או הרוחב) כפונקציה של הזמן, בהשוואה לחלקיק קלאסי. זמן ${decimal(sm.t, 2)}, מקום ממוצע ${decimal(sm.x, 2)}. במקלדת: חצים ימינה ושמאלה מזיזים את הזמן, רווח מפעיל.`}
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
  'spread-double': `בחלקיק חופשי: שנו את ${ltr('σ')}, הריצו את הזמן עד שהרוחב ${ltr('Δx')} גדל פי שניים, עצרו שם וקראו את ${ltr('t')}.`,
  'narrow-fast': `בחלקיק חופשי: הקטינו את ${ltr('σ')} והריצו את הזמן מעבר ל-${ltr('t = 2τ')}; השוו את קצב ההתרחבות לזה של חבילה רחבה.`,
  'ehrenfest-exact': `באוסצילטור ההרמוני: שנו את ${ltr('x₀')} או את ${ltr('p₀')} והריצו את הזמן מחזור שלם (${ltr('t = 2π/ω')}); השוו את ${ltr('⟨x⟩')} ל-${ltr('x_cl')}.`,
  'ehrenfest-fails': `באוסצילטור עם איבר רביעי או בבור הכפול: הגדילו את ${ltr('σ')}, הריצו את הזמן ועקבו אחרי הפער בין ${ltr('⟨x⟩')} ל-${ltr('x_cl')}.`,
  'force-drift': `בכוח קבוע: בחרו ${ltr('F ≠ 0')}, הריצו את הזמן מעבר ל-${ltr('t = 2')} ועקבו אחרי ${ltr('⟨p⟩')}.`,
};
