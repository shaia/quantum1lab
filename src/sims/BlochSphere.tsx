/**
 * BlochSphere: spin ½ and two-level states (lessons 3.2, 3.3, 3.5, 8.4). A sphere drawn on a 2D canvas in orthographic
 * projection (drag the background to turn the view; no WebGL, so this is its own fallback), the axes x, y, z, the
 * state's Bloch vector, an optional measurement axis n̂, and a side panel of bars for P(+n̂), P(−n̂) and ⟨Ŝx⟩, ⟨Ŝy⟩, ⟨Ŝz⟩.
 * The state is cos(θ/2)|+⟩ + e^{iφ}sin(θ/2)|−⟩. Every number comes from the engine (`~/physics/linalg`, see
 * `bloch-model.ts`); the figure draws and never computes physics. The picture is an exact construction, not a numerical
 * experiment.
 *
 * MODES  'state' (default) | 'precess' | 'mixed'
 *   state    a pure state; drag the tip of the vector (or ← → ↑ ↓) to set θ, φ.
 *   precess  the same state evolving under H = ω n̂_B·Ŝ, U = e^{−iHt/ħ}: the field n̂_B (in the xz-plane, angle
 *            `fieldTheta` from +z), the cone and the closed orbit of the tip (dotted), and a second small panel with
 *            P(+z)(t) over two periods (Rabi-style when the field is tilted). With ω > 0 the vector turns
 *            counter-clockwise about the field (x → y about +z) and the figure draws that sense: a unit test compares the
 *            projected engine orbit with the drawn one. Dragging the tip then sets the initial state so that the vector
 *            passes through the dropped point at the present time.
 *   mixed    the Bloch vector of length r: ρ = (1 + r n̂·σ)/2, purity Tr ρ² = (1 + r²)/2.
 *
 * Use:   <Spread figure={BlochSphere} figureProps={{ mode: 'state', theta: 1.0, phi: 0.5, axis: { theta: 0, phi: 0 }, tasks: ['equator'] }}>
 *        <Step fig="fig-3-2a" set={{ theta: Math.PI / 2, phi: 0 }}>
 *
 * PROPS (all optional; `id` is added by the Spread). Angles in radians; the sliders show degrees.
 *   mode       'state' | 'precess' | 'mixed'. Default 'state'.
 *   presets    the modes offered as chips (default all three; a list of one mode: no chips).
 *   theta, phi the (initial) state. Default θ = π/3, φ = π/4 (precess: π/2, 0, i.e. |+x⟩).
 *   axis       measurement axis {theta, phi} (rad) or null. Default null (probabilities are along z).
 *   showAxes   draw the axes x, y, z. Default true.
 *   fieldTheta polar angle of the field n̂_B from +z (xz-plane). Default 0.
 *   omega      Larmor frequency ω, rad per unit of time, 0.2 … 3. Default 1.
 *   t          time, 0 … 4π/ω (two periods), in the same unit. Default 0.
 *   playing    animate t (precess only; ▶/⏸ "הפעלה"/"עצירה"; frozen in still mode). Default false.
 *   r          Bloch vector length 0 … 1. Default 1 (mixed mode: 0.6).
 *   tasks      task ids below.
 * STEP KEYS  mode, theta, phi, axis, showAxes, fieldTheta, omega, t, playing, r.
 * CONTROLS   drag the tip, drag elsewhere to turn the view, ← → ↑ ↓ (Shift ×6) move φ and θ, Alt + arrows turn the
 *   view, sliders (dir="ltr"), chips, a play button, reset ↺ "איפוס" (also the default view).
 * READ-OUTS  data-readout = key, number in [data-value] (formatted) and [data-num] (raw):
 *   theta, phi   of the Bloch vector now, in degrees. Pplus, Pminus   along the axis n̂ (z without one).
 *   Sx, Sy, Sz   ⟨Ŝi⟩ in units of ħ/2.   uncert   ΔSx·ΔSy and (key bound, same unit (ħ/2)²) the Robertson bound
 *   ½|⟨[Ŝx, Ŝy]⟩| = |⟨Ŝz⟩|; the shown product is never below the bound.   r   the vector length (mixed).
 *   t, Pflip (precess)   time and P(−z).   purity (mixed)   Tr ρ².
 * TASKS (ticked only by the learner's own action, never by a step, nor by the exact state the last step produced)
 *   equator, along-x, robertson-equal, full-flip, maximally-mixed (see bloch-model.ts, `taskDone`).
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import type { ComponentChildren } from 'preact';
import { blochAngles } from '~/physics/linalg';
import { motionAllowed } from '~/progress/settings';
import { markTask } from '~/progress/store';
import { subscribeSteps, type StepState } from '~/ui/steps';
import { useFigureCanvas, type FrameInfo, type Palette } from './core/canvas';
import { arrow, withAlpha } from './core/ink';
import { iso } from './core/iso';
import { M, MathText } from './core/MathText';
import { drawAxes, insetBox, makePlot, niceTicks } from './core/plot';
import SimShell, { Toggle, WideSlider, type TaskDef } from './core/SimShell';
import {
  DEFAULT_VIEW,
  EL_LIMIT,
  MODES,
  TaskGate,
  OMEGA_MAX,
  OMEGA_MIN,
  TAU,
  clamp,
  deg,
  dirOf,
  fmt,
  initialFromCurrent,
  orbit,
  periodOf,
  pzCurve,
  rad,
  readouts,
  taskDone,
  tMaxOf,
  toPixels,
  unproject,
  wrapPhi,
  type AxisDir,
  type Mode,
  type Physics,
  type Vec3,
  type ViewAngles,
} from './bloch-model';

export interface BlochSphereProps {
  id: string;
  mode?: Mode;
  presets?: string[];
  theta?: number;
  phi?: number;
  axis?: AxisDir | null;
  showAxes?: boolean;
  fieldTheta?: number;
  omega?: number;
  t?: number;
  playing?: boolean;
  r?: number;
  tasks?: string[];
}

interface State extends Physics {
  axis: AxisDir | null;
  showAxes: boolean;
  playing: boolean;
}

const isMode = (v: unknown): v is Mode => typeof v === 'string' && (MODES as string[]).includes(v);
const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const isAxis = (v: unknown): v is AxisDir => !!v && typeof v === 'object' && num((v as AxisDir).theta) && num((v as AxisDir).phi);

function norm(s: State): State {
  const omega = clamp(s.omega, OMEGA_MIN, OMEGA_MAX);
  return {
    ...s,
    theta: clamp(s.theta, 0, Math.PI),
    phi: wrapPhi(s.phi),
    r: clamp(s.r, 0, 1),
    fieldTheta: clamp(s.fieldTheta, 0, Math.PI),
    omega,
    t: clamp(s.t, 0, tMaxOf(omega)),
    axis: s.axis ? { theta: clamp(s.axis.theta, 0, Math.PI), phi: wrapPhi(s.axis.phi) } : null,
    playing: s.playing && s.mode === 'precess',
  };
}

const fresh = (p: BlochSphereProps): State => {
  const mode = isMode(p.mode) ? p.mode : 'state';
  return norm({
    mode,
    theta: num(p.theta) ? p.theta : mode === 'precess' ? Math.PI / 2 : Math.PI / 3,
    phi: num(p.phi) ? p.phi : mode === 'precess' ? 0 : Math.PI / 4,
    r: num(p.r) ? p.r : mode === 'mixed' ? 0.6 : 1,
    fieldTheta: num(p.fieldTheta) ? p.fieldTheta : 0,
    omega: num(p.omega) ? p.omega : 1,
    t: num(p.t) ? p.t : 0,
    axis: isAxis(p.axis) ? p.axis : null,
    showAxes: p.showAxes !== false,
    playing: p.playing === true,
  });
};

function applyStep(prev: State, st: StepState): State {
  const next = { ...prev };
  if (isMode(st.mode)) next.mode = st.mode;
  if (num(st.theta)) next.theta = st.theta;
  if (num(st.phi)) next.phi = st.phi;
  if (num(st.r)) next.r = st.r;
  if (num(st.fieldTheta)) next.fieldTheta = st.fieldTheta;
  if (num(st.omega)) next.omega = st.omega;
  if (num(st.t)) next.t = st.t;
  if ('axis' in st) next.axis = isAxis(st.axis) ? st.axis : null;
  if (typeof st.showAxes === 'boolean') next.showAxes = st.showAxes;
  if (typeof st.playing === 'boolean') next.playing = st.playing;
  return norm(next);
}

const keyOf = (s: State) =>
  [s.mode, s.theta.toFixed(6), s.phi.toFixed(6), s.r.toFixed(4), s.fieldTheta.toFixed(6), s.omega.toFixed(4), s.t.toFixed(4), s.axis ? `${s.axis.theta.toFixed(6)},${s.axis.phi.toFixed(6)}` : '-'].join('|');

const MODE_LABEL: Record<Mode, string> = { state: 'מצב', precess: 'פרסציה', mixed: 'מצב מעורב' };

const TASK_LABEL: Record<string, string> = {
  equator: `הזיזו את הווקטור עד ש-${iso('P(+z) = 0.5')} (בתוך ${iso('±0.01')}): איפה על הכדור נמצאים כל המצבים האלה?`,
  'along-x': `כוונו את הווקטור לכיוון החיובי של ציר ${iso('x')} (בתוך ${iso('2°')}): זה המצב ${iso('Sx = +ħ/2')}.`,
  'robertson-equal': `מצאו מצב עם ${iso('⟨Sz⟩ ≠ 0')} שבו ${iso('ΔSx·ΔSy')} שווה לחסם של רוברטסון (בתוך ${iso('1%')}).`,
  'full-flip': `במצב פרסציה: הטו את השדה והשיגו ${iso('P(−z) > 0.99')}.`,
  'maximally-mixed': `הקטינו את אורך הווקטור עד ${iso('r < 0.02')}: המצב המעורב המרבי.`,
};

// ----- layout (CSS px)

interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}
const BARS_H = 138;
const PLOT_H = 132;
const NARROW_W = 560;
const TOOLS_H = 50;

function aspectOf(w: number, precess: boolean): number {
  if (w >= NARROW_W) return 1.65;
  return w / (0.8 * w + BARS_H + (precess ? PLOT_H + 8 : 0));
}

function layout(w: number, h: number, precess: boolean): { sphere: Rect; bars: Rect; plot: Rect | null } {
  if (w >= NARROW_W) {
    const sw = Math.round(w * 0.54);
    const x = sw + 6;
    const cw = w - x - 10;
    return {
      sphere: { x: 0, y: 0, w: sw, h },
      // the ↺ and ⛶ buttons sit in the top-right corner of the stage: start below them
      bars: { x, y: TOOLS_H, w: cw, h: BARS_H },
      plot: precess ? { x, y: TOOLS_H + BARS_H + 6, w: cw, h: Math.max(80, h - TOOLS_H - BARS_H - 12) } : null,
    };
  }
  const sh = Math.round(0.8 * w);
  return {
    sphere: { x: 0, y: 0, w, h: sh },
    bars: { x: 8, y: sh, w: w - 16, h: BARS_H },
    plot: precess ? { x: 0, y: sh + BARS_H + 8, w, h: PLOT_H } : null,
  };
}

// ----- canvas text

interface TextOpts {
  align?: CanvasTextAlign;
  color?: string;
  size?: number;
  weight?: number | string;
  dir?: 'ltr' | 'rtl';
  base?: CanvasTextBaseline;
  italic?: boolean;
  plate?: string;
}
function text(ctx: CanvasRenderingContext2D, c: Palette, s: string, x: number, y: number, o: TextOpts = {}) {
  ctx.save();
  ctx.font = `${o.italic ? 'italic ' : ''}${o.weight ?? 500} ${o.size ?? 11}px ${c.fontUi}`;
  ctx.direction = o.dir ?? 'ltr';
  ctx.textAlign = o.align ?? 'left';
  ctx.textBaseline = o.base ?? 'alphabetic';
  if (o.plate) {
    const w = ctx.measureText(s).width;
    const x0 = o.align === 'right' ? x - w : o.align === 'center' ? x - w / 2 : x;
    ctx.fillStyle = o.plate;
    ctx.fillRect(x0 - 2, y - (o.size ?? 11) - 1, w + 4, (o.size ?? 11) + 5);
  }
  ctx.fillStyle = o.color ?? c.ink;
  ctx.fillText(s, x, y);
  ctx.restore();
}

function useWidth(): [{ current: HTMLDivElement | null }, number] {
  const ref = useRef<HTMLDivElement | null>(null);
  const [w, setW] = useState(640);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(Math.round(el.getBoundingClientRect().width)));
    ro.observe(el);
    setW(Math.round(el.getBoundingClientRect().width));
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

export default function BlochSphere(props: BlochSphereProps) {
  const [s, setS] = useState<State>(() => fresh(props));
  const [view, setView] = useState<ViewAngles>(DEFAULT_VIEW);
  const [live, setLive] = useState('');
  const [wrap, boxW] = useWidth();
  const sRef = useRef(s);
  sRef.current = s;
  const viewRef = useRef(view);
  viewRef.current = view;
  const gate = useRef(new TaskGate()).current;
  const drag = useRef<null | { kind: 'tip' | 'view'; x: number; y: number }>(null);
  const geo = useRef({ cx: 0, cy: 0, R: 1, tip: { x: 0, y: 0, depth: 1 } });

  const narrow = boxW < NARROW_W;
  const precess = s.mode === 'precess';
  const ro = readouts(s, s.axis);
  const tasks: TaskDef[] = (props.tasks ?? []).map((id) => ({ id, label: <MathText text={TASK_LABEL[id] ?? id} /> }));

  const checkTasks = (next: State, only?: string) => {
    const r = readouts(next, next.axis);
    for (const id of props.tasks ?? []) {
      if (only && id !== only) continue;
      if (gate.allows(id, next) && taskDone(id, next, r)) markTask(`${props.id}:${id}`);
    }
  };

  /** The learner's own change: the only path that can tick a task (see the header). */
  const userSet = (raw: State) => {
    const prev = sRef.current;
    const next = norm(raw);
    sRef.current = next;
    setS(next);
    gate.learner(prev, next);
    if (keyOf(next) !== keyOf(prev)) checkTasks(next);
  };

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        setS((prev) => {
          const next = applyStep(prev, st);
          gate.step(next);
          return next;
        });
      }),
    [props.id],
  );

  // the clock
  useEffect(() => {
    if (!s.playing || s.mode !== 'precess') return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      raf = requestAnimationFrame(tick);
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      if (!motionAllowed()) return;
      const cur = sRef.current;
      const tm = tMaxOf(cur.omega);
      let t = cur.t + dt;
      if (t > tm) t -= tm;
      const next = { ...cur, t };
      sRef.current = next;
      setS(next);
      checkTasks(next, 'full-flip');
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [s.playing, s.mode]);

  useEffect(() => {
    const id = setTimeout(() => {
      const parts = [
        `${MODE_LABEL[s.mode]}.`,
        iso(`θ = ${fmt(deg(ro.theta), 0)}°`),
        iso(`φ = ${fmt(deg(ro.phi), 0)}°`),
        `${iso(`P(+${s.axis ? 'n' : 'z'}) = ${fmt(ro.Pplus)}`)}.`,
        iso(`⟨Sx⟩ = ${fmt(ro.Sx)}`),
        iso(`⟨Sy⟩ = ${fmt(ro.Sy)}`),
        `${iso(`⟨Sz⟩ = ${fmt(ro.Sz)}`)}.`,
        `${iso(`ΔSx·ΔSy = ${fmt(ro.uncert)} ≥ ${fmt(ro.bound)}`)}.`,
      ];
      if (precess) parts.push(iso(`t = ${fmt(s.t, 2)}`), iso(`P(−z) = ${fmt(ro.Pflip)}`));
      if (s.mode === 'mixed') parts.push(iso(`Trρ² = ${fmt(ro.purity)}`));
      setLive(parts.join(' '));
    }, 300);
    return () => clearTimeout(id);
  }, [s, view]);

  // heavy engine curves, recomputed only when their inputs change
  const orbitPts = useMemo(() => (precess ? orbit(s, 96) : []), [precess, s.theta, s.phi, s.fieldTheta, s.omega]);
  const pz = useMemo(() => (precess ? pzCurve(s, 240) : null), [precess, s.theta, s.phi, s.fieldTheta, s.omega]);

  // ----- drawing
  const draw = ({ ctx, view: cv, palette: col }: FrameInfo) => {
    const L = layout(cv.w, cv.h, precess);
    const sp = L.sphere;
    const small = cv.w < 420;
    const R = Math.max(40, Math.min(sp.w / 2 - (small ? 26 : 36), sp.h / 2 - 24));
    const cx = sp.x + sp.w / 2;
    const cy = sp.y + sp.h / 2 + 2;
    const V = viewRef.current;
    const P = (p: Vec3) => toPixels(V, p, cx, cy, R);
    const v = ro.v;
    const grid = { ...col, rule: withAlpha(col.ink3, 0.18) };

    // ----- great circles: far side dashed and faint, near side solid
    const circle = (f: (u: number) => Vec3) => {
      const N = 120;
      const pts = Array.from({ length: N + 1 }, (_, i) => P(f((TAU * i) / N)));
      for (const front of [false, true]) {
        ctx.save();
        ctx.strokeStyle = withAlpha(col.ink3, front ? 0.7 : 0.4);
        ctx.lineWidth = front ? 1.1 : 1;
        ctx.setLineDash(front ? [] : [3, 4]);
        ctx.beginPath();
        for (let i = 0; i < N; i++) {
          const a = pts[i]!;
          const b = pts[i + 1]!;
          if ((a.depth + b.depth >= 0) !== front) continue;
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
        }
        ctx.stroke();
        ctx.restore();
      }
    };
    ctx.save();
    ctx.fillStyle = withAlpha(col.paper2, 0.5);
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, TAU);
    ctx.fill();
    ctx.restore();
    circle((u) => [Math.cos(u), Math.sin(u), 0]);
    circle((u) => [Math.cos(u), 0, Math.sin(u)]);
    circle((u) => [0, Math.cos(u), Math.sin(u)]);
    ctx.save();
    ctx.strokeStyle = col.ink2;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, TAU);
    ctx.stroke();
    ctx.restore();

    // ----- axes
    if (s.showAxes) {
      const ends: [string, Vec3][] = [
        ['x', [1, 0, 0]],
        ['y', [0, 1, 0]],
        ['z', [0, 0, 1]],
      ];
      for (const [name, e] of ends) {
        const o = P([0, 0, 0]);
        const neg = P([-e[0], -e[1], -e[2]]);
        ctx.save();
        ctx.strokeStyle = withAlpha(col.ink2, 0.5);
        ctx.lineWidth = 1.2;
        ctx.setLineDash([2, 4]);
        ctx.beginPath();
        ctx.moveTo(o.x, o.y);
        ctx.lineTo(neg.x, neg.y);
        ctx.stroke();
        ctx.restore();
        const tipA = P([e[0] * 1.22, e[1] * 1.22, e[2] * 1.22]);
        arrow(ctx, o.x, o.y, tipA.x, tipA.y, { color: col.ink2, width: 1.5, head: 8 });
        const lab = P([e[0] * 1.38, e[1] * 1.38, e[2] * 1.38]);
        text(ctx, col, name, lab.x, lab.y, { align: 'center', base: 'middle', size: 15, italic: true, weight: 600, color: col.ink });
      }
    }

    // ----- precession: the cone, the orbit of the tip, the field
    if (precess && orbitPts.length > 0) {
      const o = P([0, 0, 0]);
      const px = orbitPts.map(P);
      ctx.save();
      ctx.strokeStyle = withAlpha(col.classical, 0.35);
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 4]);
      for (let i = 0; i < px.length - 1; i += 12) {
        ctx.beginPath();
        ctx.moveTo(o.x, o.y);
        ctx.lineTo(px[i]!.x, px[i]!.y);
        ctx.stroke();
      }
      ctx.restore();
      for (const front of [false, true]) {
        ctx.save();
        ctx.strokeStyle = withAlpha(col.classical, front ? 1 : 0.4);
        ctx.lineWidth = front ? 2.2 : 1.6;
        ctx.setLineDash([1.5, 4]);
        ctx.lineCap = 'round';
        ctx.beginPath();
        for (let i = 0; i < px.length - 1; i++) {
          if ((px[i]!.depth + px[i + 1]!.depth >= 0) !== front) continue;
          ctx.moveTo(px[i]!.x, px[i]!.y);
          ctx.lineTo(px[i + 1]!.x, px[i + 1]!.y);
        }
        ctx.stroke();
        ctx.restore();
      }
      const nb = dirOf(s.fieldTheta, 0);
      const fe = P([nb[0] * 1.5, nb[1] * 1.5, nb[2] * 1.5]);
      arrow(ctx, o.x, o.y, fe.x, fe.y, { color: col.level, width: 2.6, head: 10 });
      const fl = P([nb[0] * 1.64, nb[1] * 1.64, nb[2] * 1.64]);
      text(ctx, col, 'B', fl.x, fl.y, { align: 'center', base: 'middle', size: 14, weight: 700, color: col.level });
    }

    // ----- the measurement axis n̂
    if (s.axis) {
      const n = dirOf(s.axis.theta, s.axis.phi);
      const a = P([-n[0] * 1.15, -n[1] * 1.15, -n[2] * 1.15]);
      const b = P([n[0] * 1.15, n[1] * 1.15, n[2] * 1.15]);
      ctx.save();
      ctx.strokeStyle = col.eps;
      ctx.lineWidth = 2.4;
      ctx.setLineDash([7, 5]);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
      ctx.restore();
      const plus = P(n);
      const minus = P([-n[0], -n[1], -n[2]]);
      for (const [p, filled] of [[plus, true], [minus, false]] as const) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(p.x, p.y, 4.5, 0, TAU);
        ctx.fillStyle = filled ? col.eps : col.paper;
        ctx.fill();
        ctx.strokeStyle = col.eps;
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.restore();
      }
      const lp = P([n[0] * 1.3, n[1] * 1.3, n[2] * 1.3]);
      const lm = P([-n[0] * 1.3, -n[1] * 1.3, -n[2] * 1.3]);
      text(ctx, col, '+n̂', lp.x, lp.y, { align: 'center', base: 'middle', weight: 700, size: 13, color: col.eps });
      text(ctx, col, '−n̂', lm.x, lm.y, { align: 'center', base: 'middle', weight: 700, size: 13, color: col.eps });
    }

    // ----- the shadow of the vector on the xy-plane
    const o = P([0, 0, 0]);
    const tip = P(v);
    if (Math.hypot(v[0], v[1]) > 0.02 && Math.abs(v[2]) > 0.02) {
      const foot = P([v[0], v[1], 0]);
      ctx.save();
      ctx.strokeStyle = withAlpha(col.ink2, 0.7);
      ctx.lineWidth = 1.2;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(o.x, o.y);
      ctx.lineTo(foot.x, foot.y);
      ctx.lineTo(tip.x, tip.y);
      ctx.stroke();
      ctx.restore();
    }

    // ----- the Bloch vector and its handle
    if (ro.r > 1e-6) {
      arrow(ctx, o.x, o.y, tip.x, tip.y, { color: col.curve, width: 3.6, head: 13 });
    }
    ctx.save();
    ctx.beginPath();
    ctx.arc(tip.x, tip.y, 6.5, 0, TAU);
    ctx.fillStyle = col.curve;
    ctx.fill();
    ctx.strokeStyle = col.paper;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(tip.x, tip.y, 12, 0, TAU);
    ctx.strokeStyle = withAlpha(col.curve, 0.45);
    ctx.lineWidth = 1.4;
    ctx.setLineDash([3, 3]);
    ctx.stroke();
    ctx.restore();
    geo.current = { cx, cy, R, tip };

    // ----- legend (a line sample and a word for each thing drawn, never colour alone)
    const items: [string, string, number[], number][] = [['הווקטור של המצב', col.curve, [], 3.4]];
    if (s.axis) items.push(['ציר המדידה', col.eps, [7, 5], 2.4]);
    if (precess) {
      items.push(['השדה B', col.level, [], 2.6]);
      items.push(['מסלול הקצה', col.classical, [1.5, 4], 2.2]);
    }
    items.forEach(([label, color, dash, w], i) => {
      const y = sp.y + 14 + i * 16;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = w;
      ctx.setLineDash(dash);
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(sp.x + 6, y - 4);
      ctx.lineTo(sp.x + 28, y - 4);
      ctx.stroke();
      ctx.restore();
      text(ctx, col, label, sp.x + 33, y, { dir: 'rtl', align: 'left', size: 11, color: col.ink2 });
    });
    if (!small || !precess) text(ctx, col, 'גררו את הקצה לשינוי המצב, ואת הרקע לסיבוב המבט', sp.x + sp.w / 2, sp.y + sp.h - 5, { dir: 'rtl', align: 'center', size: 10, color: col.ink3 });

    // ================= bars
    {
      const b = L.bars;
      const x0 = b.x + 44;
      const x1 = b.x + b.w - 46;
      const track = x1 - x0;
      const nTag = s.axis ? 'n̂' : 'z';
      let y = b.y;
      text(ctx, col, 'הסתברויות', b.x + b.w, y + 11, { dir: 'rtl', align: 'right', size: 11, weight: 700, color: col.ink2 });
      y += 16;
      const row = (label: string, val: number, lo: number, color: string, fill: string, valueText: string) => {
        ctx.save();
        ctx.fillStyle = withAlpha(col.ink3, 0.12);
        ctx.fillRect(x0, y + 2, track, 14);
        const zero = x0 + (track * (0 - lo)) / (1 - lo);
        const px = x0 + (track * (val - lo)) / (1 - lo);
        ctx.fillStyle = fill;
        ctx.fillRect(Math.min(zero, px), y + 2, Math.max(1, Math.abs(px - zero)), 14);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.6;
        ctx.strokeRect(Math.min(zero, px), y + 2, Math.max(1, Math.abs(px - zero)), 14);
        if (lo < 0) {
          ctx.strokeStyle = col.ink2;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(zero, y);
          ctx.lineTo(zero, y + 18);
          ctx.stroke();
        }
        ctx.restore();
        text(ctx, col, label, b.x, y + 14, { size: 11, weight: 600 });
        text(ctx, col, valueText, x1 + 6, y + 14, { size: 11, weight: 600 });
        y += 20;
      };
      row(`P(+${nTag})`, ro.Pplus, 0, col.density, col.densityFill, fmt(ro.Pplus));
      row(`P(−${nTag})`, ro.Pminus, 0, col.density, col.densityFill, fmt(ro.Pminus));
      y += 4;
      text(ctx, col, 'ערך תצפית של הספין, ביחידות ħ/2', b.x + b.w, y + 11, { dir: 'rtl', align: 'right', size: 11, weight: 700, color: col.ink2 });
      y += 16;
      const sc = withAlpha(col.psiRe, 0.35);
      row('⟨Sx⟩', ro.Sx, -1, col.psiRe, sc, fmt(ro.Sx));
      row('⟨Sy⟩', ro.Sy, -1, col.psiRe, sc, fmt(ro.Sy));
      row('⟨Sz⟩', ro.Sz, -1, col.psiRe, sc, fmt(ro.Sz));
    }

    // ================= P(+z)(t)
    if (L.plot && pz) {
      const pr = L.plot;
      const tMax = tMaxOf(s.omega);
      const box = insetBox(pr, { l: 34, r: 14, t: 18, b: 24 });
      const plot = makePlot(
        box,
        { min: 0, max: tMax, ticks: niceTicks(0, tMax, narrow ? 4 : 5), format: (x) => fmt(x, 0) },
        { min: 0, max: 1, ticks: [0, 0.5, 1], format: (x) => fmt(x, 1) },
      );
      drawAxes(ctx, plot, grid);
      text(ctx, col, 'P(+z)(t)', box.x, box.y - 6, { size: 11, weight: 700 });
      text(ctx, col, 't', box.x + box.w, box.y + box.h - 4, { align: 'right', italic: true, color: col.ink2 });
      ctx.save();
      ctx.beginPath();
      ctx.rect(box.x, box.y - 2, box.w, box.h + 4);
      ctx.clip();
      ctx.strokeStyle = col.psiRe;
      ctx.lineWidth = 2.2;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      pz.t.forEach((tt, i) => (i === 0 ? ctx.moveTo(plot.px(tt), plot.py(pz.p[i]!)) : ctx.lineTo(plot.px(tt), plot.py(pz.p[i]!))));
      ctx.stroke();
      ctx.restore();
      const mx = plot.px(s.t);
      ctx.save();
      ctx.strokeStyle = col.ink2;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(mx, box.y);
      ctx.lineTo(mx, box.y + box.h);
      ctx.stroke();
      ctx.restore();
      const pzNow = (1 + ro.Sz) / 2;
      ctx.save();
      ctx.beginPath();
      ctx.arc(mx, plot.py(pzNow), 5, 0, TAU);
      ctx.fillStyle = col.curve;
      ctx.fill();
      ctx.strokeStyle = col.paper;
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.restore();
    }
  };

  const { canvasRef, invalidate } = useFigureCanvas(draw, { worldWidth: 1.65, worldHeight: 1, animate: false });
  useEffect(invalidate, [s, view, boxW, orbitPts, pz]);

  // ----- pointer: drag the tip (sets θ, φ) or the background (turns the view)
  const local = (e: PointerEvent) => {
    const r = (e.currentTarget as HTMLCanvasElement).getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  const setFromPoint = (e: PointerEvent) => {
    const { cx, cy, R, tip } = geo.current;
    const p = local(e);
    const cur = sRef.current;
    const sc = cur.mode === 'mixed' ? Math.max(0.05, cur.r) : 1;
    const q = unproject(viewRef.current, (p.x - cx) / (R * sc), -(p.y - cy) / (R * sc), tip.depth >= 0);
    if (cur.mode === 'precess') {
      const init = initialFromCurrent(cur, q);
      userSet({ ...cur, theta: init.theta, phi: init.phi });
    } else {
      const a = blochAngles(q);
      userSet({ ...cur, theta: a.theta, phi: a.phi });
    }
  };
  const onPointerDown = (e: PointerEvent) => {
    const p = local(e);
    const { tip } = geo.current;
    const onTip = Math.hypot(p.x - tip.x, p.y - tip.y) <= 22;
    drag.current = { kind: onTip ? 'tip' : 'view', x: p.x, y: p.y };
    (e.currentTarget as HTMLCanvasElement).setPointerCapture?.(e.pointerId);
    if (onTip) setFromPoint(e);
  };
  const onPointerMove = (e: PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    if (d.kind === 'tip') {
      setFromPoint(e);
      return;
    }
    const p = local(e);
    const dx = p.x - d.x;
    const dy = p.y - d.y;
    d.x = p.x;
    d.y = p.y;
    setView((v) => ({ az: v.az - dx * 0.008, el: clamp(v.el + dy * 0.008, -EL_LIMIT, EL_LIMIT) }));
  };
  const onPointerUp = () => {
    drag.current = null;
  };
  const onKeyDown = (e: KeyboardEvent) => {
    const k = e.key;
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(k)) return;
    e.preventDefault();
    if (e.altKey) {
      const d = 0.1;
      setView((v) => ({
        az: v.az + (k === 'ArrowLeft' ? d : k === 'ArrowRight' ? -d : 0),
        el: clamp(v.el + (k === 'ArrowUp' ? -d : k === 'ArrowDown' ? d : 0), -EL_LIMIT, EL_LIMIT),
      }));
      return;
    }
    const step = rad(e.shiftKey ? 30 : 5);
    const cur = sRef.current;
    if (k === 'ArrowLeft') userSet({ ...cur, phi: cur.phi - step });
    else if (k === 'ArrowRight') userSet({ ...cur, phi: cur.phi + step });
    else if (k === 'ArrowUp') userSet({ ...cur, theta: cur.theta - step });
    else userSet({ ...cur, theta: cur.theta + step });
  };

  // ----- read-outs
  const out = (name: string, lead: string, shown: string, value: number, extra: Record<string, string> = {}, tail?: ComponentChildren) => (
    <span data-readout={name} dir="ltr" {...extra}>
      <M>{lead}</M>{' '}
      <b class="q">
        <span data-value data-num={String(value)}>
          <M>{shown}</M>
        </span>
      </b>
      {tail && <M>{tail}</M>}
    </span>
  );
  const nTag = s.axis ? 'n̂' : 'z';
  const readout = (
    <>
      {out('theta', 'θ =', `${fmt(deg(ro.theta), 0)}°`, deg(ro.theta))}
      {out('phi', 'φ =', `${fmt(deg(ro.phi), 0)}°`, deg(ro.phi))}
      {s.mode === 'mixed' && out('r', 'r =', fmt(ro.r, 2), ro.r)}
      {out('Pplus', `P(+${nTag}) =`, fmt(ro.Pplus), ro.Pplus)}
      {out('Pminus', `P(−${nTag}) =`, fmt(ro.Pminus), ro.Pminus)}
      {out('Sx', '⟨Sx⟩ =', fmt(ro.Sx), ro.Sx, {}, <> ħ/2</>)}
      {out('Sy', '⟨Sy⟩ =', fmt(ro.Sy), ro.Sy, {}, <> ħ/2</>)}
      {out('Sz', '⟨Sz⟩ =', fmt(ro.Sz), ro.Sz, {}, <> ħ/2</>)}
      {out('uncert', 'ΔSx·ΔSy =', fmt(ro.uncert), ro.uncert, { 'data-bound': String(ro.bound) })}
      {out('bound', '≥ ½|⟨[Sx, Sy]⟩| =', fmt(ro.bound), ro.bound, {}, <> (ħ/2)²</>)}
      {precess && out('t', 't =', fmt(s.t, 2), s.t, { 'data-period': String(periodOf(s.omega)) })}
      {precess && out('Pflip', 'P(−z) =', fmt(ro.Pflip), ro.Pflip)}
      {s.mode === 'mixed' && out('purity', 'Trρ² =', fmt(ro.purity), ro.purity)}
    </>
  );

  const offered = (props.presets ?? MODES).filter(isMode);
  const setMode = (mode: Mode) => {
    if (mode === s.mode) return;
    const r = mode === 'mixed' && s.r > 0.999 ? 0.6 : s.r;
    userSet({ ...s, mode, r, playing: false });
  };

  return (
    <div ref={wrap}>
      <SimShell
        fig={props.id}
        label={`איור חי: כדור בלוך של ספין חצי, ${MODE_LABEL[s.mode]}. θ = ${fmt(deg(ro.theta), 0)} מעלות, φ = ${fmt(deg(ro.phi), 0)} מעלות; P(+${nTag}) = ${fmt(ro.Pplus)}; ⟨Sx⟩ = ${fmt(ro.Sx)}, ⟨Sy⟩ = ${fmt(ro.Sy)}, ⟨Sz⟩ = ${fmt(ro.Sz)} ביחידות ħ/2. במקלדת: חצים משנים את θ ו-φ, Alt וחצים מסובבים את המבט.`}
        canvasRef={canvasRef}
        aspect={aspectOf(boxW, precess)}
        live={live}
        tasks={tasks}
        cursor="grab"
        onKeyDown={onKeyDown}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onReset={() => {
          const f = fresh(props);
          sRef.current = f;
          setS(f);
          setView(DEFAULT_VIEW);
          gate.reset();
          setLive('האיור אופס.');
        }}
        readout={readout}
        controls={
          <>
            {offered.length > 1 && (
              <div class="group" role="group" aria-label="סוג המצב">
                {offered.map((m) => (
                  <Toggle key={m} label={MODE_LABEL[m]} on={s.mode === m} onChange={() => setMode(m)} />
                ))}
              </div>
            )}
            <div class="group">
              <Toggle label="צירים" on={s.showAxes} onChange={(v) => userSet({ ...s, showAxes: v })} />
              <Toggle label="ציר מדידה" on={s.axis !== null} onChange={(v) => userSet({ ...s, axis: v ? (s.axis ?? { theta: Math.PI / 2, phi: 0 }) : null })} />
              {precess && (
                <Toggle label={s.playing ? '⏸ עצירה' : '▶ הפעלה'} on={s.playing} onChange={(v) => userSet({ ...s, playing: v })} />
              )}
            </div>
            <WideSlider
              label={precess ? 'θ: הזווית הקוטבית של המצב ההתחלתי' : 'θ: הזווית מציר z'}
              value={Math.round(deg(s.theta))}
              min={0}
              max={180}
              step={1}
              format={(x) => `${x}°`}
              onChange={(x) => userSet({ ...s, theta: rad(x) })}
            />
            <WideSlider
              label={precess ? 'φ: הזווית האזימוטלית של המצב ההתחלתי' : 'φ: הזווית האזימוטלית'}
              value={Math.round(deg(s.phi)) % 360}
              min={0}
              max={359}
              step={1}
              format={(x) => `${x}°`}
              onChange={(x) => userSet({ ...s, phi: rad(x) })}
            />
            {s.mode === 'mixed' && (
              <WideSlider label="r: אורך וקטור בלוך" value={s.r} min={0} max={1} step={0.01} format={(x) => fmt(x, 2)} onChange={(x) => userSet({ ...s, r: x })} />
            )}
            {precess && (
              <>
                <WideSlider
                  label="θ_B: זווית השדה מציר z"
                  value={Math.round(deg(s.fieldTheta))}
                  min={0}
                  max={180}
                  step={1}
                  format={(x) => `${x}°`}
                  onChange={(x) => userSet({ ...s, fieldTheta: rad(x) })}
                />
                <WideSlider label="ω: תדירות לרמור" value={s.omega} min={OMEGA_MIN} max={OMEGA_MAX} step={0.05} format={(x) => fmt(x, 2)} onChange={(x) => userSet({ ...s, omega: x })} />
                <WideSlider label="t: הזמן" value={s.t} min={0} max={tMaxOf(s.omega)} step={0.01} format={(x) => fmt(x, 2)} onChange={(x) => userSet({ ...s, t: x, playing: false })} />
              </>
            )}
            {s.axis && (
              <>
                <WideSlider
                  label="θ של ציר המדידה"
                  value={Math.round(deg(s.axis.theta))}
                  min={0}
                  max={180}
                  step={1}
                  format={(x) => `${x}°`}
                  onChange={(x) => userSet({ ...s, axis: { theta: rad(x), phi: s.axis!.phi } })}
                />
                <WideSlider
                  label="φ של ציר המדידה"
                  value={Math.round(deg(s.axis.phi)) % 360}
                  min={0}
                  max={359}
                  step={1}
                  format={(x) => `${x}°`}
                  onChange={(x) => userSet({ ...s, axis: { theta: s.axis!.theta, phi: rad(x) } })}
                />
              </>
            )}
          </>
        }
      />
    </div>
  );
}
