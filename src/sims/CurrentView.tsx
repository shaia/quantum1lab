/**
 * CurrentView: 1D wave function ψ(x, t) and its probability current j(x) = (ħ/m) Im(ψ* ψ') (lesson 6.1).
 * Two stacked panels on the same x axis ([-6, 6] for plane/standing/counter, [-2, 2] for evanescent):
 *   Top:    Re ψ (solid `psiRe`), Im ψ (dashed `psiIm`), |ψ|² (`density` over `densityFill`), with legend.
 *   Bottom: probability current j(x) (thick solid curve, shaded to zero, horizontal directional arrows showing
 *           sign and magnitude of flow, and a zero reference line). Closed forms verified against `probabilityCurrent`
 *           from `src/physics/scatter.ts` in unit tests.
 *
 * UNITS  ħ = m = 1: x in L₀, k and κ in 1/L₀, t in mL₀²/ħ, j in ħ/(mL₀²).
 *
 * PRESETS
 *   plane       ψ(x, t) = A e^{i(kx − ωt)},                  ω = k²/2,  j = kA²
 *   standing    ψ(x, t) = A e^{i(φ − ωt)} cos(kx),           ω = k²/2,  j = 0 for every global phase φ
 *   counter     ψ(x, t) = (A e^{ikx} + B e^{−ikx}) e^{−iωt}, ω = k²/2,  j = k(A² − B²) (flat despite fringes)
 *   evanescent  ψ(x)    = C e^{−κx} + D e^{iθ} e^{κx},       static,    j = 2κCD sin(θ) (constant in x)
 *
 * PROPS (all optional; `id` is added by Spread; all except `presets`, `tasks` are step keys)
 *   preset   'plane' | 'standing' | 'counter' | 'evanescent' (default 'plane')                 (step)
 *   presets  preset chips offered (default all four; 0 or 1: no chips)
 *   k        −4 … 4, step 0.1, default 2                                                       (step)
 *   A        0 … 2, step 0.05, default 1                                                       (step)
 *   B        0 … 2, step 0.05, default 0.5                                                     (step)
 *   phi      0 … 2π rad (slider in degrees 0° … 360°), default 0 (standing only)               (step)
 *   kappa    0.2 … 2.0, step 0.05, default 0.8 (evanescent only)                               (step)
 *   C        0.2 … 1.5, step 0.05, default 1 (evanescent only)                                 (step)
 *   D        0 … 1.5, step 0.05, default 0 (evanescent only)                                   (step)
 *   theta    −π … π rad (slider in degrees −180° … 180°), default π/2 (evanescent only)        (step)
 *   show     'reim' | 'density' | 'both' (default 'both')                                      (step)
 *   t        0 … 4π, default 0                                                                 (step)
 *   playing  boolean, default false (active on plane/standing/counter, disabled on evanescent) (step)
 *   tasks    task ids below
 *
 * READ-OUTS  data-readout="<key>", [data-value] formatted text, [data-num] raw number:
 *   j        exact probability current
 *   rho      |ψ(0)|²
 *   vg, vph  plane only: j/ρ = k and ω/k = k/2
 *   jinc, jref, R  counter only, when A > 0: kA², −kB², (B/A)²
 *   t        plane, standing, counter
 *
 * TASKS (learner action only, via CurrentGate; key `<id>:<task>`)
 *   cancel-current   counter: change A or B so |j| ≤ 0.05 with A ≥ 0.3 and |k| ≥ 0.3
 *   reverse-current  plane or counter: change k, A, or B so j ≤ −0.5
 *   evanescent-flow  evanescent: change D or θ so |j| ≥ 0.5
 *   global-phase     standing: change φ by at least 0.5 rad from its last reset/step value
 */

import type { ComponentChildren } from 'preact';
import { useEffect, useRef, useState } from 'preact/hooks';
import { motionAllowed } from '~/progress/settings';
import { markTask } from '~/progress/store';
import { subscribeSteps, type StepState } from '~/ui/steps';
import { useFigureCanvas, type FrameInfo, type Palette } from './core/canvas';
import { sci } from './core/format';
import { withAlpha } from './core/ink';
import { iso } from './core/iso';
import { M, MathText } from './core/MathText';
import { drawAxes, makePlot, niceTicks, type Box } from './core/plot';
import SimShell, { Toggle, WideSlider, type TaskDef } from './core/SimShell';
import {
  A_RANGE,
  B_RANGE,
  C_RANGE,
  CurrentGate,
  DEFAULT_STATE,
  D_RANGE,
  KAPPA_RANGE,
  K_RANGE,
  PRESETS,
  SHOWS,
  TASK_IDS,
  T_MAX,
  T_STEP,
  clamp,
  clampState,
  degToRad,
  fmt,
  isPreset,
  isShow,
  radToDeg,
  readouts,
  sampleWave,
  taskDone,
  xWindow,
  type Preset,
  type Show,
  type State,
} from './currentview-model';

const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const WIDE_MIN = 540;
/** simulation time advance per wall-clock second (4π cycle in ~10.5 s) */
const PLAY_RATE = 1.2;

export interface CurrentViewProps {
  id: string;
  preset?: Preset;
  presets?: string[];
  k?: number;
  A?: number;
  B?: number;
  phi?: number;
  kappa?: number;
  C?: number;
  D?: number;
  theta?: number;
  show?: Show;
  t?: number;
  playing?: boolean;
  tasks?: string[];
}

const fresh = (p: CurrentViewProps): State =>
  clampState({
    preset: isPreset(p.preset) ? p.preset : DEFAULT_STATE.preset,
    k: num(p.k) ? p.k : DEFAULT_STATE.k,
    A: num(p.A) ? p.A : DEFAULT_STATE.A,
    B: num(p.B) ? p.B : DEFAULT_STATE.B,
    phi: num(p.phi) ? p.phi : DEFAULT_STATE.phi,
    kappa: num(p.kappa) ? p.kappa : DEFAULT_STATE.kappa,
    C: num(p.C) ? p.C : DEFAULT_STATE.C,
    D: num(p.D) ? p.D : DEFAULT_STATE.D,
    theta: num(p.theta) ? p.theta : DEFAULT_STATE.theta,
    show: isShow(p.show) ? p.show : DEFAULT_STATE.show,
    t: num(p.t) ? p.t : DEFAULT_STATE.t,
    playing: typeof p.playing === 'boolean' ? p.playing : DEFAULT_STATE.playing,
  });

function applyStep(prev: State, st: StepState): State {
  const n: State = { ...prev };
  if (isPreset(st.preset)) n.preset = st.preset;
  if (num(st.k)) n.k = st.k;
  if (num(st.A)) n.A = st.A;
  if (num(st.B)) n.B = st.B;
  if (num(st.phi)) n.phi = st.phi;
  if (num(st.kappa)) n.kappa = st.kappa;
  if (num(st.C)) n.C = st.C;
  if (num(st.D)) n.D = st.D;
  if (num(st.theta)) n.theta = st.theta;
  if (isShow(st.show)) n.show = st.show;
  if (num(st.t)) n.t = st.t;
  if (typeof st.playing === 'boolean') n.playing = st.playing;
  return clampState(n);
}

const keyOf = (s: State) =>
  [s.preset, s.k, s.A, s.B, s.phi, s.kappa, s.C, s.D, s.theta, s.show, s.t, s.playing].join('|');

const PRESET_LABEL: Record<Preset, string> = {
  plane: 'גל מישורי',
  standing: 'גל עומד',
  counter: 'צירוף גלים נגדיים',
  evanescent: 'גל דועך',
};

function presetFormula(preset: Preset): ComponentChildren {
  switch (preset) {
    case 'plane':
      return (
        <M>
          ψ(x, t) = A e<sup>i(kx − ωt)</sup>, ω = k²/2
        </M>
      );
    case 'standing':
      return (
        <M>
          ψ(x, t) = A e<sup>i(φ − ωt)</sup> cos(kx), ω = k²/2
        </M>
      );
    case 'counter':
      return (
        <M>
          ψ(x, t) = (A e<sup>ikx</sup> + B e<sup>−ikx</sup>) e<sup>−iωt</sup>, ω = k²/2
        </M>
      );
    case 'evanescent':
      return (
        <M>
          ψ(x) = C e<sup>−κx</sup> + D e<sup>iθ</sup> e<sup>κx</sup>
        </M>
      );
  }
}

const SHOW_LABEL: Record<Show, string> = {
  reim: `${iso('Re ψ')} ו-${iso('Im ψ')}`,
  density: iso('|ψ|²'),
  both: 'שלושתם',
};

const TASK_LABEL: Record<string, string> = {
  'cancel-current': `בצירוף גלים נגדיים (עם ${iso('A ≥ 0.3')} ו-${iso('|k| ≥ 0.3')}): שנו את ${iso('A')} או את ${iso('B')} כך שזרם ההסתברות יתאפס (${iso('|j| ≤ 0.05')}).`,
  'reverse-current': `בגל מישורי או בצירוף גלים נגדיים: שנו את ${iso('k')}, ${iso('A')} או ${iso('B')} כך שהזרם יזרום שמאלה (${iso('j ≤ −0.5')}).`,
  'evanescent-flow': `בגל דועך: שנו את ${iso('D')} או את ${iso('θ')} כך שיווצר זרם הסתברות לא-אפסי (${iso('|j| ≥ 0.5')}).`,
  'global-phase': `בגל עומד: שנו את הפאזה הגלובלית ${iso('φ')} בלפחות ${iso('30°')} (${iso('0.5')} רדיאן) וודאו ש-${iso('j')} נשאר אפס.`,
};

// ----- hooks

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

// ----- drawing helpers

const niceUp = (v: number) => {
  const safe = Math.max(v, 1e-3);
  const pow = 10 ** Math.floor(Math.log10(safe));
  return ([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((f) => f * pow >= safe - 1e-12) ?? 10) * pow;
};

const fmtTick = (v: number): string => {
  if (Math.abs(v) < 1e-10) return '0';
  if (Math.abs(v) >= 1000) return sci(v, 1);
  if (Math.abs(v) >= 10) return String(Math.round(v)).replace('-', '−');
  return String(Math.round(v * 100) / 100).replace('-', '−');
};

function label(
  ctx: CanvasRenderingContext2D,
  col: Palette,
  text: string,
  x: number,
  y: number,
  o: {
    align?: CanvasTextAlign;
    color?: string;
    size?: number;
    weight?: number;
    bg?: boolean;
    dir?: 'ltr' | 'rtl';
  } = {},
) {
  ctx.save();
  ctx.font = `${o.weight ?? 600} ${o.size ?? 11}px ${col.fontUi}`;
  ctx.direction = o.dir ?? 'ltr';
  ctx.textAlign = o.align ?? 'left';
  ctx.textBaseline = 'middle';
  if (o.bg) {
    const w = ctx.measureText(text).width;
    const x0 = o.align === 'center' ? x - w / 2 : o.align === 'right' ? x - w : x;
    ctx.fillStyle = withAlpha(col.paper, 0.85);
    ctx.fillRect(x0 - 3, y - 8, w + 6, 16);
  }
  ctx.fillStyle = o.color ?? col.ink;
  ctx.fillText(text, x, y);
  ctx.restore();
}

function drawFlowArrow(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  len: number,
  dir: 1 | -1,
  color: string,
) {
  const half = len / 2;
  const xStart = cx - dir * half;
  const xTip = cx + dir * half;
  const head = Math.min(9, Math.max(6, len * 0.32));
  const wing = head * 0.52;
  const xBase = xTip - dir * head;

  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2.2;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(xStart, cy);
  ctx.lineTo(xBase, cy);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(xTip, cy);
  ctx.lineTo(xBase, cy - wing);
  ctx.lineTo(xBase, cy + wing);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

export default function CurrentView(props: CurrentViewProps) {
  const [s, setS] = useState<State>(() => fresh(props));
  const [live, setLive] = useState('');
  const [wide, setWide] = useState(false);
  const sRef = useRef(s);
  sRef.current = s;
  const gate = useRef<CurrentGate | null>(null);
  if (!gate.current) {
    gate.current = new CurrentGate(s);
  }
  const motion = useMotion();

  const r = readouts(s);
  const isStatic = s.preset === 'evanescent';
  const tasks: TaskDef[] = (props.tasks ?? [])
    .filter((t) => (TASK_IDS as readonly string[]).includes(t))
    .map((id) => ({ id, label: <MathText text={TASK_LABEL[id] ?? id} /> }));

  /** Learner's own change: the only path that can tick a task. */
  const userSet = (raw: State) => {
    const prev = sRef.current;
    const next = clampState(raw);
    if (keyOf(next) === keyOf(prev)) return;
    sRef.current = next;
    setS(next);
    gate.current!.learner(prev, next);
    const rn = readouts(next);
    const phiAnchor = gate.current!.baseline()?.phi ?? DEFAULT_STATE.phi;
    for (const id of props.tasks ?? []) {
      if (gate.current!.allows(id, next) && taskDone(id, next, rn, { phiAnchor })) {
        markTask(`${props.id}:${id}`);
      }
    }
  };

  // Text steps drive state and reset the task gate baseline; never tick tasks.
  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        setS((prev) => {
          const next = applyStep(prev, st);
          sRef.current = next;
          gate.current!.step(next);
          return next;
        });
      }),
    [props.id],
  );

  // Time evolution rAF loop: respects motionAllowed(), pauses off-screen, checks prev.playing.
  useEffect(() => {
    if (!s.playing || !motion || s.preset === 'evanescent') return;
    let raf = 0;
    let last = performance.now();
    let visible = true;
    const el = canvasRef.current?.closest('.sim') ?? canvasRef.current;
    const io = el ? new IntersectionObserver((es) => (visible = es.some((e) => e.isIntersecting))) : null;
    if (el && io) io.observe(el);
    const tick = (now: number) => {
      raf = requestAnimationFrame(tick);
      const dt = Math.max(0, Math.min(0.05, (now - last) / 1000));
      last = now;
      if (!visible) return;
      setS((prev) => {
        if (!prev.playing || prev.preset === 'evanescent') return prev;
        let t = prev.t + dt * PLAY_RATE;
        if (t > T_MAX) t -= T_MAX;
        const next = { ...prev, t };
        sRef.current = next;
        return next;
      });
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      io?.disconnect();
    };
  }, [s.playing, s.preset, motion]);

  // Screen-reader announcement (debounced, skips high-frequency animation frames).
  useEffect(() => {
    const id = setTimeout(() => {
      setLive(
        [
          `${PRESET_LABEL[s.preset]}.`,
          `זרם הסתברות ${iso(`j = ${fmt(r.j, 3)}`)},`,
          `צפיפות בראשית ${iso(`|ψ(0)|² = ${fmt(r.rho, 3)}`)}.`,
        ].join(' '),
      );
    }, 300);
    return () => clearTimeout(id);
  }, [s.preset, s.k, s.A, s.B, s.phi, s.kappa, s.C, s.D, s.theta, s.show]);

  // ----- drawing
  const draw = ({ ctx, view, palette: col }: FrameInfo) => {
    const narrow = view.w < 460;
    const padL = narrow ? 44 : 52;
    const padR = 14;
    const padT = narrow ? 54 : 38;
    const padB = 30;
    const gap = 44;
    const availH = Math.max(120, view.h - padT - padB - gap);
    const topH = Math.round(availH * 0.56);
    const botH = availH - topH;
    const wBox = Math.max(80, view.w - padL - padR);
    const topBox: Box = { x: padL, y: padT, w: wBox, h: topH };
    const botBox: Box = { x: padL, y: padT + topH + gap, w: wBox, h: botH };

    const [xmin, xmax] = xWindow(s.preset);
    const xTicks =
      s.preset === 'evanescent'
        ? [-2, -1, 0, 1, 2]
        : narrow
          ? [-6, -3, 0, 3, 6]
          : [-6, -4, -2, 0, 2, 4, 6];

    const nSamples = clamp(Math.ceil(wBox * 1.4), 220, 720);
    const wave = sampleWave(s, nSamples);
    const showDens = s.show !== 'reim';
    const showAmp = s.show !== 'density';

    // Top panel vertical range (time-independent for plane/standing/counter so axis never jitters)
    let ampMax = 0.5;
    let densMax = 0.5;
    let minAmp = -0.5;
    if (s.preset === 'plane' || s.preset === 'standing') {
      ampMax = Math.max(s.A, 0.5);
      densMax = Math.max(s.A * s.A, 0.5);
      minAmp = -ampMax;
    } else if (s.preset === 'counter') {
      ampMax = Math.max(s.A + s.B, 0.5);
      densMax = Math.max((s.A + s.B) ** 2, 0.5);
      minAmp = -ampMax;
    } else {
      ampMax = 0.2;
      densMax = 0.2;
      minAmp = 0;
      for (let i = 0; i < wave.xs.length; i++) {
        const re = wave.re[i]!;
        const im = wave.im[i]!;
        const d = wave.density[i]!;
        ampMax = Math.max(ampMax, re, im);
        minAmp = Math.min(minAmp, re, im);
        densMax = Math.max(densMax, d);
      }
    }
    const topHi = niceUp(Math.max(showAmp ? ampMax : 0, showDens ? densMax : 0, 0.5) * 1.15);
    const topLo = showAmp
      ? minAmp < -1e-6
        ? -niceUp(Math.max(Math.abs(minAmp), 0.2) * 1.15)
        : -0.08 * topHi
      : -0.06 * topHi;

    const gridPalette = { ...col, rule: withAlpha(col.ink3, 0.18) };
    const topPlot = makePlot(
      topBox,
      { min: xmin, max: xmax, ticks: xTicks, format: fmtTick },
      {
        min: topLo,
        max: topHi,
        ticks: niceTicks(topLo, topHi, 4).filter((v) => v >= topLo - 1e-9 && v <= topHi + 1e-9),
        format: fmtTick,
      },
    );
    drawAxes(ctx, topPlot, gridPalette);

    // Top panel zero line + curves
    ctx.save();
    ctx.beginPath();
    ctx.rect(topBox.x, topBox.y - 2, topBox.w, topBox.h + 4);
    ctx.clip();

    ctx.strokeStyle = withAlpha(col.ink2, 0.4);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(topBox.x, topPlot.py(0));
    ctx.lineTo(topBox.x + topBox.w, topPlot.py(0));
    ctx.stroke();

    if (showDens) {
      const y0 = topPlot.py(0);
      ctx.beginPath();
      ctx.moveTo(topPlot.px(wave.xs[0]!), y0);
      for (let i = 0; i < wave.xs.length; i++) ctx.lineTo(topPlot.px(wave.xs[i]!), topPlot.py(wave.density[i]!));
      ctx.lineTo(topPlot.px(wave.xs[wave.xs.length - 1]!), y0);
      ctx.closePath();
      ctx.fillStyle = col.densityFill;
      ctx.fill();

      ctx.beginPath();
      for (let i = 0; i < wave.xs.length; i++) {
        const sx = topPlot.px(wave.xs[i]!);
        const sy = topPlot.py(wave.density[i]!);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.strokeStyle = col.density;
      ctx.lineWidth = 1.8;
      ctx.lineJoin = 'round';
      ctx.stroke();
    }

    const strokeCurve = (ys: Float64Array, color: string, width: number, dash: number[]) => {
      ctx.beginPath();
      for (let i = 0; i < wave.xs.length; i++) {
        const sx = topPlot.px(wave.xs[i]!);
        const sy = topPlot.py(ys[i]!);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineJoin = 'round';
      ctx.setLineDash(dash);
      ctx.stroke();
      ctx.setLineDash([]);
    };

    if (showAmp) {
      strokeCurve(wave.im, col.psiIm, 2.2, [6, 4]);
      strokeCurve(wave.re, col.psiRe, 2.5, []);
    }
    ctx.restore();

    // Top title and legend (left; top-right reserved for SimShell ↺ / ⛶ buttons)
    const psiTitle = isStatic ? 'ψ(x)' : 'ψ(x, t)';
    label(ctx, col, psiTitle, topBox.x, 14, { size: 12.5, weight: 700 });
    ctx.save();
    ctx.font = `11px ${col.fontUi}`;
    const items: { text: string; draw: (x: number, y: number) => void; w: number }[] = [];
    const addLegend = (text: string, sample: (x: number, y: number) => void) =>
      items.push({ text, draw: sample, w: ctx.measureText(text).width });
    if (showAmp) {
      addLegend('Re ψ', (x, y) => {
        ctx.strokeStyle = col.psiRe;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + 18, y);
        ctx.stroke();
      });
      addLegend('Im ψ', (x, y) => {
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
    if (showDens) {
      addLegend('|ψ|²', (x, y) => {
        ctx.fillStyle = col.densityFill;
        ctx.fillRect(x, y - 5, 18, 10);
        ctx.strokeStyle = col.density;
        ctx.lineWidth = 1.4;
        ctx.strokeRect(x, y - 5, 18, 10);
      });
    }
    const legendLimit = view.w - 86;
    const titleW = isStatic ? 36 : 52;
    let lx = topBox.x + titleW;
    let ly = 14;
    for (const it of items) {
      const need = 18 + 5 + it.w + 14;
      if (lx + need > legendLimit && lx > topBox.x + titleW) {
        lx = topBox.x;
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

    // ----- Bottom panel: j(x)
    let jRef = 2.0;
    if (s.preset === 'plane') {
      jRef = Math.max(Math.abs(r.j) * 1.2, 2.0);
    } else if (s.preset === 'standing') {
      jRef = 2.0;
    } else if (s.preset === 'counter') {
      jRef = Math.max(Math.abs(s.k) * s.A * s.A, Math.abs(s.k) * s.B * s.B, Math.abs(r.j), 1.0) * 1.15;
    } else {
      jRef = Math.max(2 * s.kappa * s.C * Math.max(s.D, 0.5) * 1.15, Math.abs(r.j) * 1.2, 1.0);
    }
    const jMax = niceUp(jRef);
    const botPlot = makePlot(
      botBox,
      { min: xmin, max: xmax, ticks: xTicks, format: fmtTick },
      { min: -jMax, max: jMax, ticks: [-jMax, 0, jMax], format: fmtTick },
    );
    drawAxes(ctx, botPlot, gridPalette);

    // Bottom panel header
    label(ctx, col, 'j(x)  [ħ/(mL₀²)]', botBox.x, botBox.y - 11, { size: 12, weight: 700, color: col.ink });

    // Bottom panel curves & directional arrows
    ctx.save();
    ctx.beginPath();
    ctx.rect(botBox.x, botBox.y - 2, botBox.w, botBox.h + 4);
    ctx.clip();

    const yZero = botPlot.py(0);
    const yCur = botPlot.py(r.j);

    // Zero reference line
    ctx.strokeStyle = withAlpha(col.ink2, 0.65);
    ctx.lineWidth = 1.3;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(botBox.x, yZero);
    ctx.lineTo(botBox.x + botBox.w, yZero);
    ctx.stroke();
    ctx.setLineDash([]);

    // Shaded band between 0 and j(x)
    if (Math.abs(r.j) > 1e-6) {
      ctx.fillStyle = withAlpha(col.accent, 0.14);
      ctx.fillRect(botBox.x, Math.min(yZero, yCur), botBox.w, Math.abs(yCur - yZero));
    }

    // Thick solid j(x) line
    ctx.strokeStyle = col.accent;
    ctx.lineWidth = 2.8;
    ctx.beginPath();
    ctx.moveTo(botBox.x, yCur);
    ctx.lineTo(botBox.x + botBox.w, yCur);
    ctx.stroke();

    // Directional flow arrows indicating sign and magnitude
    if (Math.abs(r.j) > 1e-4) {
      const dir: 1 | -1 = r.j > 0 ? 1 : -1;
      const count = narrow ? 4 : 5;
      const maxLen = Math.min(44, (botBox.w / count) * 0.56);
      const frac = clamp(Math.abs(r.j) / jMax, 0, 1);
      const arrowLen = clamp(14 + frac * (maxLen - 14), 14, maxLen);
      const bandGap = Math.abs(yCur - yZero);
      let arrowY = (yZero + yCur) / 2;
      if (bandGap < 18) {
        arrowY = dir > 0 ? Math.max(botBox.y + 10, yCur - 11) : Math.min(botBox.y + botBox.h - 10, yCur + 11);
      }
      for (let i = 0; i < count; i++) {
        const cx = botBox.x + ((i + 0.5) * botBox.w) / count;
        drawFlowArrow(ctx, cx, arrowY, arrowLen, dir, col.accent);
      }
    } else {
      label(ctx, col, 'אין זרימה', botBox.x + botBox.w / 2, yZero - 14, {
        align: 'center',
        dir: 'rtl',
        size: 11.5,
        color: col.ink2,
        bg: true,
      });
    }
    ctx.restore();

    // Numeric j badge (top-right of bottom panel header, never collides with curves)
    label(ctx, col, `j = ${fmt(r.j, 3)}`, botBox.x + botBox.w, botBox.y - 11, {
      align: 'right',
      size: 11.5,
      weight: 700,
      color: col.accent,
    });
    label(ctx, col, 'x  [L₀]', botBox.x + botBox.w, botBox.y + botBox.h - 8, {
      align: 'right',
      size: 11,
      color: col.ink2,
      weight: 500,
      bg: true,
    });
  };

  const { canvasRef, invalidate } = useFigureCanvas(draw, { worldWidth: 2, worldHeight: 1.4, animate: false });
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

  const onKeyDown = (e: KeyboardEvent) => {
    if (isStatic) return;
    const cur = sRef.current;
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      const step = T_STEP * (e.shiftKey ? 10 : 1);
      let nextT = cur.t + (e.key === 'ArrowRight' ? step : -step);
      if (nextT < 0) nextT = 0;
      if (nextT > T_MAX) nextT = T_MAX;
      userSet({ ...cur, t: nextT });
    } else if (e.key === ' ') {
      e.preventDefault();
      if (motion) userSet({ ...cur, playing: !cur.playing });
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

  const readout = (
    <>
      {out('j', 'j =', fmt(r.j, 3), r.j)}
      {out('rho', '|ψ(0)|² =', fmt(r.rho, 3), r.rho)}
      {s.preset === 'plane' && (
        <>
          {out('vg', 'v_g =', fmt(r.vg, 2), r.vg)}
          {out('vph', 'v_ph =', fmt(r.vph, 2), r.vph)}
        </>
      )}
      {s.preset === 'counter' && s.A > 0 && r.R !== null && (
        <>
          {out('jinc', 'j₊ =', fmt(r.jinc, 3), r.jinc)}
          {out('jref', 'j₋ =', fmt(r.jref, 3), r.jref)}
          {out('R', 'R =', fmt(r.R, 3), r.R)}
        </>
      )}
      {!isStatic && out('t', 't =', fmt(r.t, 2), r.t)}
      <span data-readout="units" style={{ flexBasis: '100%', fontSize: '0.82rem', color: 'var(--ink-2)' }}>
        ביחידות <M>ħ = m = 1</M>: <M>x</M> ב-<M>L₀</M>, <M>k</M> ו-<M>κ</M> ב-<M>1/L₀</M>, <M>t</M> ב-<M>mL₀²/ħ</M>,{' '}
        <M>j</M> ב-<M>ħ/(mL₀²)</M>.
      </span>
    </>
  );

  const offered = (props.presets ?? PRESETS).filter(isPreset);
  const col2 = {
    display: 'grid',
    gridTemplateColumns: wide ? 'repeat(2, minmax(0, 1fr))' : 'minmax(0, 1fr)',
    gap: '8px 24px',
    width: '100%',
  } as const;

  const phiDeg = Math.round(radToDeg(s.phi));
  const thetaDeg = Math.round(radToDeg(s.theta));

  return (
    <SimShell
      fig={props.id}
      label={`איור חי: פונקציית הגל וזרם ההסתברות במצב ${PRESET_LABEL[s.preset]}. זרם ההסתברות ${iso(`j = ${fmt(r.j, 3)}`)} והצפיפות בראשית ${iso(`|ψ(0)|² = ${fmt(r.rho, 3)}`)}. במקלדת (במצבים התלויים בזמן): חצים ימינה ושמאלה מזיזים את הזמן ורווח מפעיל או עוצר.`}
      canvasRef={canvasRef}
      aspect={wide ? 1.55 : 0.85}
      live={live}
      tasks={tasks}
      onKeyDown={onKeyDown}
      onReset={() => {
        const f = fresh(props);
        sRef.current = f;
        setS(f);
        gate.current!.reset(f);
        setLive('האיור אופס.');
      }}
      readout={readout}
      controls={
        <>
          {offered.length > 1 && (
            <div class="group" role="group" aria-label="מצב הגל">
              {offered.map((id) => (
                <Toggle
                  key={id}
                  label={<MathText text={PRESET_LABEL[id]} />}
                  on={s.preset === id}
                  onChange={() => s.preset !== id && userSet({ ...s, preset: id })}
                />
              ))}
            </div>
          )}
          <div class="group" role="group" aria-label="מה מציירים">
            {SHOWS.map((id) => (
              <Toggle
                key={id}
                label={<MathText text={SHOW_LABEL[id]} />}
                on={s.show === id}
                onChange={() => s.show !== id && userSet({ ...s, show: id })}
              />
            ))}
            <span class="sep" aria-hidden="true" />
            <button
              type="button"
              class={`toggle ${s.playing && motion && !isStatic ? 'on' : ''}`}
              aria-pressed={s.playing && motion && !isStatic}
              aria-label={s.playing ? 'עצירה' : 'הפעלה'}
              disabled={!motion || isStatic}
              title={
                isStatic
                  ? 'מצב סטטי באזור אסור: אין התפתחות בזמן'
                  : motion
                    ? undefined
                    : 'מצב שקט: התנועה כבויה'
              }
              onClick={() => userSet({ ...s, playing: !s.playing })}
            >
              {s.playing && !isStatic ? '⏸ עצירה' : '▶ הפעלה'}
            </button>
          </div>
          <div style={col2}>
            {!isStatic && (
              <>
                <WideSlider
                  label={`${iso('k')}: מספר הגל (${iso('1/L₀')})`}
                  value={s.k}
                  min={K_RANGE.min}
                  max={K_RANGE.max}
                  step={K_RANGE.step}
                  format={(v) => fmt(v, 1)}
                  onChange={(v) => userSet({ ...s, k: v })}
                />
                <WideSlider
                  label={
                    s.preset === 'counter'
                      ? `${iso('A')}: משרעת הגל הנע ימינה`
                      : `${iso('A')}: משרעת הגל`
                  }
                  value={s.A}
                  min={A_RANGE.min}
                  max={A_RANGE.max}
                  step={A_RANGE.step}
                  format={(v) => fmt(v, 2)}
                  onChange={(v) => userSet({ ...s, A: v })}
                />
                {s.preset === 'counter' && (
                  <WideSlider
                    label={`${iso('B')}: משרעת הגל הנע שמאלה`}
                    value={s.B}
                    min={B_RANGE.min}
                    max={B_RANGE.max}
                    step={B_RANGE.step}
                    format={(v) => fmt(v, 2)}
                    onChange={(v) => userSet({ ...s, B: v })}
                  />
                )}
                {s.preset === 'standing' && (
                  <WideSlider
                    label={`${iso('φ')}: פאזה גלובלית (מעלות)`}
                    value={phiDeg}
                    min={0}
                    max={360}
                    step={1}
                    format={(v) => `${fmt(v, 0)}°`}
                    onChange={(v) => userSet({ ...s, phi: degToRad(v) })}
                  />
                )}
                <WideSlider
                  label={`${iso('t')}: הזמן (${iso('mL₀²/ħ')})`}
                  value={Math.round(s.t / T_STEP) * T_STEP}
                  min={0}
                  max={T_MAX}
                  step={T_STEP}
                  format={(v) => fmt(v, 2)}
                  onChange={(v) => userSet({ ...s, t: v })}
                />
              </>
            )}
            {isStatic && (
              <>
                <WideSlider
                  label={`${iso('κ')}: קבוע הדעיכה (${iso('1/L₀')})`}
                  value={s.kappa}
                  min={KAPPA_RANGE.min}
                  max={KAPPA_RANGE.max}
                  step={KAPPA_RANGE.step}
                  format={(v) => fmt(v, 2)}
                  onChange={(v) => userSet({ ...s, kappa: v })}
                />
                <WideSlider
                  label={`${iso('C')}: משרעת הגל הדועך`}
                  value={s.C}
                  min={C_RANGE.min}
                  max={C_RANGE.max}
                  step={C_RANGE.step}
                  format={(v) => fmt(v, 2)}
                  onChange={(v) => userSet({ ...s, C: v })}
                />
                <WideSlider
                  label={`${iso('D')}: משרעת הגל העולה`}
                  value={s.D}
                  min={D_RANGE.min}
                  max={D_RANGE.max}
                  step={D_RANGE.step}
                  format={(v) => fmt(v, 2)}
                  onChange={(v) => userSet({ ...s, D: v })}
                />
                <WideSlider
                  label={`${iso('θ')}: הפרש הפאזה (מעלות)`}
                  value={thetaDeg}
                  min={-180}
                  max={180}
                  step={1}
                  format={(v) => `${fmt(v, 0)}°`}
                  onChange={(v) => userSet({ ...s, theta: degToRad(v) })}
                />
              </>
            )}
          </div>
          <p class="sim-note" style={{ margin: 0, fontSize: '0.85em' }}>
            המצב המוצג: {presetFormula(s.preset)}.
            {isStatic && ' מצב סטטי באזור אסור קלאסית (ללא תלות בזמן).'}
          </p>
        </>
      }
    />
  );
}
