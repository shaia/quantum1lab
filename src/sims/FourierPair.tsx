/**
 * FourierPair: a function and its Fourier transform side by side (lessons 0.4, 4.2, reused in 4.3). Two panels, side by
 * side when the figure is at least 540 px wide and stacked below that. Left (top): f(x), or ψ(x) in quantum mode. Right
 * (bottom): F(k) = (2π)^(−1/2) ∫ f e^{−ikx} dx, or φ(p) in quantum mode (ħ = 1, p = ħk, ⟨x|p⟩ = e^{ipx/ħ}/√(2πħ)).
 * In each panel: Re solid (psiRe), Im dashed (psiIm), |·|² as a line over a filled area (density, densityFill), and a bar
 * from mean − Δ to mean + Δ for the width Δx, resp. Δk (Δp). The transform curve is the closed form; the dots on the right
 * panel are the FFT of 1024 samples of f (src/physics/fft.ts, `continuousFourier`), drawn to show that the two agree.
 * Both panels show [−10, 10] in units of ℓ (an arbitrary length: k in 1/ℓ, p in ħ/ℓ), so narrowing f visibly widens F.
 *
 * SHAPES  (sigma σ is Δx of |f|² for every shape except two-gaussians, where it is the std of each lobe; all normalised)
 *   gaussian       (2πσ²)^(−1/4) e^{−x²/4σ²}           F = (2σ²/π)^(1/4) e^{−σ²k²}       Δx = σ, Δk = 1/2σ, ΔxΔk = ½
 *   box            1/√(2a) on |x| < a, a = σ√3          F = √(a/π) sin(ka)/(ka)            Δk = ∞ (|F|² ~ 1/k²)
 *   exp-abs        b^(−1/2) e^{−|x|/b}, b = σ√2         F = √(2b/π)/(1 + b²k²)             Δk = 1/b, ΔxΔk = 1/√2
 *   packet         gaussian · e^{ik₀x}                  F = gaussian F shifted to k₀        ΔxΔk = ½
 *   two-gaussians  two lobes at ±sep/2                  F = 2N cos(k·sep/2) G(k): fringes   ΔxΔk grows with sep
 * The model with every closed form and its tests is `fourierpair-model.ts`.
 *
 * Use:   <Spread figure={FourierPair} figureProps={{ shape: 'gaussian', sigma: 1, tasks: ['narrow', 'minimum'] }}>
 *        <Step fig="fig-0-4" set={{ shape: 'box', sigma: 0.5 }}>
 *
 * PROPS (all optional; `id` is added by the Spread)
 *   mode      'math' | 'quantum'. Default 'math'.                              (step)
 *   shape     'gaussian' | 'box' | 'exp-abs' | 'two-gaussians' | 'packet'. Default 'gaussian'. `preset` is an alias. (step)
 *   sigma     0.2 … 2, step 0.05. Default 1.                                     (step)
 *   k0        packet centre, −6 … 6, step 0.1. Default 2.                        (step)
 *   sep       two-gaussians separation, 0 … 8, step 0.25. Default 3.             (step)
 *   presets   the shapes offered as chips (default all; none or one: no chips).
 *   tasks     task ids below.
 *   A step may also carry `playing`; the figure is not animated, so it is ignored. A step never ticks a task.
 * CONTROLS  shape chips, sliders σ (and k₀ for a packet, sep for two-gaussians; dir="ltr"), ← → on the canvas move σ
 *   (Shift: ×5), reset ↺ "איפוס" back to the props' state. Nothing moves by itself: no animation to gate by motionAllowed().
 * READ-OUTS  data-readout = key, the number in [data-value] with its raw double in [data-num]:
 *   dx        Δx.
 *   dk | dp   Δk (math) or Δp in ħ/ℓ (quantum); data-num "Infinity" and the text "∞" for the box.
 *   product   ΔxΔk (ΔxΔp in units of ħ in quantum mode, with the bound "ħ/2" written beside it); data-minimum "true" when
 *             within 1e-9 of ½, "Infinity" for the box.
 *   norm      Parseval: the text "∫|f|² = … · ∫|F|² = …"; data-num = ∫|F|² (closed form), data-nx = ∫|f|².
 * TASKS (ticked only by the learner's own change, never by a step nor by the exact state the last step produced)
 *   narrow    σ ≤ 0.3 (any shape).
 *   minimum   a shape whose ΔxΔk is within 1% of ½ (gaussian or packet).
 *   shifted   packet with k₀ = 3 ± 0.1.
 *   fringes   two-gaussians with sep ≥ 4.
 */

import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import type { ComponentChildren } from 'preact';
import { markTask } from '~/progress/store';
import { subscribeSteps, type StepState } from '~/ui/steps';
import { useFigureCanvas, type FrameInfo, type Palette } from './core/canvas';
import { withAlpha } from './core/ink';
import { drawAxes, insetBox, makePlot, niceTicks, type Box, type Plot } from './core/plot';
import { iso } from './core/iso';
import { M, MathText } from './core/MathText';
import SimShell, { Toggle, WideSlider, type TaskDef } from './core/SimShell';
import {
  FAt,
  K0,
  SEP,
  SHAPES,
  SIGMA,
  VIEW,
  clampParams,
  fAt,
  fftSpectrum,
  isShape,
  normK,
  normX,
  product,
  taskHolds,
  widths,
  type Mode,
  type Params,
  type Shape,
} from './fourierpair-model';

const SIDE_MIN = 540;
const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const isMode = (v: unknown): v is Mode => v === 'math' || v === 'quantum';

interface State extends Params {
  mode: Mode;
}

export interface FourierPairProps {
  id: string;
  mode?: Mode;
  shape?: Shape;
  preset?: string;
  sigma?: number;
  k0?: number;
  sep?: number;
  presets?: string[];
  tasks?: string[];
}

const fresh = (props: FourierPairProps): State => {
  const shape = isShape(props.shape) ? props.shape : isShape(props.preset) ? props.preset : 'gaussian';
  return {
    mode: isMode(props.mode) ? props.mode : 'math',
    ...clampParams({
      shape,
      sigma: num(props.sigma) ? props.sigma : SIGMA.def,
      k0: num(props.k0) ? props.k0 : K0.def,
      sep: num(props.sep) ? props.sep : SEP.def,
    }),
  };
};

function applyStep(prev: State, st: StepState): State {
  const next: State = { ...prev };
  if (isMode(st.mode)) next.mode = st.mode;
  if (isShape(st.shape)) next.shape = st.shape;
  else if (isShape(st.preset)) next.shape = st.preset;
  if (num(st.sigma)) next.sigma = st.sigma;
  if (num(st.k0)) next.k0 = st.k0;
  if (num(st.sep)) next.sep = st.sep;
  return { mode: next.mode, ...clampParams(next) };
}

const keyOf = (s: State) => `${s.mode}|${s.shape}|${s.sigma}|${s.k0}|${s.sep}`;
const paramsOf = (s: State): Params => ({ shape: s.shape, sigma: s.sigma, k0: s.k0, sep: s.sep });

const SHAPE_LABEL: Record<Shape, string> = {
  gaussian: 'גאוסיאן',
  box: 'תיבה',
  'exp-abs': iso('e^{−|x|}'),
  'two-gaussians': 'שני גאוסיאנים',
  packet: 'חבילת גלים',
};

const TASK_LABEL: Record<string, string> = {
  narrow: `הציבו ${iso('σ ≤ 0.3')} וראו כמה רחבה ההתמרה.`,
  minimum: `מצאו צורה ש-${iso('ΔxΔk')} שלה קרוב ל-${iso('½')} (בתוך אחוז אחד).`,
  shifted: `בחבילת גלים הציבו ${iso('k₀ = 3')} (בטעות של ${iso('0.1')}) וראו לאן זזה ההתמרה.`,
  fringes: `בשני גאוסיאנים הרחיקו אותם עד ${iso('sep ≥ 4')} וראו את הפסים בהתמרה.`,
};

const fixed = (v: number, d = 3) => (Number.isFinite(v) ? v.toFixed(d) : '∞');

// ----- drawing helpers

const NICE = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8];
const niceCeil = (v: number) => NICE.find((n) => n >= v) ?? Math.ceil(v);

/** abscissae for a curve over [−VIEW, VIEW]: uniform, plus both sides of any jump */
function abscissae(n: number, jumps: number[]): number[] {
  const t: number[] = [];
  for (let i = 0; i <= n; i++) t.push(-VIEW + (2 * VIEW * i) / n);
  for (const j of jumps) {
    t.push(j - 1e-9, j + 1e-9);
  }
  return t.sort((a, b) => a - b);
}

interface PanelSpec {
  cell: Box;
  title: string;
  axisTag: string;
  f: (t: number) => [number, number];
  jumps: number[];
  /** bar centre, half-length and text; null draws none */
  bar: { mean: number; d: number; text: string } | null;
  note?: string;
  /** legend items to draw at the right of the title row */
  legend: 'curves' | 'dots';
  dots?: { k: Float64Array; re: Float64Array };
}

function drawPanel(ctx: CanvasRenderingContext2D, col: Palette, narrowView: boolean, ps: PanelSpec): Plot {
  const l = narrowView ? 36 : 42;
  const box = insetBox(ps.cell, { l, r: 10, t: 30, b: 26 });
  const ts = abscissae(Math.max(240, Math.min(720, Math.ceil(box.w * 1.5))), ps.jumps);
  const vals = ts.map((t) => ps.f(t));
  let top = 0;
  let low = 0;
  for (const [re, im] of vals) {
    top = Math.max(top, Math.abs(re), Math.abs(im), re * re + im * im);
    low = Math.min(low, re, im);
  }
  const yhi = niceCeil(top * 1.12);
  const ylo = low < -1e-9 ? -niceCeil(-low * 1.12) : -0.1 * yhi;
  const plot = makePlot(
    box,
    { min: -VIEW, max: VIEW, ticks: [-10, -5, 0, 5, 10], format: (v) => String(v) },
    { min: ylo, max: yhi, ticks: niceTicks(Math.max(ylo, -yhi), yhi, 4).filter((v) => v >= ylo - 1e-9), format: (v) => String(Math.round(v * 100) / 100) },
  );
  const { px, py } = plot;
  drawAxes(ctx, plot, { ...col, rule: withAlpha(col.ink3, 0.18) });

  ctx.save();
  ctx.beginPath();
  ctx.rect(box.x, box.y - 2, box.w, box.h + 4);
  ctx.clip();
  // |·|² area and line
  const dens = vals.map(([re, im]) => re * re + im * im);
  ctx.beginPath();
  ts.forEach((t, i) => (i === 0 ? ctx.moveTo(px(t), py(0)) : ctx.lineTo(px(t), py(0))));
  for (let i = ts.length - 1; i >= 0; i--) ctx.lineTo(px(ts[i]!), py(dens[i]!));
  ctx.closePath();
  ctx.fillStyle = col.densityFill;
  ctx.fill();
  const stroke = (y: (i: number) => number, color: string, width: number, dash: number[]) => {
    ctx.beginPath();
    ts.forEach((t, i) => (i === 0 ? ctx.moveTo(px(t), py(y(i))) : ctx.lineTo(px(t), py(y(i)))));
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = 'round';
    ctx.setLineDash(dash);
    ctx.stroke();
  };
  stroke((i) => dens[i]!, col.density, 1.4, []);
  stroke((i) => vals[i]![1], col.psiIm, 2.2, [6, 4]);
  stroke((i) => vals[i]![0], col.psiRe, 2.6, []);
  ctx.setLineDash([]);
  // FFT dots
  if (ps.dots) {
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = col.ink;
    ctx.fillStyle = col.paper;
    for (let j = 0; j < ps.dots.k.length; j += 2) {
      const k = ps.dots.k[j]!;
      if (Math.abs(k) > VIEW) continue;
      ctx.beginPath();
      ctx.arc(px(k), py(ps.dots.re[j]!), 2.7, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }
  ctx.restore();

  // the width bar
  if (ps.bar) {
    const { mean, d, text } = ps.bar;
    const y = box.y + 12;
    const x0 = Math.max(px(mean - d), box.x + 1);
    const x1 = Math.min(px(mean + d), box.x + box.w - 1);
    ctx.save();
    ctx.strokeStyle = col.accent;
    ctx.fillStyle = col.accent;
    ctx.lineWidth = 3.4;
    ctx.beginPath();
    ctx.moveTo(x0, y);
    ctx.lineTo(x1, y);
    ctx.stroke();
    ctx.lineWidth = 2;
    for (const x of [px(mean - d), px(mean + d)]) {
      if (x < box.x || x > box.x + box.w) continue;
      ctx.beginPath();
      ctx.moveTo(x, y - 5);
      ctx.lineTo(x, y + 5);
      ctx.stroke();
    }
    ctx.font = `600 11px ${col.fontUi}`;
    ctx.direction = 'ltr';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const tx = Math.min(Math.max((x0 + x1) / 2, box.x + 22), box.x + box.w - 22);
    const w = ctx.measureText(text).width;
    ctx.fillStyle = withAlpha(col.paper, 0.8);
    ctx.fillRect(tx - w / 2 - 2, y + 6, w + 4, 15);
    ctx.fillStyle = col.accent;
    ctx.fillText(text, tx, y + 7);
    ctx.restore();
  }
  if (ps.note) {
    ctx.save();
    ctx.font = `600 12px ${col.fontUi}`;
    ctx.direction = 'ltr';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const w = ctx.measureText(ps.note).width;
    ctx.fillStyle = withAlpha(col.paper, 0.85);
    ctx.fillRect(box.x + box.w / 2 - w / 2 - 4, box.y + 6, w + 8, 18);
    ctx.fillStyle = col.accent;
    ctx.fillText(ps.note, box.x + box.w / 2, box.y + 9);
    ctx.restore();
  }

  // title row: the name at the left, the legend at the right
  ctx.save();
  ctx.direction = 'ltr';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = col.ink;
  ctx.font = `700 13px ${col.fontUi}`;
  ctx.textAlign = 'left';
  ctx.fillText(ps.title, box.x, ps.cell.y + 14);
  ctx.font = `11px ${col.fontUi}`;
  ctx.fillStyle = col.ink2;
  ctx.textAlign = 'right';
  ctx.fillText(ps.axisTag, box.x + box.w, box.y + box.h - 7);
  // legend
  // both legends follow the title at the left: the figure's reset and full-screen buttons cover the top-right corner
  const ly = ps.cell.y + 14;
  let rx = box.x + (ps.legend === 'dots' ? 80 : 215);
  const item = (label: string, sample: (x: number) => void) => {
    ctx.font = `11px ${col.fontUi}`;
    ctx.textAlign = 'right';
    ctx.fillStyle = col.ink2;
    ctx.fillText(label, rx, ly);
    const w = ctx.measureText(label).width;
    sample(rx - w - 20);
    rx -= w + 30;
  };
  if (ps.legend === 'curves') {
    const name = ps.title.startsWith('ψ') ? 'ψ' : 'f';
    item(`|${name}|²`, (x) => {
      ctx.fillStyle = col.densityFill;
      ctx.fillRect(x, ly - 5, 16, 10);
      ctx.strokeStyle = col.density;
      ctx.lineWidth = 1.4;
      ctx.strokeRect(x, ly - 5, 16, 10);
    });
    item(`Im ${name}`, (x) => {
      ctx.strokeStyle = col.psiIm;
      ctx.lineWidth = 2.2;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      ctx.moveTo(x, ly);
      ctx.lineTo(x + 16, ly);
      ctx.stroke();
      ctx.setLineDash([]);
    });
    item(`Re ${name}`, (x) => {
      ctx.strokeStyle = col.psiRe;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.moveTo(x, ly);
      ctx.lineTo(x + 16, ly);
      ctx.stroke();
    });
  } else {
    item('FFT', (x) => {
      ctx.strokeStyle = col.ink;
      ctx.fillStyle = col.paper;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(x + 8, ly, 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
  }
  ctx.restore();
  return plot;
}

export default function FourierPair(props: FourierPairProps) {
  const [s, setS] = useState<State>(() => fresh(props));
  const [live, setLive] = useState('');
  const [wide, setWide] = useState(false);
  const stepKey = useRef<string | null>(null);
  const has = (t: string) => props.tasks?.includes(t) ?? false;
  const q = s.mode === 'quantum';

  const params = paramsOf(s);
  const w = widths(params);
  const prod = product(w);
  const nx = useMemo(() => normX(params), [s.shape, s.sigma, s.k0, s.sep]);
  const nk = useMemo(() => normK(params), [s.shape, s.sigma, s.k0, s.sep]);
  const spec = useMemo(() => fftSpectrum(params), [s.shape, s.sigma, s.k0, s.sep]);

  const tasks: TaskDef[] = (props.tasks ?? []).map((id) => ({ id, label: <MathText text={TASK_LABEL[id] ?? id} /> }));

  /** The learner's own change: the only path that can tick a task (see the header). */
  const userSet = (next: State) => {
    const changed = keyOf(next) !== keyOf(s);
    setS(next);
    if (!changed || keyOf(next) === stepKey.current) return;
    for (const t of ['narrow', 'minimum', 'shifted', 'fringes']) {
      if (has(t) && taskHolds(t, paramsOf(next))) markTask(`${props.id}:${t}`);
    }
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
      const dn = q ? 'Δp' : 'Δk';
      setLive(
        [
          `${SHAPE_LABEL[s.shape]}.`,
          `${iso(`σ = ${fixed(s.sigma, 2)}`)}.`,
          `${iso(`Δx = ${fixed(w.dx)}`)}, ${iso(`${dn} = ${fixed(w.dk)}`)}, ${iso(`Δx·${dn} = ${fixed(prod)}`)}.`,
        ].join(' '),
      );
    }, 300);
    return () => clearTimeout(id);
  }, [s]);

  const draw = ({ ctx, view, palette: col }: FrameInfo) => {
    const side = view.w >= SIDE_MIN;
    const cw = side ? view.w / 2 : view.w;
    const ch = side ? view.h : view.h / 2;
    const narrowView = cw < 420;
    const kName = q ? 'φ(p)' : 'F(k)';
    const xName = q ? 'ψ(x)' : 'f(x)';
    const dName = q ? 'Δp' : 'Δk';
    const box = w.dk;
    drawPanel(ctx, col, narrowView, {
      cell: { x: 0, y: 0, w: cw, h: ch },
      title: xName,
      axisTag: 'x [ℓ]',
      f: (t) => fAt(params, t),
      jumps: s.shape === 'box' ? [-Math.sqrt(3) * s.sigma, Math.sqrt(3) * s.sigma] : [],
      bar: { mean: w.xMean, d: w.dx, text: `±Δx = ${fixed(w.dx, 2)}` },
      legend: 'curves',
    });
    drawPanel(ctx, col, narrowView, {
      cell: side ? { x: cw, y: 0, w: cw, h: ch } : { x: 0, y: ch, w: cw, h: ch },
      title: kName,
      axisTag: q ? 'p [ħ/ℓ]' : 'k [1/ℓ]',
      f: (t) => FAt(params, t),
      jumps: [],
      bar: Number.isFinite(box) ? { mean: w.kMean, d: w.dk, text: `±${dName} = ${fixed(w.dk, 2)}` } : null,
      note: Number.isFinite(box) ? undefined : `${dName} = ∞`,
      legend: 'dots',
      dots: { k: spec.k, re: spec.re },
    });
  };

  const { canvasRef, invalidate } = useFigureCanvas(draw, { worldWidth: 2, worldHeight: 1, animate: false });
  useEffect(invalidate, [s, wide]);
  // the stage width (the canvas fills .sim-stage) decides between side by side and stacked
  useEffect(() => {
    const stage = canvasRef.current?.parentElement;
    if (!stage) return;
    const measure = () => setWide(stage.getBoundingClientRect().width >= SIDE_MIN);
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(stage);
    return () => ro.disconnect();
  }, []);

  const onKeyDown = (e: KeyboardEvent) => {
    const step = (e.shiftKey ? 5 : 1) * SIGMA.step;
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
      e.preventDefault();
      userSet({ ...s, ...clampParams({ ...paramsOf(s), sigma: s.sigma + step }) });
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
      e.preventDefault();
      userSet({ ...s, ...clampParams({ ...paramsOf(s), sigma: s.sigma - step }) });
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
  const dn = q ? 'Δp' : 'Δk';
  const unitK = q ? ' ħ/ℓ' : ' 1/ℓ';
  const readout = (
    <>
      {ro('dx', 'Δx =', `${fixed(w.dx)} ℓ`, w.dx)}
      {ro(q ? 'dp' : 'dk', `${dn} =`, Number.isFinite(w.dk) ? `${fixed(w.dk)}${unitK}` : '∞', w.dk)}
      {ro(
        'product',
        `${q ? 'ΔxΔp' : 'ΔxΔk'} =`,
        Number.isFinite(prod) ? `${fixed(prod)}${q ? 'ħ' : ''}` : '∞',
        prod,
        { 'data-minimum': String(Number.isFinite(prod) && Math.abs(prod - 0.5) < 1e-9) },
        <>
          {' '}
          <M>{q ? '≥ ħ/2' : '≥ ½'}</M>
        </>,
      )}
      {ro('norm', 'נורמה (פרסבל):', `∫|${q ? 'ψ' : 'f'}|² = ${fixed(nx)} · ∫|${q ? 'φ' : 'F'}|² = ${fixed(nk)}`, nk, { 'data-nx': String(nx) })}
    </>
  );

  const offered = (props.presets ?? SHAPES).filter(isShape);

  return (
    <SimShell
      fig={props.id}
      label={`איור חי: למעלה ${q ? 'פונקציית הגל ψ(x)' : 'הפונקציה f(x)'}, למטה ${q ? 'ההתמרה φ(p) בייצוג התנע' : 'ההתמרה F(k)'}; הצורה: ${SHAPE_LABEL[s.shape]}, σ = ${fixed(s.sigma, 2)}; Δx = ${fixed(w.dx)}, ${dn} = ${fixed(w.dk)}. במקלדת: חצים משנים את σ.`}
      canvasRef={canvasRef}
      aspect={wide ? 2.1 : 0.78}
      live={live}
      tasks={tasks}
      onKeyDown={onKeyDown}
      onReset={() => {
        setS(fresh(props));
        setLive('האיור אופס.');
      }}
      readout={readout}
      controls={
        <>
          {offered.length > 1 && (
            <div class="group" role="group" aria-label="הצורה">
              {offered.map((id) => {
                const on = s.shape === id;
                return <Toggle key={id} label={<MathText text={SHAPE_LABEL[id]} />} on={on} onChange={() => !on && userSet({ ...s, ...clampParams({ ...paramsOf(s), shape: id }) })} />;
              })}
            </div>
          )}
          <WideSlider
            label={s.shape === 'two-gaussians' ? 'σ: הרוחב של כל פסגה (ℓ)' : 'σ: הרוחב Δx (ℓ)'}
            value={s.sigma}
            min={SIGMA.min}
            max={SIGMA.max}
            step={SIGMA.step}
            format={(v) => fixed(v, 2)}
            onChange={(v) => userSet({ ...s, ...clampParams({ ...paramsOf(s), sigma: v }) })}
          />
          {s.shape === 'packet' && (
            <WideSlider
              label={q ? 'p₀ = ħk₀: התנע הממוצע (ħ/ℓ)' : 'k₀: מספר הגל המרכזי (1/ℓ)'}
              value={s.k0}
              min={K0.min}
              max={K0.max}
              step={K0.step}
              format={(v) => fixed(v, 1)}
              onChange={(v) => userSet({ ...s, ...clampParams({ ...paramsOf(s), k0: v }) })}
            />
          )}
          {s.shape === 'two-gaussians' && (
            <WideSlider
              label="sep: המרחק בין הפסגות (ℓ)"
              value={s.sep}
              min={SEP.min}
              max={SEP.max}
              step={SEP.step}
              format={(v) => fixed(v, 2)}
              onChange={(v) => userSet({ ...s, ...clampParams({ ...paramsOf(s), sep: v }) })}
            />
          )}
        </>
      }
    />
  );
}
