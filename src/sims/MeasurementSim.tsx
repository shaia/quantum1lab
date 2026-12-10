/**
 * MeasurementSim: repeated measurements on identically prepared systems (lessons 3.1, 3.2). A source, one or more
 * analysers, detector counters, and a histogram of the measured frequencies against the Born probabilities (outlines)
 * that converges as N grows. A seeded generator (`seed`) makes every run reproducible. Every number comes from the engine
 * through `measurementsim-model.ts` (projectors, Born rule, collapse); the figure draws and counts. The counts are a
 * simulation (labelled "סימולציה"), the Born probabilities are exact.
 *
 * MODES  'single' (default) | 'sequence' | 'stats'
 *   single    one analyser; buttons "מדידה אחת", "×10", "×1000", "איפוס ספירה"; bars of frequencies vs Born; below,
 *             phasor dials of the prepared state and of the state after the last measurement (the collapse).
 *   sequence  a chain of up to three Stern–Gerlach analysers (spin only); each keeps one channel, the other is blocked.
 *             Bars show how many runs get through the first i analysers vs the predicted chain probability.
 *   stats     one analyser plus the running mean and (population) standard deviation of the eigenvalues against
 *             ⟨A⟩ and ΔA (3.2), on a logarithmic N axis.
 * SYSTEMS  'spin' (default) | 'three'
 *   spin    state cos(θ/2)|+⟩ + e^{iφ}sin(θ/2)|−⟩, analyser σ·n̂(θ_a, φ_a), outcomes +1, −1 (units ħ/2).
 *   three   a three-level state and a Hermitian preset: 'diag' = diag(1,0,−1), 'degenerate' = diag(1,1,−1) (the
 *           eigenvalue 1 has a two-dimensional eigenspace), 'offdiag' = (|1⟩⟨2| + |2⟩⟨1| + |2⟩⟨3| + |3⟩⟨2|)/√2
 *           (eigenvalues 1, 0, −1). The detector labels are the eigenvalues. Sequence mode is spin only (a three-level
 *           system in sequence mode is drawn as spin).
 * Use:   <Spread figure={MeasurementSim} figureProps={{ mode: 'single', theta: 1.0, phi: 0, axis: { theta: 0, phi: 0 }, tasks: ['converge'] }}>
 *        <Step fig="fig-3-1a" set={{ mode: 'sequence', theta: 0, runs: 1000 }}>
 *
 * PROPS (all optional; `id` is added by the Spread). Angles in radians; the sliders show degrees.
 *   mode, system   as above.      modes   the modes offered as chips (default all three; one entry: no chips).
 *   theta, phi     the spin state (default π/3, 0).     axis   {theta, phi} of the analyser (default z: 0, 0).
 *   psi            three-level state [[re, im] × 3], normalised by the figure (default (1,1,1)/√3).
 *   observable     'diag' | 'degenerate' | 'offdiag' (default 'diag').
 *   chain          [{theta, phi, keep: 0 | 1}] (keep 0 = the +n̂ channel, 1 = −n̂), 1 to 3 entries, default z(+), z(−).
 *   seed           the generator seed (default 1210); ↺ and "איפוס ספירה" restart it.
 *   runs           how many measurements are already done at the start / after a step (default 0, at most 100000).
 *   tasks          task ids below.
 * STEP KEYS  mode, system, theta, phi, axis, psi, observable, chain, seed, runs. A step resets the counts, restarts the
 *   generator, then performs `runs` measurements; it never ticks a task.
 * CONTROLS   buttons for one, 10 and 1000 measurements and for resetting the counts; Enter = 1, Shift+Enter = 10,
 *   Alt+Enter = 1000 on the focused canvas; chips for mode, system and preset; sliders (dir="ltr") for the state, the
 *   analyser and the chain (axis chips z, x, y, the kept channel, insert-after "＋" and remove "✕"); reset ↺ "איפוס".
 *   Any change of the preparation or the analysers resets the counts (a new experiment).
 * READ-OUTS  data-readout = key, number in [data-value] (formatted) and [data-num] (raw):
 *   N   runs so far.   freq   frequencies per outcome (data-num = their sum, data-probs = the list).   born   Born
 *   probabilities per outcome (data-num = sum 1, data-probs).   dev   max |freq − born|.   stateAfter   the state after
 *   the last measurement as modulus and phase per component (data-num = its norm, 0 before the first run).
 *   sequence: Pchain (predicted chance to pass all analysers, data-stages = the cumulative list), fracChain (measured).
 *   stats: mean, std, expect (⟨A⟩), uncert (ΔA), in units of ħ/2 for spin and in the eigenvalue unit otherwise.
 * TASKS (ticked only by a measurement the learner starts, never by a step nor by the state a step produced)
 *   converge, chain-revival, sharp, degenerate-collapse (see measurementsim-model.ts, `taskDone`).
 */

import { useEffect, useRef, useState } from 'preact/hooks';
import type { ComponentChildren } from 'preact';
import { markTask } from '~/progress/store';
import { subscribeSteps, type StepState } from '~/ui/steps';
import { useFigureCanvas, type FrameInfo, type Palette } from './core/canvas';
import { arrow, withAlpha } from './core/ink';
import { iso } from './core/iso';
import { M, MathText } from './core/MathText';
import { drawPhasor } from './core/phasor';
import { drawAxes, insetBox, makePlot, niceTicks } from './core/plot';
import SimShell, { Toggle, WideSlider, type TaskDef } from './core/SimShell';
import {
  MAX_CHAIN,
  MAX_RUNS,
  MODES,
  OBS3,
  TAU,
  bornProbs,
  chainProbs,
  channelDir,
  clamp,
  deg,
  detectorLabels,
  expectOf,
  fmt,
  fracChain,
  freqOf,
  makeRng,
  maxDeviation,
  newRun,
  passed,
  rad,
  runChain,
  runSingle,
  runStd,
  spinLabels,
  spinObservable,
  spinPrepared,
  stateText,
  taskDone,
  threeLabels,
  threeObservable,
  threeState,
  uncertOf,
  wrapPhi,
  type Analyser,
  type Mode,
  type Obs3Id,
  type Observable,
  type Run,
  type System,
} from './measurementsim-model';
import type { CVec } from '~/physics/complex';

export interface MeasurementSimProps {
  id: string;
  mode?: Mode;
  modes?: string[];
  system?: System;
  theta?: number;
  phi?: number;
  axis?: { theta: number; phi: number };
  psi?: number[][];
  observable?: Obs3Id;
  chain?: Analyser[];
  seed?: number;
  runs?: number;
  tasks?: string[];
}

interface Cfg {
  mode: Mode;
  system: System;
  theta: number;
  phi: number;
  axis: { theta: number; phi: number };
  psi: number[][];
  observable: Obs3Id;
  chain: Analyser[];
  seed: number;
}

const isMode = (v: unknown): v is Mode => typeof v === 'string' && (MODES as string[]).includes(v);
const isSystem = (v: unknown): v is System => v === 'spin' || v === 'three';
const isObs = (v: unknown): v is Obs3Id => typeof v === 'string' && (OBS3 as string[]).includes(v);
const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const isAxis = (v: unknown): v is { theta: number; phi: number } => !!v && typeof v === 'object' && num((v as { theta: unknown }).theta) && num((v as { phi: unknown }).phi);
const isPsi = (v: unknown): v is number[][] =>
  Array.isArray(v) && v.length === 3 && v.every((c) => Array.isArray(c) && c.length === 2 && num(c[0]) && num(c[1]));
const isChain = (v: unknown): v is Analyser[] =>
  Array.isArray(v) && v.length >= 1 && v.length <= MAX_CHAIN && v.every((a) => isAxis(a) && ((a as Analyser).keep === 0 || (a as Analyser).keep === 1));

const DEFAULT_CHAIN: Analyser[] = [
  { theta: 0, phi: 0, keep: 0 },
  { theta: 0, phi: 0, keep: 1 },
];
const DEFAULT_PSI = [[1, 0], [1, 0], [1, 0]];

function norm(c: Cfg): Cfg {
  return {
    ...c,
    theta: clamp(c.theta, 0, Math.PI),
    phi: wrapPhi(c.phi),
    axis: { theta: clamp(c.axis.theta, 0, Math.PI), phi: wrapPhi(c.axis.phi) },
    chain: c.chain.slice(0, MAX_CHAIN).map((a) => ({ theta: clamp(a.theta, 0, Math.PI), phi: wrapPhi(a.phi), keep: a.keep })),
  };
}

const fresh = (p: MeasurementSimProps): Cfg =>
  norm({
    mode: isMode(p.mode) ? p.mode : 'single',
    system: isSystem(p.system) ? p.system : 'spin',
    theta: num(p.theta) ? p.theta : Math.PI / 3,
    phi: num(p.phi) ? p.phi : 0,
    axis: isAxis(p.axis) ? p.axis : { theta: 0, phi: 0 },
    psi: isPsi(p.psi) ? p.psi : DEFAULT_PSI,
    observable: isObs(p.observable) ? p.observable : 'diag',
    chain: isChain(p.chain) ? p.chain : DEFAULT_CHAIN,
    seed: num(p.seed) ? p.seed : 1210,
  });

const runsOf = (v: unknown) => (num(v) ? clamp(Math.round(v), 0, MAX_RUNS) : 0);

function applyStep(prev: Cfg, st: StepState): Cfg {
  const next = { ...prev };
  if (isMode(st.mode)) next.mode = st.mode;
  if (isSystem(st.system)) next.system = st.system;
  if (num(st.theta)) next.theta = st.theta;
  if (num(st.phi)) next.phi = st.phi;
  if (isAxis(st.axis)) next.axis = st.axis;
  if (isPsi(st.psi)) next.psi = st.psi;
  if (isObs(st.observable)) next.observable = st.observable;
  if (isChain(st.chain)) next.chain = st.chain;
  if (num(st.seed)) next.seed = st.seed;
  return norm(next);
}

interface Derived {
  sys: System;
  psi: CVec;
  obs: Observable;
  labels: string[];
  stateLabels: string[];
}
function derive(c: Cfg): Derived {
  const sys: System = c.mode === 'sequence' ? 'spin' : c.system;
  if (sys === 'spin') {
    const obs = spinObservable(c.axis.theta, c.axis.phi);
    return { sys, psi: spinPrepared(c.theta, c.phi), obs, labels: ['+1', '−1'], stateLabels: spinLabels };
  }
  const obs = threeObservable(c.observable);
  return { sys, psi: threeState(c.psi), obs, labels: detectorLabels(obs), stateLabels: threeLabels };
}

interface Engine {
  run: Run;
  rng: () => number;
}
function build(c: Cfg, runs: number): Engine {
  const d = derive(c);
  const run = newRun(d.obs.values.length, c.mode === 'sequence' ? c.chain.length : 0);
  const rng = makeRng(c.seed);
  advance({ run, rng }, c, d, runs);
  return { run, rng };
}
function advance(e: Engine, c: Cfg, d: Derived, times: number) {
  const t = clamp(times, 0, MAX_RUNS - e.run.n);
  if (t <= 0) return;
  if (c.mode === 'sequence') runChain(e.run, d.psi, c.chain, e.rng, t);
  else runSingle(e.run, d.psi, d.obs, e.rng, t);
}

const MODE_LABEL: Record<Mode, string> = { single: 'מנתח אחד', sequence: 'שרשרת מנתחים', stats: 'ממוצע וסטיית תקן' };
const OBS_LABEL: Record<Obs3Id, string> = { diag: 'diag(1, 0, −1)', degenerate: 'diag(1, 1, −1) מנוון', offdiag: 'לא אלכסוני' };

const TASK_LABEL: Record<string, string> = {
  converge: `בצעו לפחות ${iso('N = 1000')} מדידות עד שכל תדירות קרובה להסתברות של בורן (בתוך ${iso('0.03')}).`,
  'chain-revival': `בשרשרת ${iso('z')}, ${iso('x')}, ${iso('z')}: הכניסו מנתח ${iso('x')} בין שני מנתחי ${iso('z')} (הראשון שומר ${iso('+z')}, האחרון ${iso('−z')}) ומדדו מעל ${iso('200')} ריצות: ${iso('שיעור שעבר > 0.2')}.`,
  sharp: `בחרו מצב וציר מדידה שנותנים ${iso('סטיית התקן = 0')} לאורך לפחות ${iso('100')} מדידות.`,
  'degenerate-collapse': `בשלוש רמות עם הערך העצמי המנוון (${iso('diag(1, 1, −1)')}): מדדו את התוצאה ${iso('1')} וראו שהמצב קורס להיטל על כל המרחב העצמי.`,
};

const AXES: [string, number, number][] = [
  ['z', 0, 0],
  ['x', Math.PI / 2, 0],
  ['y', Math.PI / 2, Math.PI / 2],
];

/** "+z", "−x" or "n̂(60°, 0°)": the channel an analyser keeps */
function channelName(a: Analyser): string {
  const d = channelDir(a);
  const sign = a.keep === 0 ? '+' : '−';
  for (const [name, th, ph] of AXES) {
    const e = [Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th)];
    const dot = d[0] * e[0]! + d[1] * e[1]! + d[2] * e[2]!;
    if (Math.abs(dot) > 0.9999) return `${dot > 0 ? '+' : '−'}${name}`;
  }
  return `${sign}n̂(${Math.round(deg(a.theta))}°, ${Math.round(deg(a.phi))}°)`;
}

// ----- layout (CSS px)

interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}
const SCHEM_H = 98;
const HIST_H = 214;
const STATS_H = 190;
const DIAL_H = 112;
const GAP = 6;

function layout(w: number, mode: Mode): { schem: Rect; hist: Rect; stats: Rect | null; dials: Rect | null; H: number } {
  let y = 0;
  const schem = { x: 0, y, w, h: SCHEM_H };
  y += SCHEM_H + GAP;
  const hist = { x: 0, y, w, h: HIST_H };
  y += HIST_H + GAP;
  let stats: Rect | null = null;
  if (mode === 'stats') {
    stats = { x: 0, y, w, h: STATS_H };
    y += STATS_H + GAP;
  }
  let dials: Rect | null = null;
  if (mode !== 'sequence') {
    dials = { x: 0, y, w, h: DIAL_H };
    y += DIAL_H;
  } else y -= GAP;
  return { schem, hist, stats, dials, H: y };
}
const aspectOf = (w: number, mode: Mode) => w / layout(w, mode).H;

// ----- canvas text

interface TextOpts {
  align?: CanvasTextAlign;
  color?: string;
  size?: number;
  weight?: number | string;
  dir?: 'ltr' | 'rtl';
  base?: CanvasTextBaseline;
  italic?: boolean;
}
function text(ctx: CanvasRenderingContext2D, c: Palette, s: string, x: number, y: number, o: TextOpts = {}) {
  ctx.save();
  ctx.font = `${o.italic ? 'italic ' : ''}${o.weight ?? 500} ${o.size ?? 11}px ${c.fontUi}`;
  ctx.direction = o.dir ?? 'ltr';
  ctx.textAlign = o.align ?? 'left';
  ctx.textBaseline = o.base ?? 'alphabetic';
  ctx.fillStyle = o.color ?? c.ink;
  ctx.fillText(s, x, y);
  ctx.restore();
}

/** a row of legend items (a swatch drawn by `mark`, then a Hebrew word) from x0 rightwards */
function legendRow(
  ctx: CanvasRenderingContext2D,
  c: Palette,
  items: { label: string; mark: (x: number, y: number) => void }[],
  x0: number,
  y: number,
) {
  let x = x0;
  for (const it of items) {
    it.mark(x, y);
    ctx.save();
    ctx.font = `500 11px ${c.fontUi}`;
    const w = ctx.measureText(it.label).width;
    ctx.restore();
    text(ctx, c, it.label, x + 26, y + 4, { dir: 'rtl', size: 11, color: c.ink2 });
    x += 26 + w + 14;
  }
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

interface Bar {
  label: string;
  sub: string;
  freq: number;
  born: number;
  count: number;
}

export default function MeasurementSim(props: MeasurementSimProps) {
  const [cfg, setCfg] = useState<Cfg>(() => fresh(props));
  const [, setRev] = useState(0);
  const [live, setLive] = useState('');
  const [wrap, boxW] = useWidth();
  const cfgRef = useRef(cfg);
  cfgRef.current = cfg;
  const eng = useRef<Engine | null>(null);
  if (!eng.current) eng.current = build(cfg, runsOf(props.runs));
  const bump = () => setRev((r) => r + 1);

  const d = derive(cfg);
  const run = eng.current.run;
  const seq = cfg.mode === 'sequence';
  const born = bornProbs(d.psi, d.obs);
  const freq = freqOf(run);
  const dev = maxDeviation(freq, born);
  const chainP = seq ? chainProbs(d.psi, cfg.chain) : [];
  const expectA = expectOf(d.psi, d.obs);
  const uncertA = uncertOf(d.psi, d.obs);
  const mean = run.mean;
  const std = runStd(run);
  const tasks: TaskDef[] = (props.tasks ?? []).map((id) => ({ id, label: <MathText text={TASK_LABEL[id] ?? id} /> }));

  const taskCtx = (c: Cfg, dd: Derived) => ({
    mode: c.mode,
    system: dd.sys,
    observable: c.observable,
    run: eng.current!.run,
    born: bornProbs(dd.psi, dd.obs),
    ranks: dd.obs.ranks,
    chain: c.chain,
  });

  /** the learner's own measurements: the only path that can tick a task */
  const doRuns = (times: number) => {
    const c = cfgRef.current;
    const dd = derive(c);
    advance(eng.current!, c, dd, times);
    bump();
    for (const id of props.tasks ?? []) if (taskDone(id, taskCtx(c, dd))) markTask(`${props.id}:${id}`);
  };

  /** a new experiment: the preparation or the analysers changed, so the counts start over */
  const newExperiment = (c: Cfg, runs = 0) => {
    const next = norm(c);
    cfgRef.current = next;
    eng.current = build(next, runs);
    setCfg(next);
    bump();
  };

  const resetCounts = () => {
    eng.current = build(cfgRef.current, 0);
    bump();
  };

  useEffect(
    () =>
      subscribeSteps(props.id, (st) => {
        const next = applyStep(cfgRef.current, st);
        cfgRef.current = next;
        eng.current = build(next, runsOf(st.runs));
        setCfg(next);
        bump();
      }),
    [props.id],
  );

  useEffect(() => {
    const id = setTimeout(() => {
      const parts = [`${MODE_LABEL[cfg.mode]}.`, iso(`N = ${run.n}`)];
      if (seq) parts.push(`הסתברות השרשרת ${iso(fmt(chainP[chainP.length - 1] ?? 0))}`, `שיעור שעבר ${iso(fmt(fracChain(run)))}`);
      else {
        parts.push(`${d.labels.map((l, k) => iso(`${l}: ${fmt(freq[k]!)} (בורן ${fmt(born[k]!)})`)).join(' ')}.`);
        if (cfg.mode === 'stats') parts.push(`ממוצע המדידות ${iso(fmt(mean))}`, `סטיית התקן ${iso(fmt(std))}`, `ערך התצפית ${iso(fmt(expectA))}`, `אי-הוודאות ${iso(fmt(uncertA))}`);
      }
      setLive(parts.join(' '));
    }, 300);
    return () => clearTimeout(id);
  }, [cfg, run.n]);

  // ----- drawing
  const bars: Bar[] = seq
    ? [
        { label: 'מקור', sub: 'N', freq: run.n > 0 ? 1 : 0, born: 1, count: run.n },
        ...cfg.chain.map((a, i) => ({
          label: `מנתח ${i + 1}`,
          sub: channelName(a),
          freq: run.n > 0 ? run.survive[i]! / run.n : 0,
          born: chainP[i] ?? 0,
          count: run.survive[i] ?? 0,
        })),
      ]
    : d.labels.map((l, k) => ({ label: l, sub: d.obs.ranks[k]! > 1 ? `מרחב ממימד ${d.obs.ranks[k]}` : '', freq: freq[k]!, born: born[k]!, count: run.counts[k]! }));

  const draw = ({ ctx, view: cv, palette: col }: FrameInfo) => {
    const L = layout(cv.w, cfg.mode);
    const narrow = cv.w < 430;

    // ================= schematic: source → analysers → detector
    {
      const R = L.schem;
      const k = seq ? cfg.chain.length : 1;
      const n = k + 2;
      const left = 34;
      const right = R.w - 34;
      const step = (right - left) / (n - 1);
      const cy = R.y + 52;
      const bw = Math.min(88, step - 26);
      const bh = 34;
      const xs = Array.from({ length: n }, (_, i) => left + i * step);
      // source
      ctx.save();
      ctx.beginPath();
      ctx.arc(xs[0]!, cy, 12, 0, TAU);
      ctx.fillStyle = withAlpha(col.psiRe, 0.25);
      ctx.fill();
      ctx.strokeStyle = col.psiRe;
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();
      text(ctx, col, 'מקור', xs[0]!, cy + 30, { dir: 'rtl', align: 'center', size: 11, color: col.ink2 });
      // analysers
      for (let i = 0; i < k; i++) {
        const x = xs[i + 1]!;
        ctx.save();
        ctx.fillStyle = col.paper2;
        ctx.strokeStyle = col.ink2;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.rect(x - bw / 2, cy - bh / 2, bw, bh);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
        if (seq) {
          text(ctx, col, `מנתח ${i + 1}`, x, cy - 3, { dir: 'rtl', align: 'center', size: 10, color: col.ink3 });
          text(ctx, col, channelName(cfg.chain[i]!), x, cy + 11, { align: 'center', size: 12, weight: 700 });
          text(ctx, col, `${run.survive[i] ?? 0}`, x, cy + 30, { align: 'center', size: 11, color: col.ink2 });
        } else {
          text(ctx, col, d.sys === 'spin' ? 'σ·n̂' : 'Â', x, cy + 5, { align: 'center', size: 15, weight: 700, italic: true });
        }
      }
      // detector
      const dx = xs[n - 1]!;
      ctx.save();
      ctx.fillStyle = col.paper2;
      ctx.strokeStyle = col.ink2;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.rect(dx - 15, cy - 15, 30, 30);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
      text(ctx, col, seq ? `${passed(run)}` : `${run.n}`, dx, cy + 4, { align: 'center', size: 11, weight: 700 });
      text(ctx, col, seq ? 'עברו' : 'מדידות', dx, cy + 30, { dir: 'rtl', align: 'center', size: 11, color: col.ink2 });
      for (let i = 0; i < n - 1; i++) {
        const from = i === 0 ? xs[0]! + 13 : xs[i]! + bw / 2;
        const to = i === n - 2 ? dx - 16 : xs[i + 1]! - bw / 2;
        arrow(ctx, from, cy, to, cy, { color: col.ink2, width: 1.5, head: 7 });
      }
    }

    // ================= histogram: frequencies (filled) against Born (outline)
    {
      const R = L.hist;
      const top = R.y + 62;
      const base = R.y + R.h - 46;
      const x0 = R.x + 38;
      const x1 = R.x + R.w - 10;
      text(ctx, col, seq ? 'כמה ריצות עוברות כל מנתח' : 'תדירות מדודה מול הסתברות של בורן', R.x + R.w - 10, R.y + 14, { dir: 'rtl', align: 'right', size: 11, weight: 700, color: col.ink2 });
      legendRow(
        ctx,
        col,
        [
          {
            label: 'מדידה (סימולציה)',
            mark: (x, y) => {
              ctx.save();
              ctx.fillStyle = col.densityFill;
              ctx.strokeStyle = col.density;
              ctx.lineWidth = 1.6;
              ctx.fillRect(x, y - 5, 20, 10);
              ctx.strokeRect(x, y - 5, 20, 10);
              ctx.restore();
            },
          },
          {
            label: 'בורן',
            mark: (x, y) => {
              ctx.save();
              ctx.strokeStyle = col.curve;
              ctx.lineWidth = 2.2;
              ctx.strokeRect(x - 1, y - 7, 22, 14);
              ctx.restore();
            },
          },
        ],
        R.x + 10,
        R.y + 31,
      );
      const py = (v: number) => base - v * (base - top);
      // axis
      ctx.save();
      ctx.strokeStyle = withAlpha(col.ink3, 0.5);
      ctx.fillStyle = col.ink3;
      ctx.lineWidth = 1;
      for (const v of [0, 0.5, 1]) {
        ctx.setLineDash(v === 0 ? [] : [2, 4]);
        ctx.beginPath();
        ctx.moveTo(x0, py(v));
        ctx.lineTo(x1, py(v));
        ctx.stroke();
      }
      ctx.restore();
      for (const v of [0, 0.5, 1]) text(ctx, col, fmt(v, 1), x0 - 6, py(v) + 4, { align: 'right', size: 10, color: col.ink3 });
      const slot = (x1 - x0) / bars.length;
      const bw = Math.min(70, slot * 0.5);
      bars.forEach((b, i) => {
        const cx = x0 + slot * (i + 0.5);
        const h = b.freq * (base - top);
        ctx.save();
        ctx.fillStyle = col.densityFill;
        ctx.fillRect(cx - bw / 2, base - h, bw, h);
        ctx.strokeStyle = col.density;
        ctx.lineWidth = 1.6;
        ctx.strokeRect(cx - bw / 2, base - h, bw, h);
        const bh = b.born * (base - top);
        ctx.strokeStyle = col.curve;
        ctx.lineWidth = 2.4;
        ctx.strokeRect(cx - bw / 2 - 5, base - bh, bw + 10, bh);
        ctx.restore();
        const yv = base - Math.max(h, bh) - 6;
        text(ctx, col, `${fmt(b.freq, 3)}`, cx, yv, { align: 'center', size: 11, weight: 700 });
        text(ctx, col, seq ? b.label : b.label, cx, base + 14, { dir: seq ? 'rtl' : 'ltr', align: 'center', size: 12, weight: 700 });
        if (b.sub) text(ctx, col, b.sub, cx, base + 27, { dir: b.sub.startsWith('מרחב') ? 'rtl' : 'ltr', align: 'center', size: 10, color: col.ink2 });
        if (!narrow || bars.length <= 3) text(ctx, col, `n = ${b.count}`, cx, base + (b.sub ? 39 : 27), { align: 'center', size: 10, color: col.ink3 });
      });
      if (run.n === 0) text(ctx, col, 'עוד לא בוצעה מדידה: לחצו "מדידה אחת"', (x0 + x1) / 2, (top + base) / 2, { dir: 'rtl', align: 'center', size: 12, color: col.ink3 });
    }

    // ================= running mean and std (stats)
    if (L.stats) {
      const R = L.stats;
      text(ctx, col, 'ממוצע וסטיית תקן רצים מול מספר המדידות', R.x + R.w - 10, R.y + 14, { dir: 'rtl', align: 'right', size: 11, weight: 700, color: col.ink2 });
      const line = (color: string, dash: number[], w: number) => (x: number, y: number) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = w;
        ctx.setLineDash(dash);
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + 20, y);
        ctx.stroke();
        ctx.restore();
      };
      legendRow(
        ctx,
        col,
        [
          { label: 'ממוצע המדידות', mark: line(col.psiRe, [], 2.4) },
          { label: 'ערך התצפית', mark: line(col.psiRe, [2, 4], 1.8) },
        ],
        R.x + 10,
        R.y + 31,
      );
      legendRow(
        ctx,
        col,
        [
          { label: 'סטיית התקן', mark: line(col.psiIm, [6, 4], 2.4) },
          { label: 'אי-הוודאות', mark: line(col.psiIm, [2, 4], 1.8) },
        ],
        R.x + 10,
        R.y + 47,
      );
      const amax = Math.max(1, ...d.obs.values.map((v) => Math.abs(v))) * 1.15;
      const xmax = Math.max(1, Math.ceil(Math.log10(Math.max(10, run.n))));
      const box = insetBox(R, { l: 36, r: 12, t: 58, b: 24 });
      const plot = makePlot(
        box,
        { min: 0, max: xmax, ticks: Array.from({ length: xmax + 1 }, (_, i) => i), format: (v) => String(Math.round(10 ** v)) },
        { min: -amax, max: amax, ticks: niceTicks(-amax, amax, 5), format: (v) => fmt(v, 1) },
      );
      drawAxes(ctx, plot, col, { grid: true });
      text(ctx, col, 'N', box.x + box.w, box.y + box.h + 18, { align: 'right', italic: true, size: 11, color: col.ink2 });
      const hline = (v: number, color: string, dash: number[]) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.8;
        ctx.setLineDash(dash);
        ctx.beginPath();
        ctx.moveTo(box.x, plot.py(v));
        ctx.lineTo(box.x + box.w, plot.py(v));
        ctx.stroke();
        ctx.restore();
      };
      hline(expectA, col.psiRe, [2, 4]);
      hline(uncertA, col.psiIm, [2, 4]);
      const curve = (get: (h: Run['hist'][number]) => number, color: string, dash: number[]) => {
        ctx.save();
        ctx.beginPath();
        ctx.rect(box.x, box.y - 2, box.w, box.h + 4);
        ctx.clip();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.4;
        ctx.setLineDash(dash);
        ctx.lineJoin = 'round';
        ctx.beginPath();
        run.hist.forEach((h, i) => {
          const x = plot.px(Math.log10(Math.max(1, h.n)));
          const y = plot.py(get(h));
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.restore();
      };
      curve((h) => h.mean, col.psiRe, []);
      curve((h) => h.std, col.psiIm, [6, 4]);
    }

    // ================= phasor dials: the prepared state and the state after the last measurement
    if (L.dials) {
      const R = L.dials;
      const m = d.stateLabels.length;
      const half = R.w / 2;
      const rr = clamp(half / m / 2 - 8, 12, 22);
      const groups: { x: number; title: string; psi: CVec | null; color: string }[] = [
        { x: R.x, title: 'המצב המוכן', psi: d.psi, color: col.psiRe },
        { x: R.x + half, title: 'אחרי המדידה האחרונה', psi: run.last ? run.last.after : null, color: col.density },
      ];
      groups.forEach((g, gi) => {
        text(ctx, col, g.title, g.x + half - 8, R.y + 12, { dir: 'rtl', align: 'right', size: 11, weight: 700, color: col.ink2 });
        if (!g.psi) {
          text(ctx, col, 'טרם בוצעה מדידה', g.x + half / 2, R.y + 60, { dir: 'rtl', align: 'center', size: 11, color: col.ink3 });
          return;
        }
        for (let k = 0; k < m; k++) {
          const cx = g.x + (half / m) * (k + 0.5);
          drawPhasor(ctx, cx, R.y + 24 + rr, g.psi.re[k]!, g.psi.im[k]!, col, { radius: rr, color: g.color, caption: `|${d.stateLabels[k]}⟩` });
        }
        if (gi === 0) {
          ctx.save();
          ctx.strokeStyle = withAlpha(col.ink3, 0.4);
          ctx.lineWidth = 1;
          ctx.setLineDash([2, 4]);
          ctx.beginPath();
          ctx.moveTo(R.x + half, R.y + 4);
          ctx.lineTo(R.x + half, R.y + R.h - 4);
          ctx.stroke();
          ctx.restore();
        }
      });
    }
  };

  const { canvasRef, invalidate } = useFigureCanvas(draw, { worldWidth: 1.65, worldHeight: 1, animate: false });
  useEffect(invalidate, [cfg, run.n, boxW, run.counts.join(','), run.survive.join(',')]);

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key !== 'Enter') return;
    e.preventDefault();
    doRuns(e.altKey ? 1000 : e.shiftKey ? 10 : 1);
  };

  // ----- read-outs
  const out = (name: string, lead: string, shown: string | string[], value: number, extra: Record<string, string> = {}, tail?: ComponentChildren) => (
    <span data-readout={name} dir="ltr" {...extra}>
      <M>{lead}</M>{' '}
      <b class="q">
        <span data-value data-num={String(value)}>
          {(Array.isArray(shown) ? shown : [shown]).map((t, i) => (
            <>
              {i > 0 && ' '}
              <M key={i}>{t}</M>
            </>
          ))}
        </span>
      </b>
      {tail && <M>{tail}</M>}
    </span>
  );
  const listText = (v: number[], dd = 3) => v.map((x, k) => `${d.labels[k]}: ${fmt(x, dd)}`);
  const unit = d.sys === 'spin' ? <> ħ/2</> : undefined;
  const readout = (
    <>
      {out('N', 'N =', String(run.n), run.n)}
      {!seq && out('freq', 'תדירות', listText(freq), freq.reduce((a, b) => a + b, 0), { 'data-probs': freq.map((x) => x.toFixed(6)).join(',') })}
      {!seq && out('born', 'בורן', listText(born), born.reduce((a, b) => a + b, 0), { 'data-probs': born.map((x) => x.toFixed(6)).join(',') })}
      {!seq && out('dev', 'הסטייה המרבית מבורן', fmt(dev), dev)}
      {!seq && out('stateAfter', 'אחרי:', run.last ? stateText(run.last.after, d.stateLabels).split(' · ') : '—', run.last ? 1 : 0, { 'data-outcome': String(run.last ? run.last.k : -1) })}
      {seq && out('Pchain', 'הסתברות השרשרת', fmt(chainP[chainP.length - 1] ?? 0), chainP[chainP.length - 1] ?? 0, { 'data-stages': chainP.map((x) => x.toFixed(6)).join(',') })}
      {seq && out('fracChain', 'שיעור שעבר', fmt(fracChain(run)), fracChain(run))}
      {cfg.mode === 'stats' && out('mean', 'ממוצע המדידות', fmt(mean), mean, {}, unit)}
      {cfg.mode === 'stats' && out('std', 'סטיית התקן', fmt(std), std, {}, unit)}
      {cfg.mode === 'stats' && out('expect', 'ערך התצפית ⟨A⟩', fmt(expectA), expectA, {}, unit)}
      {cfg.mode === 'stats' && out('uncert', 'אי-הוודאות ΔA', fmt(uncertA), uncertA, {}, unit)}
    </>
  );

  // ----- controls
  const offered = (props.modes ?? MODES).filter((m): m is Mode => isMode(m));
  const btn = (label: string, times: number) => (
    <button type="button" class="toggle" onClick={() => doRuns(times)}>
      {label}
    </button>
  );
  const setChain = (chain: Analyser[]) => newExperiment({ ...cfg, chain });
  const editChain = (i: number, patch: Partial<Analyser>) => setChain(cfg.chain.map((a, j) => (j === i ? { ...a, ...patch } : a)));
  const comp = (k: number) => {
    const c = cfg.psi[k]!;
    return { mod: Math.hypot(c[0]!, c[1]!), ph: wrapPhi(Math.atan2(c[1]!, c[0]!)) };
  };
  const setComp = (k: number, mod: number, ph: number) =>
    newExperiment({ ...cfg, psi: cfg.psi.map((c, j) => (j === k ? [mod * Math.cos(ph), mod * Math.sin(ph)] : c)) });

  const three = d.sys === 'three';
  const controls = (
    <>
      {offered.length > 1 && (
        <div class="group" role="group" aria-label="סוג הניסוי">
          {offered.map((m) => (
            <Toggle key={m} label={MODE_LABEL[m]} on={cfg.mode === m} onChange={() => newExperiment({ ...cfg, mode: m })} />
          ))}
        </div>
      )}
      {!seq && (
        <div class="group" role="group" aria-label="המערכת">
          <Toggle label="ספין חצי" on={cfg.system === 'spin'} onChange={() => newExperiment({ ...cfg, system: 'spin' })} />
          <Toggle label="שלוש רמות" on={cfg.system === 'three'} onChange={() => newExperiment({ ...cfg, system: 'three' })} />
        </div>
      )}
      <div class="group" role="group" aria-label="מדידות">
        {btn('מדידה אחת', 1)}
        {btn('×10', 10)}
        {btn('×1000', 1000)}
        <button type="button" class="toggle" onClick={resetCounts}>
          איפוס ספירה
        </button>
      </div>
      {!three && (
        <>
          <WideSlider label="θ: זווית המצב מציר z" value={Math.round(deg(cfg.theta))} min={0} max={180} step={1} format={(x) => `${x}°`} onChange={(x) => newExperiment({ ...cfg, theta: rad(x) })} />
          <WideSlider label="φ: האזימוט של המצב" value={Math.round(deg(cfg.phi)) % 360} min={0} max={359} step={1} format={(x) => `${x}°`} onChange={(x) => newExperiment({ ...cfg, phi: rad(x) })} />
        </>
      )}
      {!three && !seq && (
        <>
          <WideSlider label="θ של ציר המנתח" value={Math.round(deg(cfg.axis.theta))} min={0} max={180} step={1} format={(x) => `${x}°`} onChange={(x) => newExperiment({ ...cfg, axis: { theta: rad(x), phi: cfg.axis.phi } })} />
          <WideSlider label="φ של ציר המנתח" value={Math.round(deg(cfg.axis.phi)) % 360} min={0} max={359} step={1} format={(x) => `${x}°`} onChange={(x) => newExperiment({ ...cfg, axis: { theta: cfg.axis.theta, phi: rad(x) } })} />
        </>
      )}
      {three && (
        <>
          <div class="group" role="group" aria-label="האופרטור">
            {OBS3.map((o) => (
              <Toggle key={o} label={<bdi dir="ltr">{OBS_LABEL[o]}</bdi>} on={cfg.observable === o} onChange={() => newExperiment({ ...cfg, observable: o })} />
            ))}
          </div>
          {[0, 1, 2].map((k) => (
            <WideSlider
              key={`m${k}`}
              label={`|c${k + 1}|: גודל המשרעת של רמה ${k + 1} (המצב מנורמל)`}
              value={Math.round(comp(k).mod * 100) / 100}
              min={0}
              max={1}
              step={0.01}
              format={(x) => fmt(x, 2)}
              onChange={(x) => setComp(k, x, comp(k).ph)}
            />
          ))}
          {[1, 2].map((k) => (
            <WideSlider
              key={`p${k}`}
              label={`הפאזה של c${k + 1}`}
              value={Math.round(deg(comp(k).ph)) % 360}
              min={0}
              max={359}
              step={1}
              format={(x) => `${x}°`}
              onChange={(x) => setComp(k, comp(k).mod, rad(x))}
            />
          ))}
        </>
      )}
      {seq &&
        cfg.chain.map((a, i) => (
          <div class="group" role="group" aria-label={`מנתח ${i + 1}`} key={i}>
            <span class="slider-label">מנתח {i + 1}</span>
            {AXES.map(([name, th, ph]) => {
              const on = Math.abs(a.theta - th) < 1e-6 && (th === 0 || Math.abs(wrapPhi(a.phi) - ph) < 1e-6);
              return <Toggle key={name} label={<bdi dir="ltr">{name}</bdi>} on={on} onChange={() => editChain(i, { theta: th, phi: ph })} />;
            })}
            <Toggle label={<bdi dir="ltr">+</bdi>} on={a.keep === 0} onChange={() => editChain(i, { keep: 0 })} />
            <Toggle label={<bdi dir="ltr">−</bdi>} on={a.keep === 1} onChange={() => editChain(i, { keep: 1 })} />
            {cfg.chain.length < MAX_CHAIN && (
              <button
                type="button"
                class="toggle"
                aria-label={`הוספת מנתח x אחרי מנתח ${i + 1}`}
                title="הוספת מנתח x אחריו"
                onClick={() => setChain([...cfg.chain.slice(0, i + 1), { theta: Math.PI / 2, phi: 0, keep: 0 }, ...cfg.chain.slice(i + 1)])}
              >
                ＋
              </button>
            )}
            {cfg.chain.length > 1 && (
              <button type="button" class="toggle" aria-label={`הסרת מנתח ${i + 1}`} title="הסרה" onClick={() => setChain(cfg.chain.filter((_, j) => j !== i))}>
                ✕
              </button>
            )}
          </div>
        ))}
      {seq &&
        cfg.chain.map((a, i) => (
          <WideSlider
            key={`t${i}`}
            label={`θ של מנתח ${i + 1}`}
            value={Math.round(deg(a.theta))}
            min={0}
            max={180}
            step={1}
            format={(x) => `${x}°`}
            onChange={(x) => editChain(i, { theta: rad(x) })}
          />
        ))}
    </>
  );

  return (
    <div ref={wrap}>
      <SimShell
        fig={props.id}
        label={`איור חי: ${MODE_LABEL[cfg.mode]}. ${run.n} מדידות. ${seq ? `הסתברות השרשרת ${fmt(chainP[chainP.length - 1] ?? 0)}, שיעור שעבר ${fmt(fracChain(run))}.` : `${d.labels.map((l, k) => `תוצאה ${l}: תדירות ${fmt(freq[k]!)}, בורן ${fmt(born[k]!)}`).join('; ')}.`} במקלדת: Enter מדידה אחת, Shift ו-Enter עשר, Alt ו-Enter אלף.`}
        canvasRef={canvasRef}
        aspect={aspectOf(boxW, cfg.mode)}
        live={live}
        tasks={tasks}
        onKeyDown={onKeyDown}
        onReset={() => {
          const f = fresh(props);
          cfgRef.current = f;
          eng.current = build(f, runsOf(props.runs));
          setCfg(f);
          bump();
          setLive('האיור אופס.');
        }}
        readout={readout}
        controls={controls}
      />
    </div>
  );
}
