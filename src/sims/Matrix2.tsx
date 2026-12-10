/**
 * Matrix2: a 2×2 complex matrix, its action on a ket, its eigenproblem and its commutation with another matrix
 * (lessons 2.3, 2.4, 2.5). Every complex number is drawn as a phasor dial (`core/phasor.ts`): the matrix is a grid of
 * four dials (its entries), a ket is two dials. Chapter 2 has no probabilities; nothing here is one. All numbers come
 * from the engine through `matrix2-model.ts`; the figure draws.
 *
 * MODES  'action' (default) | 'eigen' | 'commute'
 *   action   the matrix A (entries as dials), the input ket |ψ⟩ (θ, φ sliders), the output A|ψ⟩, and three badges
 *            "הרמיטי", "אוניטרי", "היטל", lit when the property holds (1e-9), each with its failing check when not.
 *   eigen    the eigenvalues on the real line (Hermitian A) or in the complex plane (otherwise: the figure says so), the
 *            two eigenvectors as phasor pairs, the spectral decomposition Σ a P_a as text, and f(A) (exp(iθA), A², √A)
 *            built from the spectral decomposition next to f applied entry by entry, with the distance between them.
 *   commute  a Hermitian B = a·1 + b·σ, ‖[A,B]‖, the common eigenbasis (drawn when ‖[A,B]‖ < 1e-9), and the basis
 *            change A' = U†AU (U = R_z(γ)R_y(χ), two sliders) with tr and det unchanged.
 *
 * Use:   <Spread figure={Matrix2} figureProps={{ mode: 'action', preset: 'pauli-x', tasks: ['make-hermitian'] }}>
 *        <Step fig="fig-2-3a" set={{ preset: 'hadamard' }}>
 *
 * PROPS (all optional; `id` is added by the Spread). Angles in radians.
 *   mode, preset   see PRESETS in matrix2-model.ts: 'pauli-x' | 'pauli-y' | 'pauli-z' | 'hadamard' | 'rotation' |
 *                  'projector' | 'degenerate' | 'non-normal' | 'custom-hermitian'. Defaults 'action', 'hadamard'.
 *   presets        the preset chips offered (default all).
 *   A              the matrix itself, [[re, im] × 4] in the order A11, A12, A21, A22 (sets the preset to "free").
 *   h              {a, bx, by, bz} of custom-hermitian (A = a·1 + b·σ). rank1: the strength s of `degenerate`
 *                  (A = 2·1 + s|+x⟩⟨+x|; s = 0 is the degenerate case).
 *   psi            the input ket [[re, im], [re, im]] (normalised by the figure, global phase dropped).
 *   B              {a, bx, by, bz}: the second matrix of the commute mode. fn: 'exp' | 'square' | 'sqrt'. fTheta: θ of exp(iθA).
 *   chi, gamma     the basis change U = R_z(γ)R_y(χ). tasks: the task ids below.
 * STEP KEYS  mode, preset, A, h, rank1, psi, B, fn, fTheta, chi, gamma.
 * CONTROLS   preset chips, per-entry modulus and phase sliders (action; editing an entry leaves the preset: "free"),
 *   the sliders of custom-hermitian or degenerate, θ and φ of the input ket, f chips, B sliders and chips, χ and γ,
 *   arrows (left/right φ, up/down θ of the input ket), reset ↺ "איפוס". All sliders dir="ltr".
 * READ-OUTS  data-readout = key, number in [data-value] and raw in [data-num] (complex: [data-num] is the real part,
 *   data-im the imaginary part):
 *   action   herm, unit, proj (data-num 1/0, the failing check in [data-fail]), det, tr, normIn, normOut.
 *   eigen    lam1, lam2 (ascending), overlap (|⟨v1|v2⟩|), trSum, detProd; text keys spectral, fA, fEntry, fDiff.
 *   commute  comm (‖[A,B]‖, Frobenius), tr, det, trP, detP (of A'); text key common.
 * TASKS (ticked only by the learner's own change, never by a step nor by the exact state the last step produced)
 *   make-hermitian (edit entries until A is Hermitian), real-eigen (Hermitian, eigenvalues 1 and 3), degenerate
 *   (Hermitian, equal eigenvalues), commute (B, not a multiple of 1, with ‖[A,B]‖ < 0.01 for a non-diagonal A).
 *   Nothing animates, so there is no play button and no time read-out.
 */

import { useEffect, useRef, useState } from 'preact/hooks';
import { Fragment, type ComponentChildren } from 'preact';
import * as C from '~/physics/complex';
import { markTask } from '~/progress/store';
import { subscribeSteps, type StepState } from '~/ui/steps';
import { useFigureCanvas, type FrameInfo, type Palette } from './core/canvas';
import { withAlpha } from './core/ink';
import { iso } from './core/iso';
import { M, MathText } from './core/MathText';
import { drawPhasor, formatPhasor } from './core/phasor';
import { niceTicks } from './core/plot';
import SimShell, { Toggle, WideSlider, type TaskDef } from './core/SimShell';
import {
  FNS,
  MODES,
  PRESETS,
  TAU,
  anglesOfKet,
  clamp,
  copyEntries,
  deg,
  degenerateEntries,
  distance,
  fEntrywise,
  flowLayout,
  fmt,
  fmtC,
  fSpectral,
  hermitianFrom,
  polarEntry,
  presetEntries,
  rad,
  readouts,
  spectralTerms,
  taskDone,
  wrapPhi,
  DEFAULT_B,
  DEFAULT_HERM,
  DEFAULT_RANK1,
  type Entries,
  type FnId,
  type HermParams,
  type Ket2,
  type Mode,
  type PresetId,
  type Readouts,
  type State,
} from './matrix2-model';

export interface Matrix2Props {
  id: string;
  mode?: Mode;
  preset?: PresetId;
  presets?: string[];
  A?: [number, number][];
  h?: HermParams;
  rank1?: number;
  psi?: [number, number][];
  B?: HermParams;
  fn?: FnId;
  fTheta?: number;
  theta?: number;
  phi?: number;
  chi?: number;
  gamma?: number;
  tasks?: string[];
}

const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const isMode = (v: unknown): v is Mode => typeof v === 'string' && (MODES as string[]).includes(v);
const isPreset = (v: unknown): v is PresetId => typeof v === 'string' && (PRESETS as string[]).includes(v);
const isFn = (v: unknown): v is FnId => typeof v === 'string' && (FNS as string[]).includes(v);
const isHerm = (v: unknown): v is HermParams => !!v && typeof v === 'object' && ['a', 'bx', 'by', 'bz'].every((k) => num((v as Record<string, unknown>)[k]));
const isPairs = (v: unknown, n: number): v is [number, number][] =>
  Array.isArray(v) && v.length === n && v.every((p) => Array.isArray(p) && p.length === 2 && num(p[0]) && num(p[1]));

const HRANGE = { a: [-2, 3], b: [-2, 2] } as const;
const clampH = (h: HermParams): HermParams => ({
  a: clamp(h.a, HRANGE.a[0], HRANGE.a[1]),
  bx: clamp(h.bx, HRANGE.b[0], HRANGE.b[1]),
  by: clamp(h.by, HRANGE.b[0], HRANGE.b[1]),
  bz: clamp(h.bz, HRANGE.b[0], HRANGE.b[1]),
});

function norm(s: State): State {
  return { ...s, theta: clamp(s.theta, 0, Math.PI), phi: wrapPhi(s.phi), s: clamp(s.s, 0, 2), fTheta: clamp(s.fTheta, 0, Math.PI), chi: clamp(s.chi, 0, Math.PI), gamma: clamp(s.gamma, 0, TAU), h: clampH(s.h), B: clampH(s.B) };
}

const pairsToEntries = (p: [number, number][]): Entries => p.map(([re, im]) => ({ re, im })) as Entries;

const fresh = (p: Matrix2Props): State => {
  const h = isHerm(p.h) ? p.h : { ...DEFAULT_HERM };
  const sRank = num(p.rank1) ? p.rank1 : DEFAULT_RANK1;
  const preset: State['preset'] = isPairs(p.A, 4) ? 'free' : isPreset(p.preset) ? p.preset : 'hadamard';
  const A = isPairs(p.A, 4) ? pairsToEntries(p.A) : presetEntries(preset as PresetId, { h, s: sRank });
  let theta = num(p.theta) ? p.theta : Math.PI / 3;
  let phi = num(p.phi) ? p.phi : Math.PI / 4;
  if (isPairs(p.psi, 2)) {
    const k: Ket2 = [{ re: p.psi[0]![0], im: p.psi[0]![1] }, { re: p.psi[1]![0], im: p.psi[1]![1] }];
    ({ theta, phi } = anglesOfKet(k));
  }
  return norm({
    mode: isMode(p.mode) ? p.mode : 'action',
    preset,
    A,
    h,
    s: sRank,
    theta,
    phi,
    B: isHerm(p.B) ? p.B : { ...DEFAULT_B },
    fn: isFn(p.fn) ? p.fn : 'exp',
    fTheta: num(p.fTheta) ? p.fTheta : 1,
    chi: num(p.chi) ? p.chi : 0,
    gamma: num(p.gamma) ? p.gamma : 0,
  });
};

function applyStep(prev: State, st: StepState): State {
  const n: State = { ...prev };
  if (isMode(st.mode)) n.mode = st.mode;
  if (isHerm(st.h)) n.h = st.h;
  if (num(st.rank1)) n.s = st.rank1;
  if (isPreset(st.preset)) {
    n.preset = st.preset;
    n.A = presetEntries(st.preset, { h: n.h, s: n.s });
  } else if (isPairs(st.A, 4)) {
    n.preset = 'free';
    n.A = pairsToEntries(st.A);
  } else if (n.preset === 'custom-hermitian' && isHerm(st.h)) n.A = hermitianFrom(n.h);
  else if (n.preset === 'degenerate' && num(st.rank1)) n.A = degenerateEntries(n.s);
  if (isPairs(st.psi, 2)) {
    const k: Ket2 = [{ re: st.psi[0]![0], im: st.psi[0]![1] }, { re: st.psi[1]![0], im: st.psi[1]![1] }];
    const a = anglesOfKet(k);
    n.theta = a.theta;
    n.phi = a.phi;
  }
  if (num(st.theta)) n.theta = st.theta;
  if (num(st.phi)) n.phi = st.phi;
  if (isHerm(st.B)) n.B = st.B;
  if (isFn(st.fn)) n.fn = st.fn;
  if (num(st.fTheta)) n.fTheta = st.fTheta;
  if (num(st.chi)) n.chi = st.chi;
  if (num(st.gamma)) n.gamma = st.gamma;
  return norm(n);
}

const keyOf = (s: State) =>
  [
    s.mode,
    s.preset,
    s.A.map((z) => `${z.re.toFixed(6)},${z.im.toFixed(6)}`).join(';'),
    s.theta.toFixed(5),
    s.phi.toFixed(5),
    [s.B.a, s.B.bx, s.B.by, s.B.bz].map((x) => x.toFixed(4)).join(','),
    s.fn,
    s.fTheta.toFixed(4),
    s.chi.toFixed(4),
    s.gamma.toFixed(4),
  ].join('|');

const MODE_LABEL: Record<Mode, string> = { action: 'פעולה', eigen: 'ערכים עצמיים', commute: 'חילוף' };

const TASK_LABEL: Record<string, string> = {
  'make-hermitian': `ערכו את איברי המטריצה (מודול ופאזה) עד שהיא הרמיטית: ${iso('A₁₂ = A₂₁*')} והאלכסון ממשי. התחילו ממטריצה שאינה הרמיטית.`,
  'real-eigen': `בנו מטריצה הרמיטית עם הערכים העצמיים ${iso('1')} ו-${iso('3')} (בתוך ${iso('0.01')}).`,
  degenerate: `הביאו את שני הערכים העצמיים להיות שווים: אז כל קט הוא וקטור עצמי, והמטריצה היא כפולה של ${iso('1')}.`,
  commute: `בחרו מטריצה ${iso('B')}, שאינה כפולה של ${iso('1')}, המחליפה עם ${iso('A')} הלא-אלכסונית: ${iso('‖[A,B]‖ < 0.01')}.`,
};

const PRESET_LABEL: Record<PresetId, ComponentChildren> = {
  'pauli-x': <bdi dir="ltr">σx</bdi>,
  'pauli-y': <bdi dir="ltr">σy</bdi>,
  'pauli-z': <bdi dir="ltr">σz</bdi>,
  hadamard: <bdi dir="ltr">H</bdi>,
  rotation: 'סיבוב',
  projector: 'היטל',
  degenerate: 'מנוון',
  'non-normal': 'לא נורמלית',
  'custom-hermitian': 'הרמיטית חופשית',
};

const FN_LABEL: Record<FnId, ComponentChildren> = {
  exp: <bdi dir="ltr">exp(iθA)</bdi>,
  square: <bdi dir="ltr">A²</bdi>,
  sqrt: <bdi dir="ltr">√A</bdi>,
};

const FN_NAME: Record<FnId, string> = { exp: 'exp(iθA)', square: 'A²', sqrt: '√A' };

// ----- layout (CSS px)

const NARROW_W = 480;
const TITLE_H = 28;
const GAP = 10;
const PAD = 8;
const TOP = 26;

interface Cell {
  re: number;
  im: number;
  cap: string;
}
type Item =
  | { kind: 'grid'; title: string; word: string; cols: number; cells: Cell[]; color: string; scale: number; w: number; h: number }
  | { kind: 'line'; w: number; h: number }
  | { kind: 'plane'; w: number; h: number };

const dialR = (W: number) => (W < NARROW_W ? 21 : 27);
const cellW = (r: number) => 2 * r + 20;
const cellH = (r: number) => 2 * r + 42;

function grid(title: string, word: string, cols: number, cells: Cell[], color: string, r: number, scaleBy = false): Item {
  const rows = Math.ceil(cells.length / cols);
  let scale = 1;
  if (scaleBy) for (const c of cells) scale = Math.max(scale, Math.hypot(c.re, c.im));
  return { kind: 'grid', title, word, cols, cells, color, scale, w: Math.max(cols * cellW(r), 96), h: TITLE_H + rows * cellH(r) };
}

const entryCells = (e: Entries): Cell[] => e.map((z, k) => ({ re: z.re, im: z.im, cap: ['A₁₁', 'A₁₂', 'A₂₁', 'A₂₂'][k]! }));
const matCells = (e: Entries, name: string): Cell[] => e.map((z, k) => ({ re: z.re, im: z.im, cap: `${name}${['₁₁', '₁₂', '₂₁', '₂₂'][k]}` }));
const ketCells = (k: Ket2): Cell[] => k.map((z, j) => ({ re: z.re, im: z.im, cap: `|${j + 1}⟩` }));

interface Scene {
  items: Item[];
  pos: { x: number; y: number }[];
  height: number;
  colors: { A: string; in: string; out: string; v1: string; v2: string; B: string; Ap: string; common: string };
}

const planeSize = (W: number) => Math.round(Math.min(150, W - 60));

function buildScene(s: State, r: Readouts, W: number, col: Palette): Scene {
  const dr = dialR(W);
  const colors = { A: col.curve, in: col.psiRe, out: col.density, v1: col.psiRe, v2: col.psiIm, B: col.level, Ap: col.curve2, common: col.classical };
  const items: Item[] = [];
  const full = Math.max(120, W - 2 * PAD);
  if (s.mode === 'action') {
    items.push(grid('Â', 'המטריצה', 2, entryCells(s.A), colors.A, dr, true));
    items.push(grid('|ψ⟩', 'קלט', 2, ketCells(r.psi), colors.in, dr, true));
    items.push(grid('Â|ψ⟩', 'פלט', 2, ketCells(r.out), colors.out, dr, true));
  } else if (s.mode === 'eigen') {
    items.push(r.eig.hermitian ? { kind: 'line', w: full, h: 66 } : { kind: 'plane', w: full, h: 38 + planeSize(W) + 8 });
    items.push(grid('Â', 'המטריצה', 2, entryCells(s.A), colors.A, dr, true));
    const e = r.eig;
    const lab = (k: number) => `v${k + 1}`;
    items.push(grid(lab(0), 'וקטור עצמי', 2, ketCells(e.vectors[0]), colors.v1, dr));
    if (!e.defective) items.push(grid(lab(1), 'וקטור עצמי', 2, ketCells(e.vectors[1]), colors.v2, dr));
  } else {
    items.push(grid('Â', 'המטריצה', 2, entryCells(s.A), colors.A, dr, true));
    items.push(grid('B̂', 'המטריצה', 2, matCells(r.Bm, 'B'), colors.B, dr, true));
    items.push(grid('Â′ = U†ÂU', 'אחרי שינוי בסיס', 2, matCells(r.Ap, 'A′'), colors.Ap, dr, true));
    if (r.common) {
      const cells: Cell[] = [];
      r.common.vectors.forEach((v, k) => v.forEach((z, j) => cells.push({ re: z.re, im: z.im, cap: `v${k + 1}: |${j + 1}⟩` })));
      items.push(grid('', 'בסיס עצמי משותף', 2, cells, colors.common, dr));
    }
  }
  const f = flowLayout(items, W - 2 * PAD, GAP);
  return { items, pos: f.pos, height: f.height + 2 * PAD + TOP, colors };
}

// ----- canvas text

interface TextOpts {
  align?: CanvasTextAlign;
  color?: string;
  size?: number;
  weight?: number | string;
  dir?: 'ltr' | 'rtl';
  base?: CanvasTextBaseline;
}
function text(ctx: CanvasRenderingContext2D, c: Palette, s: string, x: number, y: number, o: TextOpts = {}) {
  ctx.save();
  ctx.font = `${o.weight ?? 500} ${o.size ?? 12}px ${c.fontUi}`;
  ctx.direction = o.dir ?? 'ltr';
  ctx.textAlign = o.align ?? 'left';
  ctx.textBaseline = o.base ?? 'alphabetic';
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

/** a 2×2 matrix as two short lines between brackets */
function MatView(p: { e: Entries; d?: number }) {
  const d = p.d ?? 2;
  const row = (a: C.Complex, b: C.Complex) => `${fmtC(a, d)},  ${fmtC(b, d)}`;
  return (
    <span dir="ltr" style={{ display: 'inline-flex', flexDirection: 'column', verticalAlign: 'middle', padding: '0 6px', borderInline: '2px solid var(--ink-3)', borderRadius: '4px', lineHeight: 1.35 }}>
      <M>{row(p.e[0], p.e[1])}</M>
      <M>{row(p.e[2], p.e[3])}</M>
    </span>
  );
}

const Sub = ['₁', '₂'];

export default function Matrix2(props: Matrix2Props) {
  const [s, setS] = useState<State>(() => fresh(props));
  const [live, setLive] = useState('');
  const [wrap, boxW] = useWidth();
  const sRef = useRef(s);
  sRef.current = s;
  const stepKey = useRef<string | null>(null);
  const paletteRef = useRef<Palette | null>(null);

  const r = readouts(s);
  const rRef = useRef(r);
  rRef.current = r;
  const tasks: TaskDef[] = (props.tasks ?? []).map((id) => ({ id, label: <MathText text={TASK_LABEL[id] ?? id} /> }));

  const checkTasks = (next: State) => {
    const rr = readouts(next);
    for (const id of props.tasks ?? []) if (taskDone(id, next, rr)) markTask(`${props.id}:${id}`);
  };

  /** The learner's own change: the only path that can tick a task (see the header). */
  const userSet = (raw: State) => {
    const next = norm(raw);
    const changed = keyOf(next) !== keyOf(sRef.current);
    sRef.current = next;
    setS(next);
    if (!changed || keyOf(next) === stepKey.current) return;
    checkTasks(next);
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
      const p = r.props;
      const parts: string[] = [`${MODE_LABEL[s.mode]}.`];
      if (s.mode === 'action') {
        parts.push(`${p.herm ? 'הרמיטי' : 'לא הרמיטי'}, ${p.unit ? 'אוניטרי' : 'לא אוניטרי'}, ${p.proj ? 'היטל' : 'לא היטל'}.`);
        parts.push(iso(`‖Â|ψ⟩‖ = ${fmt(r.normOut)}`));
      } else if (s.mode === 'eigen') {
        parts.push(iso(`λ₁ = ${fmtC(r.eig.values[0], 2)}`), `${iso(`λ₂ = ${fmtC(r.eig.values[1], 2)}`)}.`, iso(`|⟨v₁|v₂⟩| = ${fmt(r.eig.overlap, 2)}`));
      } else {
        parts.push(iso(`‖[A,B]‖ = ${fmt(r.comm)}`), r.common ? 'יש בסיס עצמי משותף.' : 'אין בסיס עצמי משותף.');
      }
      setLive(parts.join(' '));
    }, 300);
    return () => clearTimeout(id);
  }, [s]);

  // ----- drawing
  const sceneAt = (W: number, col: Palette) => buildScene(sRef.current, rRef.current, W, col);
  const draw = ({ ctx, view: cv, palette: col }: FrameInfo) => {
    paletteRef.current = col;
    const st = sRef.current;
    const rr = rRef.current;
    const sc = sceneAt(cv.w, col);
    const dr = dialR(cv.w);
    sc.items.forEach((it, i) => {
      const x = PAD + sc.pos[i]!.x;
      const y = PAD + TOP + sc.pos[i]!.y;
      if (it.kind === 'grid') {
        const note = it.scale > 1.0001 ? `מעגל = ${fmt(it.scale, 2)}` : '';
        const mid = x + it.w / 2;
        if (it.title) {
          text(ctx, col, it.title, mid + 4, y + 12, { align: 'left', weight: 700, color: col.ink2 });
          text(ctx, col, it.word, mid - 4, y + 12, { align: 'right', dir: 'rtl', weight: 700, color: col.ink2 });
        } else text(ctx, col, it.word, mid, y + 12, { align: 'center', dir: 'rtl', weight: 700, color: col.ink2 });
        if (note) text(ctx, col, note, mid, y + 25, { align: 'center', dir: 'rtl', size: 10, color: col.ink3 });
        it.cells.forEach((cell, k) => {
          const rowI = Math.floor(k / it.cols);
          const colI = k % it.cols;
          const cx = x + (it.w - it.cols * cellW(dr)) / 2 + (colI + 0.5) * cellW(dr);
          const cy = y + TITLE_H + rowI * cellH(dr) + 4 + dr;
          drawPhasor(ctx, cx, cy, cell.re / it.scale, cell.im / it.scale, col, { radius: dr, color: it.color, caption: cell.cap, showText: false });
          text(ctx, col, formatPhasor(cell.re, cell.im), cx, cy + dr + 29, { align: 'center', color: col.ink2 });
        });
      } else if (it.kind === 'line') {
        const vals = rr.eig.values.map((z) => z.re);
        const e = Math.max(1.2, Math.max(...vals.map(Math.abs)) * 1.15);
        const x0 = x + 14;
        const x1 = x + it.w - 14;
        const px = (v: number) => x0 + ((v + e) / (2 * e)) * (x1 - x0);
        const ay = y + 40;
        text(ctx, col, 'ערכים עצמיים על הישר הממשי', x + it.w / 2, y + 12, { align: 'center', dir: 'rtl', weight: 700, color: col.ink2 });
        ctx.save();
        ctx.strokeStyle = col.ink2;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(x0, ay);
        ctx.lineTo(x1, ay);
        ctx.stroke();
        for (const t of niceTicks(-e, e, cv.w < NARROW_W ? 5 : 7)) {
          ctx.beginPath();
          ctx.moveTo(px(t), ay - 3);
          ctx.lineTo(px(t), ay + 3);
          ctx.stroke();
          text(ctx, col, fmt(t, Math.abs(t - Math.round(t)) < 1e-9 ? 0 : 1), px(t), ay + 16, { align: 'center', size: 11, color: col.ink3 });
        }
        ctx.restore();
        rr.eig.values.forEach((z, k) => {
          const mx = px(z.re);
          ctx.save();
          ctx.fillStyle = k === 0 ? col.psiRe : col.paper;
          ctx.strokeStyle = k === 0 ? col.psiRe : col.psiIm;
          ctx.lineWidth = 2;
          ctx.beginPath();
          if (k === 0) ctx.arc(mx, ay, 6, 0, TAU);
          else ctx.rect(mx - 5.5, ay - 5.5, 11, 11);
          if (k === 1) {
            ctx.fillStyle = col.paper;
          }
          ctx.fill();
          ctx.stroke();
          ctx.restore();
        });
        if (rr.eig.degenerate) text(ctx, col, `λ₁ = λ₂ = ${fmt(vals[0]!, 2)}`, px(vals[0]!), ay - 12, { align: 'center', size: 12, weight: 600 });
        else
          rr.eig.values.forEach((z, k) => {
            const near = Math.abs(px(rr.eig.values[0]!.re) - px(rr.eig.values[1]!.re)) < 70;
            text(ctx, col, `λ${Sub[k]} = ${fmt(z.re, 2)}`, clamp(px(z.re) + (near ? (k === 0 ? -6 : 6) : 0), x + 40, x + it.w - 40), ay - 12, { align: near ? (k === 0 ? 'right' : 'left') : 'center', size: 12, weight: 600 });
          });
      } else {
        const P = planeSize(cv.w);
        const e = Math.max(1.5, Math.max(...rr.eig.values.map((z) => Math.hypot(z.re, z.im))) * 1.2);
        const bx = x + (it.w - P) / 2;
        const by = y + 38;
        const px = (v: number) => bx + ((v + e) / (2 * e)) * P;
        const py = (v: number) => by + P - ((v + e) / (2 * e)) * P;
        text(ctx, col, 'המטריצה אינה הרמיטית:', x + it.w / 2, y + 12, { align: 'center', dir: 'rtl', weight: 700, color: col.ink2 });
        text(ctx, col, 'הערכים העצמיים במישור המרוכב', x + it.w / 2, y + 27, { align: 'center', dir: 'rtl', weight: 700, color: col.ink2 });
        ctx.save();
        ctx.strokeStyle = withAlpha(col.ink3, 0.5);
        ctx.lineWidth = 1;
        ctx.strokeRect(bx, by, P, P);
        ctx.strokeStyle = col.ink2;
        ctx.beginPath();
        ctx.moveTo(bx, py(0));
        ctx.lineTo(bx + P, py(0));
        ctx.moveTo(px(0), by);
        ctx.lineTo(px(0), by + P);
        ctx.stroke();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = withAlpha(col.ink3, 0.8);
        ctx.beginPath();
        ctx.arc(px(0), py(0), (P / (2 * e)) * 1, 0, TAU);
        ctx.stroke();
        ctx.restore();
        text(ctx, col, 'Re', bx + P - 2, py(0) - 4, { align: 'right', size: 11, color: col.ink3 });
        text(ctx, col, 'Im', px(0) + 4, by + 11, { size: 11, color: col.ink3 });
        rr.eig.values.forEach((z, k) => {
          const mx = px(z.re);
          const my = py(z.im);
          ctx.save();
          ctx.fillStyle = k === 0 ? col.psiRe : col.paper;
          ctx.strokeStyle = k === 0 ? col.psiRe : col.psiIm;
          ctx.lineWidth = 2;
          ctx.beginPath();
          if (k === 0) ctx.arc(mx, my, 6, 0, TAU);
          else ctx.rect(mx - 5.5, my - 5.5, 11, 11);
          ctx.fill();
          ctx.stroke();
          ctx.restore();
          text(ctx, col, `λ${Sub[k]} = ${fmtC(z, 2)}`, mx + (z.re >= 0 ? -9 : 9), my + (k === 0 ? -10 : 17), { align: z.re >= 0 ? 'right' : 'left', size: 12, weight: 600 });
        });
        void st;
      }
    });
  };

  const scene = buildScene(s, r, boxW, paletteRef.current ?? ({ curve: '', psiRe: '', psiIm: '', density: '', level: '', curve2: '', classical: '' } as unknown as Palette));
  const { canvasRef, invalidate } = useFigureCanvas(draw, { worldWidth: 1.6, worldHeight: 1, animate: false });
  useEffect(invalidate, [s, boxW, scene.height]);

  const onKeyDown = (e: KeyboardEvent) => {
    const k = e.key;
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(k)) return;
    e.preventDefault();
    const step = rad(e.shiftKey ? 30 : 5);
    const cur = sRef.current;
    if (k === 'ArrowLeft') userSet({ ...cur, phi: cur.phi - step });
    else if (k === 'ArrowRight') userSet({ ...cur, phi: cur.phi + step });
    else if (k === 'ArrowUp') userSet({ ...cur, theta: cur.theta - step });
    else userSet({ ...cur, theta: cur.theta + step });
  };

  // ----- read-outs
  const out = (name: string, lead: string, z: C.Complex | number, d = 3, extra: Record<string, string> = {}, tail?: string) => {
    const cz: C.Complex = typeof z === 'number' ? { re: z, im: 0 } : z;
    return (
      <span data-readout={name} dir="ltr" data-im={String(cz.im)} {...extra}>
        <M>{lead}</M>{' '}
        <b class="q">
          <span data-value data-num={String(cz.re)}>
            <M>{fmtC(cz, d)}</M>
          </span>
        </b>
        {tail && <M>{tail}</M>}
      </span>
    );
  };
  const badge = (name: string, label: string, on: boolean, fail: string | null) => (
    <span
      data-readout={name}
      data-on={on ? '1' : '0'}
      style={{
        display: 'inline-flex',
        gap: '6px',
        alignItems: 'center',
        padding: '2px 12px',
        borderRadius: '999px',
        border: on ? '2px solid var(--ink)' : '1.5px dashed var(--ink-3)',
        background: on ? 'var(--paper)' : 'transparent',
        color: on ? 'var(--ink)' : 'var(--ink-3)',
        fontWeight: on ? 700 : 500,
      }}
    >
      <span data-value data-num={on ? '1' : '0'} aria-label={on ? 'מתקיים' : 'לא מתקיים'}>
        {on ? '✓' : '✗'}
      </span>
      {label}
      {fail && (
        <span data-fail style={{ fontWeight: 400, color: 'var(--ink-2)' }}>
          <M>{fail}</M>
        </span>
      )}
    </span>
  );

  const eig = r.eig;
  const terms = s.mode === 'eigen' ? spectralTerms(s.A, eig) : null;
  const fA = s.mode === 'eigen' ? fSpectral(s.A, s.fn, s.fTheta) : null;
  const fE = s.mode === 'eigen' ? fEntrywise(s.A, s.fn, s.fTheta) : null;
  const fDiff = fA && fE ? distance(fA, fE) : null;
  const fName = s.fn === 'exp' ? `exp(i·${fmt(s.fTheta, 2)}·A)` : FN_NAME[s.fn];

  const readout = (
    <>
      {s.mode === 'action' && (
        <>
          {badge('herm', 'הרמיטי', r.props.herm, r.props.hermFail)}
          {badge('unit', 'אוניטרי', r.props.unit, r.props.unitFail)}
          {badge('proj', 'היטל', r.props.proj, r.props.projFail)}
          {out('det', 'det A =', r.det)}
          {out('tr', 'tr A =', r.tr)}
          {out('normIn', '‖|ψ⟩‖ =', r.normIn)}
          {out('normOut', '‖A|ψ⟩‖ =', r.normOut)}
        </>
      )}
      {s.mode === 'eigen' && (
        <>
          {out('lam1', 'λ₁ =', eig.values[0], 3)}
          {out('lam2', 'λ₂ =', eig.values[1], 3)}
          {out('overlap', '|⟨v₁|v₂⟩| =', eig.overlap)}
          {out('trSum', 'λ₁ + λ₂ =', r.trSum)}
          {out('detProd', 'λ₁·λ₂ =', r.detProd)}
          <span data-readout="spectral" style={{ flexBasis: '100%' }}>
            {eig.defective ? (
              <span data-value>למטריצה ערך עצמי כפול ווקטור עצמי אחד בלבד: אין לה פירוק ספקטרלי.</span>
            ) : (
              <span data-value>
                <MathText text={`הפירוק הספקטרלי ${iso(eig.degenerate ? `A = ${fmtC(eig.values[0], 2)}·1` : 'A = λ₁P₁ + λ₂P₂')}`} />
                {eig.degenerate ? ' (ערך עצמי אחד, כל קט הוא וקטור עצמי)' : ''}
                {terms && !eig.degenerate && (
                  <span style={{ display: 'inline-flex', gap: '14px', flexWrap: 'wrap', marginInlineStart: '10px', verticalAlign: 'middle' }}>
                    {terms.map((t, k) => (
                      <span key={k} dir="ltr">
                        <M>{`P${Sub[k]} =`}</M> <MatView e={t.P} />
                      </span>
                    ))}
                  </span>
                )}
                {!eig.hermitian && !eig.degenerate && ' (ההיטלים אינם אורתוגונליים: המטריצה אינה נורמלית או שאינה הרמיטית)'}
              </span>
            )}
          </span>
          <span data-readout="fA" style={{ flexBasis: '100%' }}>
            <span data-value data-num={fA ? '1' : '0'}>
              {fA ? (
                <>
                  <M>{`f(A) = ${fName}`}</M> מהפירוק הספקטרלי <MatView e={fA} />
                </>
              ) : !eig.hermitian ? (
                'f(A) מוגדרת כאן מהפירוק הספקטרלי של מטריצה הרמיטית: בחרו מטריצה הרמיטית.'
              ) : (
                'לא מוגדרת: √A דורש ערכים עצמיים אי-שליליים.'
              )}
            </span>
          </span>
          {fA && fE && (
            <>
              <span data-readout="fEntry" style={{ flexBasis: '100%' }}>
                <span data-value data-num="1">
                  <M>f̃(A)</M>: הפעלת <M>{s.fn === 'exp' ? 'exp' : FN_NAME[s.fn]}</M> על כל איבר לחוד <MatView e={fE} />
                </span>
              </span>
              {out('fDiff', '‖f(A) − f̃(A)‖ =', fDiff ?? 0)}
            </>
          )}
        </>
      )}
      {s.mode === 'commute' && (
        <>
          {out('comm', '‖[A,B]‖ =', r.comm)}
          {out('tr', 'tr A =', r.tr)}
          {out('det', 'det A =', r.det)}
          {out('trP', 'tr A′ =', r.trP)}
          {out('detP', 'det A′ =', r.detP)}
          <span data-readout="common" style={{ flexBasis: '100%' }}>
            <span data-value data-num={r.common ? '1' : '0'}>
              {r.common ? (
                <>
                  <M>‖[A,B]‖ = 0</M>: יש בסיס עצמי משותף. <M>{`v₁: a = ${fmt(r.common.a[0], 2)}, b = ${fmt(r.common.b[0], 2)}`}</M>{' '}
                  <M>{`v₂: a = ${fmt(r.common.a[1], 2)}, b = ${fmt(r.common.b[1], 2)}`}</M>
                </>
              ) : (
                <>
                  <M>‖[A,B]‖ ≠ 0</M>: אין בסיס עצמי משותף.
                </>
              )}
            </span>
          </span>
        </>
      )}
    </>
  );

  // ----- controls
  const offered = (props.presets ?? PRESETS).filter(isPreset);
  const setPreset = (id: PresetId) => userSet({ ...s, preset: id, A: presetEntries(id, { h: s.h, s: s.s }) });
  const setEntry = (k: number, z: C.Complex) => {
    const A = copyEntries(s.A);
    A[k] = z;
    userSet({ ...s, preset: 'free', A });
  };
  const ENTRY = ['A₁₁', 'A₁₂', 'A₂₁', 'A₂₂'];
  const hs = (label: string, key: keyof HermParams, lo: number, hi: number) => (
    <WideSlider
      label={label}
      value={s.h[key]}
      min={lo}
      max={hi}
      step={0.05}
      format={(x) => fmt(x, 2)}
      onChange={(x) => {
        const h = { ...s.h, [key]: x };
        userSet({ ...s, h, A: s.preset === 'custom-hermitian' ? hermitianFrom(h) : s.A });
      }}
    />
  );
  const bs = (label: string, key: keyof HermParams, lo: number, hi: number) => (
    <WideSlider label={label} value={s.B[key]} min={lo} max={hi} step={0.05} format={(x) => fmt(x, 2)} onChange={(x) => userSet({ ...s, B: { ...s.B, [key]: x } })} />
  );
  const BPRESETS: [string, HermParams][] = [
    ['σx', { a: 0, bx: 1, by: 0, bz: 0 }],
    ['σy', { a: 0, bx: 0, by: 1, bz: 0 }],
    ['σz', { a: 0, bx: 0, by: 0, bz: 1 }],
    ['1', { a: 1, bx: 0, by: 0, bz: 0 }],
  ];
  const sameB = (b: HermParams) => Math.abs(b.a - s.B.a) + Math.abs(b.bx - s.B.bx) + Math.abs(b.by - s.B.by) + Math.abs(b.bz - s.B.bz) < 1e-9;

  return (
    <div ref={wrap}>
      <SimShell
        fig={props.id}
        label={`איור חי: מטריצה 2×2 מרוכבת, ${MODE_LABEL[s.mode]}. כל איבר ומרכיב מצויר כחץ במעגל (מודול ופאזה). ${s.mode === 'action' ? `${r.props.herm ? 'הרמיטית' : 'לא הרמיטית'}, ${r.props.unit ? 'אוניטרית' : 'לא אוניטרית'}, ${r.props.proj ? 'היטל' : 'לא היטל'}.` : ''} במקלדת: חצים משנים את הקט הנכנס.`}
        canvasRef={canvasRef}
        aspect={boxW / Math.max(120, scene.height)}
        live={live}
        tasks={tasks}
        onKeyDown={onKeyDown}
        onReset={() => {
          const f = fresh(props);
          sRef.current = f;
          setS(f);
          stepKey.current = null;
          setLive('האיור אופס.');
        }}
        readout={readout}
        controls={
          <>
            <div class="group" role="group" aria-label="מצב התצוגה">
              {MODES.map((m) => (
                <Toggle key={m} label={MODE_LABEL[m]} on={s.mode === m} onChange={() => userSet({ ...s, mode: m })} />
              ))}
            </div>
            {offered.length > 0 && (
              <div class="group" role="group" aria-label="מטריצה מוכנה">
                {offered.map((id) => (
                  <Toggle key={id} label={PRESET_LABEL[id]} on={s.preset === id} onChange={() => setPreset(id)} />
                ))}
              </div>
            )}
            {s.preset === 'custom-hermitian' && (
              <>
                {hs('a: המקדם של 1', 'a', HRANGE.a[0], HRANGE.a[1])}
                {hs('bx', 'bx', HRANGE.b[0], HRANGE.b[1])}
                {hs('by', 'by', HRANGE.b[0], HRANGE.b[1])}
                {hs('bz', 'bz', HRANGE.b[0], HRANGE.b[1])}
              </>
            )}
            {s.preset === 'degenerate' && (
              <WideSlider
                label="s: עוצמת החלק מדרגה 1 (s = 0: כפולה של 1)"
                value={s.s}
                min={0}
                max={2}
                step={0.05}
                format={(x) => fmt(x, 2)}
                onChange={(x) => userSet({ ...s, s: x, A: degenerateEntries(x) })}
              />
            )}
            {s.mode === 'action' && (
              <>
                <WideSlider label="θ של הקט הנכנס" value={Math.round(deg(s.theta))} min={0} max={180} step={1} format={(x) => `${x}°`} onChange={(x) => userSet({ ...s, theta: rad(x) })} />
                <WideSlider label="φ של הקט הנכנס" value={Math.round(deg(s.phi)) % 360} min={0} max={359} step={1} format={(x) => `${x}°`} onChange={(x) => userSet({ ...s, phi: rad(x) })} />
                {s.A.map((z, k) => (
                  <Fragment key={k}>
                    <WideSlider
                      key={`m${k}`}
                      label={`${ENTRY[k]}: מודול`}
                      value={Math.round(Math.hypot(z.re, z.im) * 100) / 100}
                      min={0}
                      max={3}
                      step={0.01}
                      format={(x) => fmt(x, 2)}
                      onChange={(x) => setEntry(k, polarEntry(x, Math.atan2(z.im, z.re)))}
                    />
                    <WideSlider
                      key={`p${k}`}
                      label={`${ENTRY[k]}: פאזה`}
                      value={Math.round(deg(wrapPhi(Math.atan2(z.im, z.re)))) % 360}
                      min={0}
                      max={359}
                      step={1}
                      format={(x) => `${x}°`}
                      onChange={(x) => setEntry(k, polarEntry(Math.hypot(z.re, z.im), rad(x)))}
                    />
                  </Fragment>
                ))}
              </>
            )}
            {s.mode === 'eigen' && (
              <>
                <div class="group" role="group" aria-label="הפונקציה f">
                  {FNS.map((f) => (
                    <Toggle key={f} label={FN_LABEL[f]} on={s.fn === f} onChange={() => userSet({ ...s, fn: f })} />
                  ))}
                </div>
                {s.fn === 'exp' && (
                  <WideSlider label="θ ב-exp(iθA)" value={s.fTheta} min={0} max={Math.PI} step={0.05} format={(x) => fmt(x, 2)} onChange={(x) => userSet({ ...s, fTheta: x })} />
                )}
              </>
            )}
            {s.mode === 'commute' && (
              <>
                <div class="group" role="group" aria-label="המטריצה B">
                  {BPRESETS.map(([name, b]) => (
                    <Toggle key={name} label={<bdi dir="ltr">{`B = ${name}`}</bdi>} on={sameB(b)} onChange={() => userSet({ ...s, B: b })} />
                  ))}
                </div>
                {bs('B: המקדם של 1', 'a', HRANGE.a[0], HRANGE.a[1])}
                {bs('B: bx', 'bx', HRANGE.b[0], HRANGE.b[1])}
                {bs('B: by', 'by', HRANGE.b[0], HRANGE.b[1])}
                {bs('B: bz', 'bz', HRANGE.b[0], HRANGE.b[1])}
                <WideSlider label="χ: סיבוב הבסיס סביב y" value={Math.round(deg(s.chi))} min={0} max={180} step={1} format={(x) => `${x}°`} onChange={(x) => userSet({ ...s, chi: rad(x) })} />
                <WideSlider label="γ: סיבוב הבסיס סביב z" value={Math.round(deg(s.gamma))} min={0} max={360} step={1} format={(x) => `${x}°`} onChange={(x) => userSet({ ...s, gamma: rad(x) })} />
              </>
            )}
          </>
        }
      />
    </div>
  );
}
