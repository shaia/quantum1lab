/**
 * KetPlane: kets of ℂ² drawn as phasors (lessons 2.1, 2.2). A ket |ψ⟩ = c₁|1⟩ + c₂|2⟩ is two phasor dials side by side
 * (an arrow of length |c| at the angle arg c in a unit circle, `core/phasor.ts`); the inner product ⟨φ|ψ⟩ and its
 * modulus are read off beside the dials. Chapter 2 has no probabilities: Σ|c|² is the squared norm, nothing more.
 *
 * MODES  'state' (default) | 'basis'
 *   state  two kets |ψ⟩, |φ⟩ as four dials. Drag an arrow tip (or use the sliders, or ← → ↑ ↓ on the selected dial) to
 *          set the modulus and phase of a component; "נרמול" normalises both kets. A bar shows |⟨φ|ψ⟩| against the
 *          Cauchy–Schwarz bound ‖φ‖‖ψ‖. Two sliders act on |ψ⟩: the global phase α (ψ → e^{iα}ψ, which must leave
 *          |⟨φ|ψ⟩| unchanged) and the relative phase δ (the second component only: |⟨φ|ψ⟩| changes).
 *   basis  one ket |ψ⟩ and a second orthonormal basis |1′⟩ = cosβ|1⟩ + e^{iγ}sinβ|2⟩, |2′⟩ = −e^{−iγ}sinβ|1⟩ + cosβ|2⟩:
 *          the components of |ψ⟩ in both bases as phasor pairs, and the new basis kets in the old one.
 *
 * Use:   <Spread figure={KetPlane} figureProps={{ mode: 'state', psi: [[0.6, 0], [0, 0.8]], phi: [[0.8, 0], [0, 0.6]], tasks: ['orthogonal'] }}>
 *        <Step fig="fig-2-1a" set={{ alpha: 1.2 }}>
 *
 * PROPS (all optional; `id` is added by the Spread). Components are [re, im] pairs of modulus ≤ 1; angles in radians
 * (the sliders show degrees).
 *   mode      'state' | 'basis'. Default 'state'.
 *   presets   the modes offered as chips (default both; a list of one mode: no chips).
 *   psi, phi  [[re, im], [re, im]]. Default ψ = (0.6, 0.8e^{iπ/3}), φ = (0.8, 0.6).
 *   beta      0 … π/2. Default π/6.   gamma  −π … π. Default 0.
 *   alpha     global phase of ψ, −π … π. Default 0.   relPhase  phase of ψ's second component alone, −π … π. Default 0.
 *   tasks     task ids below.
 * STEP KEYS  mode, psi, phi, beta, gamma, alpha, relPhase.
 * CONTROLS   drag an arrow tip, ← → (phase, Shift ×6) and ↑ ↓ (modulus) on the selected dial, sliders (dir="ltr"),
 *   chips, "נרמול", reset ↺ "איפוס".
 * READ-OUTS  data-readout = key, number in [data-value] (formatted) and [data-num] (raw).
 *   state  normPsi, normPhi (‖ψ‖, ‖φ‖), ipRe, ipIm, ipAbs (⟨φ|ψ⟩ and |⟨φ|ψ⟩|), csBound (‖φ‖‖ψ‖), globalPhase α and
 *          relPhase δ (degrees; ψ is the figure's effective ket e^{iα}(ψ₁, e^{iδ}ψ₂)).
 *   basis  c1, c2, c1p, c2p (moduli), sumSq (Σ|c|² in the old basis, [data-primed] the new one: equal), orthoCheck
 *          (|⟨1′|2′⟩|, 0), normPsi, beta, gamma (degrees).
 * TASKS (ticked only by the learner's own action, never by a step, nor by the exact state the last step produced)
 *   orthogonal, cs-equality, phase-invariant, basis-zero (see ketplane-model.ts, `taskDone`).
 */

import { useEffect, useRef, useState } from 'preact/hooks';
import type { ComponentChildren } from 'preact';
import { markTask } from '~/progress/store';
import { subscribeSteps, type StepState } from '~/ui/steps';
import { useFigureCanvas, type FrameInfo, type Palette } from './core/canvas';
import { withAlpha } from './core/ink';
import { iso } from './core/iso';
import { M, MathText } from './core/MathText';
import { drawPhasor } from './core/phasor';
import SimShell, { Toggle, WideSlider, type TaskDef } from './core/SimShell';
import {
  MODES,
  TASK_IDS,
  clamp,
  clampC,
  deg,
  effectivePsi,
  fmt,
  modOf,
  normalise,
  phaseOfC,
  primedBasis,
  rad,
  readouts,
  setPhiComponent,
  setPsiComponent,
  taskDone,
  withPolar,
  wrapPi,
  type C,
  type Ket,
  type KetState,
  type Mode,
} from './ketplane-model';

export interface KetPlaneProps {
  id: string;
  mode?: Mode;
  presets?: string[];
  psi?: [C, C];
  phi?: [C, C];
  beta?: number;
  gamma?: number;
  alpha?: number;
  relPhase?: number;
  tasks?: string[];
}

const isMode = (v: unknown): v is Mode => typeof v === 'string' && (MODES as string[]).includes(v);
const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const isC = (v: unknown): v is C => Array.isArray(v) && v.length === 2 && num(v[0]) && num(v[1]);
const isKet = (v: unknown): v is Ket => Array.isArray(v) && v.length === 2 && isC(v[0]) && isC(v[1]);

const DEFAULT_PSI: Ket = [[0.6, 0], [0.4, 0.6928]];
const DEFAULT_PHI: Ket = [[0.8, 0], [0.6, 0]];

function norm(s: KetState): KetState {
  return {
    ...s,
    psi: [clampC(s.psi[0]), clampC(s.psi[1])],
    phi: [clampC(s.phi[0]), clampC(s.phi[1])],
    beta: clamp(s.beta, 0, Math.PI / 2),
    gamma: wrapPi(s.gamma),
    alpha: wrapPi(s.alpha),
    delta: wrapPi(s.delta),
  };
}

const fresh = (p: KetPlaneProps): KetState =>
  norm({
    mode: isMode(p.mode) ? p.mode : 'state',
    psi: isKet(p.psi) ? p.psi : DEFAULT_PSI,
    phi: isKet(p.phi) ? p.phi : DEFAULT_PHI,
    beta: num(p.beta) ? p.beta : Math.PI / 6,
    gamma: num(p.gamma) ? p.gamma : 0,
    alpha: num(p.alpha) ? p.alpha : 0,
    delta: num(p.relPhase) ? p.relPhase : 0,
  });

function applyStep(prev: KetState, st: StepState): KetState {
  const next = { ...prev };
  if (isMode(st.mode)) next.mode = st.mode;
  if (isKet(st.psi)) next.psi = st.psi;
  if (isKet(st.phi)) next.phi = st.phi;
  if (num(st.beta)) next.beta = st.beta;
  if (num(st.gamma)) next.gamma = st.gamma;
  if (num(st.alpha)) next.alpha = st.alpha;
  if (num(st.relPhase)) next.delta = st.relPhase;
  return norm(next);
}

const c6 = (c: C) => `${c[0].toFixed(6)},${c[1].toFixed(6)}`;
const keyOf = (s: KetState) =>
  [s.mode, c6(s.psi[0]), c6(s.psi[1]), c6(s.phi[0]), c6(s.phi[1]), s.beta.toFixed(6), s.gamma.toFixed(6), s.alpha.toFixed(6), s.delta.toFixed(6)].join('|');

const MODE_LABEL: Record<Mode, string> = { state: 'שני קטים', basis: 'החלפת בסיס' };

const TASK_LABEL: Record<string, string> = {
  orthogonal: `שנו רכיב כך ששני הקטים שונים מאפס ו-${iso('⟨φ|ψ⟩')} מתאפס (בתוך ${iso('0.01')}).`,
  'cs-equality': `כוונו את ${iso('φ')} כך ש-${iso('|⟨φ|ψ⟩|')} שווה ל-${iso('‖φ‖‖ψ‖')} (בתוך ${iso('1%')}): מה הקשר בין שני הקטים?`,
  'phase-invariant': `הזיזו את מחוון הפאזה הגלובלית ביותר מ-${iso('90°')} והשוו את ${iso('|⟨φ|ψ⟩|')} לפני ואחרי.`,
  'basis-zero': `בחרו ${iso('β')} ו-${iso('γ')} כך שלקט ${iso('ψ')} יהיה רכיב אפס באחד מקטי הבסיס החדש.`,
};

// ----- layout (CSS px)

const NARROW_W = 560;
const GAP = 16;
const BAR_H = 46;
/** room above the panels for the figure's ↺ and ⛶ buttons */
const TOP = 32;

type DialId = 'psi0' | 'psi1' | 'phi0' | 'phi1';

interface PanelDef {
  key: string;
  title: string;
  sub: [string, string, string] | null;
  comps: [C, C];
  color: (p: Palette) => string;
  captions: [string, string];
  ids: [DialId, DialId] | null;
}

interface PanelGeo extends PanelDef {
  x: number;
  y: number;
  w: number;
  h: number;
  r: number;
}

function geometry(w: number, mode: Mode): { panels: Omit<PanelGeo, keyof PanelDef>[]; cols: number; h: number; r: number; head: number; panelH: number } {
  const cols = mode === 'state' ? (w >= NARROW_W ? 2 : 1) : 2;
  const n = mode === 'state' ? 2 : 4;
  const rows = Math.ceil(n / cols);
  const pw = w / cols;
  const r = Math.max(30, Math.min(64, (pw - 3 * GAP) / 4));
  const head = mode === 'state' ? 26 : 42;
  const panelH = head + 2 * r + 46;
  const panels = Array.from({ length: n }, (_, i) => ({ x: (i % cols) * pw, y: TOP + Math.floor(i / cols) * panelH, w: pw, h: panelH, r }));
  return { panels, cols, h: TOP + rows * panelH + (mode === 'state' ? BAR_H : 0), r, head, panelH };
}

function aspectOf(w: number, mode: Mode): number {
  return w / geometry(w, mode).h;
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

interface TextOpts {
  align?: CanvasTextAlign;
  color?: string;
  size?: number;
  weight?: number | string;
  dir?: 'ltr' | 'rtl';
}
function text(ctx: CanvasRenderingContext2D, c: Palette, s: string, x: number, y: number, o: TextOpts = {}) {
  ctx.save();
  ctx.font = `${o.weight ?? 500} ${o.size ?? 11}px ${c.fontUi}`;
  ctx.direction = o.dir ?? 'ltr';
  ctx.textAlign = o.align ?? 'left';
  ctx.fillStyle = o.color ?? c.ink;
  ctx.fillText(s, x, y);
  ctx.restore();
}

export default function KetPlane(props: KetPlaneProps) {
  const [s, setS] = useState<KetState>(() => fresh(props));
  const [live, setLive] = useState('');
  const [wrap, boxW] = useWidth();
  const sRef = useRef(s);
  sRef.current = s;
  const stepKey = useRef<string | null>(null);
  const anchor = useRef(s.alpha);
  const active = useRef<DialId>('psi0');
  const drag = useRef<DialId | null>(null);
  const dials = useRef<{ id: DialId; cx: number; cy: number; r: number }[]>([]);

  const r = readouts(s);
  const wide = boxW >= NARROW_W;
  const tasks: TaskDef[] = (props.tasks ?? []).filter((t) => TASK_IDS.includes(t)).map((id) => ({ id, label: <MathText text={TASK_LABEL[id] ?? id} /> }));

  const checkTasks = (next: KetState) => {
    for (const id of props.tasks ?? []) if (taskDone(id, next, { alphaAnchor: anchor.current })) markTask(`${props.id}:${id}`);
  };

  /** The learner's own change: the only path that can tick a task (see the header). */
  const userSet = (raw: KetState) => {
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
          anchor.current = next.alpha;
          return next;
        });
      }),
    [props.id],
  );

  useEffect(() => {
    const id = setTimeout(() => {
      const parts =
        s.mode === 'state'
          ? [
              `${MODE_LABEL.state}.`,
              iso(`‖ψ‖ = ${fmt(r.normPsi)}`),
              iso(`‖φ‖ = ${fmt(r.normPhi)}`),
              iso(`⟨φ|ψ⟩ = ${fmt(r.ipRe)} ${r.ipIm < 0 ? '−' : '+'} ${fmt(Math.abs(r.ipIm))}i`),
              `${iso(`|⟨φ|ψ⟩| = ${fmt(r.ipAbs)} ≤ ${fmt(r.csBound)}`)}.`,
            ]
          : [
              `${MODE_LABEL.basis}.`,
              iso(`|c₁| = ${fmt(r.c1)}`),
              iso(`|c₂| = ${fmt(r.c2)}`),
              iso(`|c₁′| = ${fmt(r.c1p)}`),
              `${iso(`|c₂′| = ${fmt(r.c2p)}`)}.`,
              iso(`Σ|c|² = ${fmt(r.sumSq)} = ${fmt(r.sumSqPrimed)}`),
            ];
      setLive(parts.join(' '));
    }, 300);
    return () => clearTimeout(id);
  }, [s]);

  const panelDefs = (): PanelDef[] => {
    const psi = r.psi;
    if (s.mode === 'state') {
      return [
        { key: 'psi', title: '|ψ⟩', sub: null, comps: psi, color: (p) => p.psiRe, captions: ['|1⟩', '|2⟩'], ids: ['psi0', 'psi1'] },
        { key: 'phi', title: '|φ⟩', sub: null, comps: s.phi, color: (p) => p.density, captions: ['|1⟩', '|2⟩'], ids: ['phi0', 'phi1'] },
      ];
    }
    const [b1, b2] = primedBasis(s.beta, s.gamma);
    return [
      { key: 'old', title: '|ψ⟩', sub: ['הרכיבים בבסיס', '|1⟩', '|2⟩'], comps: psi, color: (p) => p.psiRe, captions: ['|1⟩', '|2⟩'], ids: ['psi0', 'psi1'] },
      { key: 'new', title: '|ψ⟩', sub: ['הרכיבים בבסיס', '|1′⟩', '|2′⟩'], comps: r.primed, color: (p) => p.density, captions: ['|1′⟩', '|2′⟩'], ids: null },
      { key: 'b1', title: '|1′⟩', sub: ['הרכיבים בבסיס', '|1⟩', '|2⟩'], comps: b1, color: (p) => p.ink2, captions: ['|1⟩', '|2⟩'], ids: null },
      { key: 'b2', title: '|2′⟩', sub: ['הרכיבים בבסיס', '|1⟩', '|2⟩'], comps: b2, color: (p) => p.ink2, captions: ['|1⟩', '|2⟩'], ids: null },
    ];
  };

  // ----- drawing
  const draw = ({ ctx, view: cv, palette: col }: FrameInfo) => {
    const G = geometry(cv.w, s.mode);
    const defs = panelDefs();
    dials.current = [];
    defs.forEach((def, i) => {
      const g = G.panels[i]!;
      const midX = g.x + g.w / 2;
      const cy = g.y + G.head + g.r + 4;
      ctx.save();
      ctx.strokeStyle = withAlpha(col.ink3, 0.3);
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (G.cols === 2 && i % 2 === 1) {
        ctx.moveTo(g.x, g.y + 6);
        ctx.lineTo(g.x, g.y + g.h - 6);
      }
      if (i >= G.cols) {
        ctx.moveTo(g.x + 10, g.y);
        ctx.lineTo(g.x + g.w - 10, g.y);
      }
      ctx.stroke();
      ctx.restore();
      text(ctx, col, def.title, midX, g.y + 19, { align: 'center', size: 16, weight: 700, color: def.color(col) });
      if (def.sub) {
        // Hebrew words and the kets are drawn apart: a canvas does not reorder a bidi run the way the DOM does
        ctx.save();
        ctx.font = `500 11px ${col.fontUi}`;
        const wd = (s: string) => ctx.measureText(s).width;
        const wh = wd(def.sub[0]);
        const w1 = wd(def.sub[1]);
        const w2 = wd(def.sub[2]);
        const wc = wd(',');
        ctx.restore();
        const total = wh + 5 + w1 + wc + 4 + w2;
        const left = midX - total / 2;
        const yy = g.y + 36;
        text(ctx, col, def.sub[1], left, yy, { size: 11, color: col.ink3 });
        text(ctx, col, ',', left + w1, yy, { size: 11, color: col.ink3 });
        text(ctx, col, def.sub[2], left + w1 + wc + 4, yy, { size: 11, color: col.ink3 });
        text(ctx, col, def.sub[0], left + total, yy, { align: 'right', size: 11, dir: 'rtl', color: col.ink3 });
      }
      const off = g.r + GAP / 2 + 4;
      ([0, 1] as const).forEach((k) => {
        const cx = midX + (k === 0 ? -off : off);
        const c = def.comps[k];
        const id = def.ids?.[k];
        drawPhasor(ctx, cx, cy, c[0], c[1], col, {
          radius: g.r,
          color: def.color(col),
          caption: def.captions[k],
          active: id !== undefined && id === active.current,
        });
        if (id) {
          dials.current.push({ id, cx, cy, r: g.r });
          const tip = { x: cx + c[0] * g.r, y: cy - c[1] * g.r };
          ctx.save();
          ctx.beginPath();
          ctx.arc(tip.x, tip.y, 5, 0, 2 * Math.PI);
          ctx.fillStyle = def.color(col);
          ctx.fill();
          ctx.strokeStyle = col.paper;
          ctx.lineWidth = 1.5;
          ctx.stroke();
          ctx.restore();
        }
      });
    });

    if (s.mode === 'state') {
      // |⟨φ|ψ⟩| against the Cauchy–Schwarz bound ‖φ‖‖ψ‖, on a scale 0 … 2
      const y = G.h - BAR_H + 12;
      const x0 = 78;
      const x1 = cv.w - 16;
      const px = (v: number) => x0 + ((x1 - x0) * clamp(v, 0, 2)) / 2;
      ctx.save();
      ctx.fillStyle = withAlpha(col.ink3, 0.12);
      ctx.fillRect(x0, y, x1 - x0, 14);
      ctx.fillStyle = col.densityFill;
      ctx.fillRect(x0, y, Math.max(1, px(r.ipAbs) - x0), 14);
      ctx.strokeStyle = col.density;
      ctx.lineWidth = 1.6;
      ctx.strokeRect(x0, y, Math.max(1, px(r.ipAbs) - x0), 14);
      const bx = px(r.csBound);
      ctx.strokeStyle = col.ink;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(bx, y - 5);
      ctx.lineTo(bx, y + 19);
      ctx.stroke();
      ctx.restore();
      text(ctx, col, '|⟨φ|ψ⟩|', 8, y + 12, { size: 12, weight: 600 });
      text(ctx, col, '‖φ‖‖ψ‖', clamp(bx, x0 + 24, x1 - 24), y - 8, { align: 'center', size: 11, color: col.ink2 });
      text(ctx, col, `${fmt(r.ipAbs, 2)} ≤ ${fmt(r.csBound, 2)}`, x1, y + 34, { align: 'right', size: 11, color: col.ink2 });
    }
  };

  const { canvasRef, invalidate } = useFigureCanvas(draw, { worldWidth: 1.6, worldHeight: 1, animate: false });
  useEffect(invalidate, [s, boxW]);

  // ----- editing a dial
  const readDial = (st: KetState, id: DialId): C => {
    const psi = effectivePsi(st);
    return id === 'psi0' ? psi[0] : id === 'psi1' ? psi[1] : id === 'phi0' ? st.phi[0] : st.phi[1];
  };
  const writeDial = (st: KetState, id: DialId, c: C): KetState => {
    const z = clampC(c);
    switch (id) {
      case 'psi0':
        return setPsiComponent(st, 0, z);
      case 'psi1':
        return setPsiComponent(st, 1, z);
      case 'phi0':
        return setPhiComponent(st, 0, z);
      default:
        return setPhiComponent(st, 1, z);
    }
  };

  const local = (e: PointerEvent) => {
    const b = (e.currentTarget as HTMLCanvasElement).getBoundingClientRect();
    return { x: e.clientX - b.left, y: e.clientY - b.top };
  };
  const dragTo = (id: DialId, e: PointerEvent) => {
    const d = dials.current.find((x) => x.id === id);
    if (!d) return;
    const p = local(e);
    userSet(writeDial(sRef.current, id, [(p.x - d.cx) / d.r, -(p.y - d.cy) / d.r]));
  };
  const onPointerDown = (e: PointerEvent) => {
    const p = local(e);
    let best: { id: DialId; d: number } | null = null;
    for (const d of dials.current) {
      const dist = Math.hypot(p.x - d.cx, p.y - d.cy);
      if (dist <= d.r + 12 && (!best || dist < best.d)) best = { id: d.id, d: dist };
    }
    if (!best) return;
    drag.current = best.id;
    active.current = best.id;
    (e.currentTarget as HTMLCanvasElement).setPointerCapture?.(e.pointerId);
    dragTo(best.id, e);
    invalidate();
  };
  const onPointerMove = (e: PointerEvent) => {
    if (drag.current) dragTo(drag.current, e);
  };
  const onPointerUp = () => {
    drag.current = null;
  };
  const onKeyDown = (e: KeyboardEvent) => {
    const k = e.key;
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(k)) return;
    e.preventDefault();
    const cur = sRef.current;
    const id = active.current;
    const c = readDial(cur, id);
    const step = rad(e.shiftKey ? 30 : 5);
    if (k === 'ArrowRight' || k === 'ArrowLeft') userSet(writeDial(cur, id, withPolar(modOf(c), phaseOfC(c) + (k === 'ArrowRight' ? step : -step))));
    else userSet(writeDial(cur, id, withPolar(modOf(c) + (k === 'ArrowUp' ? 0.05 : -0.05), phaseOfC(c))));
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
  const readout =
    s.mode === 'state' ? (
      <>
        {out('normPsi', '‖ψ‖ =', fmt(r.normPsi), r.normPsi)}
        {out('normPhi', '‖φ‖ =', fmt(r.normPhi), r.normPhi)}
        {out('ipRe', 'Re⟨φ|ψ⟩ =', fmt(r.ipRe), r.ipRe)}
        {out('ipIm', 'Im⟨φ|ψ⟩ =', fmt(r.ipIm), r.ipIm)}
        {out('ipAbs', '|⟨φ|ψ⟩| =', fmt(r.ipAbs), r.ipAbs, { 'data-bound': String(r.csBound) })}
        {out('csBound', '‖φ‖‖ψ‖ =', fmt(r.csBound), r.csBound)}
        {out('globalPhase', 'α =', `${fmt(deg(s.alpha), 0)}°`, deg(s.alpha))}
        {out('relPhase', 'δ =', `${fmt(deg(s.delta), 0)}°`, deg(s.delta))}
      </>
    ) : (
      <>
        {out('c1', '|c₁| =', fmt(r.c1), r.c1)}
        {out('c2', '|c₂| =', fmt(r.c2), r.c2)}
        {out('c1p', '|c₁′| =', fmt(r.c1p), r.c1p)}
        {out('c2p', '|c₂′| =', fmt(r.c2p), r.c2p)}
        {out('sumSq', 'Σ|c|² =', `${fmt(r.sumSq)} = ${fmt(r.sumSqPrimed)}`, r.sumSq, { 'data-primed': String(r.sumSqPrimed) })}
        {out('orthoCheck', '|⟨1′|2′⟩| =', fmt(r.orthoCheck), r.orthoCheck)}
        {out('normPsi', '‖ψ‖ =', fmt(r.normPsi), r.normPsi)}
        {out('beta', 'β =', `${fmt(deg(s.beta), 0)}°`, deg(s.beta))}
        {out('gamma', 'γ =', `${fmt(deg(s.gamma), 0)}°`, deg(s.gamma))}
      </>
    );

  const offered = (props.presets ?? MODES).filter(isMode);
  const setMode = (mode: Mode) => {
    if (mode === s.mode) return;
    active.current = 'psi0';
    userSet({ ...s, mode });
  };

  /** the sliders of one component: modulus and phase of what is drawn */
  const compSliders = (id: DialId, name: string) => {
    const c = readDial(s, id);
    return (
      <>
        <WideSlider
          label={`${iso(`|${name}|`)} (המודולוס)`}
          value={Math.round(modOf(c) * 100) / 100}
          min={0}
          max={1}
          step={0.01}
          format={(x) => fmt(x, 2)}
          onChange={(x) => userSet(writeDial(s, id, withPolar(x, phaseOfC(c))))}
        />
        <WideSlider
          label={`${iso(`arg ${name}`)} (הפאזה)`}
          value={Math.round(deg(phaseOfC(c)))}
          min={-180}
          max={180}
          step={1}
          format={(x) => `${x}°`}
          onChange={(x) => userSet(writeDial(s, id, withPolar(modOf(c), rad(x))))}
        />
      </>
    );
  };
  const col2 = { display: 'grid', gridTemplateColumns: wide ? 'repeat(2, minmax(0, 1fr))' : 'minmax(0, 1fr)', gap: '8px 24px', width: '100%' } as const;

  return (
    <div ref={wrap}>
      <SimShell
        fig={props.id}
        label={
          s.mode === 'state'
            ? `איור חי: שני קטים של מרחב דו-ממדי כצמד חוגי פאזה. ‖ψ‖ = ${fmt(r.normPsi)}, ‖φ‖ = ${fmt(r.normPhi)}, |⟨φ|ψ⟩| = ${fmt(r.ipAbs)}, החסם ‖φ‖‖ψ‖ = ${fmt(r.csBound)}. במקלדת: חצים משנים את הרכיב הנבחר.`
            : `איור חי: רכיבי קט בשני בסיסים אורתונורמליים. Σ|c|² = ${fmt(r.sumSq)} בבסיס הישן ו-${fmt(r.sumSqPrimed)} בחדש.`
        }
        canvasRef={canvasRef}
        aspect={aspectOf(boxW, s.mode)}
        live={live}
        tasks={tasks}
        cursor="pointer"
        onKeyDown={onKeyDown}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onReset={() => {
          const f = fresh(props);
          sRef.current = f;
          setS(f);
          anchor.current = f.alpha;
          stepKey.current = null;
          active.current = 'psi0';
          setLive('האיור אופס.');
        }}
        readout={readout}
        controls={
          <>
            <div class="group">
              {offered.length > 1 &&
                offered.map((m) => <Toggle key={m} label={MODE_LABEL[m]} on={s.mode === m} onChange={() => setMode(m)} />)}
              <button type="button" class="toggle" onClick={() => userSet(normalise(s))}>
                נרמול
              </button>
            </div>
            {s.mode === 'state' ? (
              <>
                <div style={col2}>
                  <div class="group" style={{ display: 'grid', gap: '6px', width: '100%' }}>
                    <b>
                      הקט <M>ψ</M>
                    </b>
                    {compSliders('psi0', 'c₁')}
                    {compSliders('psi1', 'c₂')}
                  </div>
                  <div class="group" style={{ display: 'grid', gap: '6px', width: '100%' }}>
                    <b>
                      הקט <M>φ</M>
                    </b>
                    {compSliders('phi0', 'd₁')}
                    {compSliders('phi1', 'd₂')}
                  </div>
                </div>
                <div style={col2}>
                  <WideSlider
                    label="α: פאזה גלובלית, אותה פאזה לשני רכיבי ψ"
                    value={Math.round(deg(s.alpha))}
                    min={-180}
                    max={180}
                    step={1}
                    format={(x) => `${x}°`}
                    onChange={(x) => userSet({ ...s, alpha: rad(x) })}
                  />
                  <WideSlider
                    label="δ: פאזה יחסית, על הרכיב השני של ψ בלבד"
                    value={Math.round(deg(s.delta))}
                    min={-180}
                    max={180}
                    step={1}
                    format={(x) => `${x}°`}
                    onChange={(x) => userSet({ ...s, delta: rad(x) })}
                  />
                </div>
              </>
            ) : (
              <>
                <div style={col2}>
                  <div class="group" style={{ display: 'grid', gap: '6px', width: '100%' }}>
                    <b>
                      הקט <M>ψ</M>
                    </b>
                    {compSliders('psi0', 'c₁')}
                    {compSliders('psi1', 'c₂')}
                  </div>
                  <div class="group" style={{ display: 'grid', gap: '6px', width: '100%', alignContent: 'start' }}>
                    <b>הבסיס החדש</b>
                    <WideSlider
                      label="β: זווית הבסיס"
                      value={Math.round(deg(s.beta))}
                      min={0}
                      max={90}
                      step={1}
                      format={(x) => `${x}°`}
                      onChange={(x) => userSet({ ...s, beta: rad(x) })}
                    />
                    <WideSlider
                      label="γ: פאזת הבסיס"
                      value={Math.round(deg(s.gamma))}
                      min={-180}
                      max={180}
                      step={1}
                      format={(x) => `${x}°`}
                      onChange={(x) => userSet({ ...s, gamma: rad(x) })}
                    />
                  </div>
                </div>
              </>
            )}
          </>
        }
      />
    </div>
  );
}
