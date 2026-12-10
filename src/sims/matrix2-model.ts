/**
 * Pure model of the Matrix2 figure (lessons 2.3, 2.4, 2.5): everything testable that is not in the engine.
 * Linear algebra comes from `~/physics/linalg` (products, adjoint, commutator, trace, `eigHermitian`, `isHermitian`,
 * `unitarityError`); the only own algebra is the closed-form 2×2 eigenproblem of a non-Hermitian matrix (the engine
 * solves Hermitian ones), which is the point of the `rotation` and `non-normal` presets.
 *
 * A 2×2 matrix is `Entries` = [A11, A12, A21, A22], complex numbers. A Hermitian matrix is a·1 + b·σ (`HermParams`).
 * Chapter 2 has no probabilities: nothing here is one. Function of a matrix f(A) is built from the spectral
 * decomposition Σ f(a) P_a (Hermitian A only), and compared with entry-wise application, which is a different matrix.
 */

import * as C from '~/physics/complex';
import type { Complex } from '~/physics/complex';
import * as L from '~/physics/linalg';
import type { CMatrix } from '~/physics/linalg';

export type Entries = [Complex, Complex, Complex, Complex];
export type Ket2 = [Complex, Complex];
export type Mode = 'action' | 'eigen' | 'commute';
export const MODES: Mode[] = ['action', 'eigen', 'commute'];
export type PresetId = 'pauli-x' | 'pauli-y' | 'pauli-z' | 'hadamard' | 'rotation' | 'projector' | 'degenerate' | 'non-normal' | 'custom-hermitian';
export const PRESETS: PresetId[] = ['pauli-x', 'pauli-y', 'pauli-z', 'hadamard', 'rotation', 'projector', 'degenerate', 'non-normal', 'custom-hermitian'];
/** 'free': the learner edited an entry, so no preset describes the matrix any more */
export type PresetOrFree = PresetId | 'free';
export type FnId = 'exp' | 'square' | 'sqrt';
export const FNS: FnId[] = ['exp', 'square', 'sqrt'];

export interface HermParams {
  a: number;
  bx: number;
  by: number;
  bz: number;
}

export const TAU = 2 * Math.PI;
export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
export const deg = (r: number) => (r * 180) / Math.PI;
export const rad = (d: number) => (d * Math.PI) / 180;
export const wrapPhi = (p: number) => ((p % TAU) + TAU) % TAU;
export const TOL = 1e-9;

const c = (re: number, im = 0): Complex => ({ re, im });
const R2 = Math.SQRT1_2;

// ------------------------------------------------------------------ matrices

export const toMatrix = (e: Entries): CMatrix => L.fromRows([[e[0].re, e[1].re], [e[2].re, e[3].re]], [[e[0].im, e[1].im], [e[2].im, e[3].im]]);
export const fromMatrix = (m: CMatrix): Entries => [L.get(m, 0, 0), L.get(m, 0, 1), L.get(m, 1, 0), L.get(m, 1, 1)];
export const copyEntries = (e: Entries): Entries => e.map((z) => c(z.re, z.im)) as Entries;

/** a·1 + b·σ = [[a + bz, bx − i by], [bx + i by, a − bz]] */
export function hermitianFrom(h: HermParams): Entries {
  return [c(h.a + h.bz), c(h.bx, -h.by), c(h.bx, h.by), c(h.a - h.bz)];
}

/** the parameters of a Hermitian matrix, or null when it is not one */
export function hermParamsOf(e: Entries): HermParams | null {
  if (!L.isHermitian(toMatrix(e), 1e-9)) return null;
  return { a: (e[0].re + e[3].re) / 2, bz: (e[0].re - e[3].re) / 2, bx: (e[1].re + e[2].re) / 2, by: (e[2].im - e[1].im) / 2 };
}

/** 2·1 + s·|+x⟩⟨+x|: eigenvalues 2 and 2 + s; s = 0 is the degenerate case (a multiple of 1) */
export const degenerateEntries = (s: number): Entries => [c(2 + s / 2), c(s / 2), c(s / 2), c(2 + s / 2)];

export const ROTATION_ANGLE = Math.PI / 3;
export const DEFAULT_HERM: HermParams = { a: 1.5, bx: 0.5, by: 0.3, bz: 0.4 };
export const DEFAULT_B: HermParams = { a: 0, bx: 0, by: 0, bz: 1 };
export const DEFAULT_RANK1 = 1;

export function presetEntries(id: PresetId, o: { h?: HermParams; s?: number } = {}): Entries {
  switch (id) {
    case 'pauli-x':
      return [c(0), c(1), c(1), c(0)];
    case 'pauli-y':
      return [c(0), c(0, -1), c(0, 1), c(0)];
    case 'pauli-z':
      return [c(1), c(0), c(0), c(-1)];
    case 'hadamard':
      return [c(R2), c(R2), c(R2), c(-R2)];
    case 'rotation':
      return [c(Math.cos(ROTATION_ANGLE)), c(-Math.sin(ROTATION_ANGLE)), c(Math.sin(ROTATION_ANGLE)), c(Math.cos(ROTATION_ANGLE))];
    case 'projector':
      return [c(0.5), c(0.5), c(0.5), c(0.5)];
    case 'degenerate':
      return degenerateEntries(o.s ?? DEFAULT_RANK1);
    case 'non-normal':
      return [c(1), c(1), c(0), c(2)];
    case 'custom-hermitian':
      return hermitianFrom(o.h ?? DEFAULT_HERM);
  }
}

/** the entries from modulus and phase (the per-entry sliders) */
export const polarEntry = (mod: number, phase: number): Complex => c(mod * Math.cos(phase), mod * Math.sin(phase));

// ------------------------------------------------------------------ properties (action)

export interface Props3 {
  herm: boolean;
  unit: boolean;
  proj: boolean;
  /** the failing check as plain text, null when the property holds */
  hermFail: string | null;
  unitFail: string | null;
  projFail: string | null;
}


export function properties(e: Entries, tol = TOL): Props3 {
  const m = toMatrix(e);
  const herm = L.isHermitian(m, tol);
  const ue = L.unitarityError(m);
  const unit = ue <= tol;
  const idem = L.sub(L.mul(m, m), m);
  let idemErr = 0;
  for (let k = 0; k < 4; k++) idemErr = Math.max(idemErr, Math.hypot(idem.re[k]!, idem.im[k]!));
  const proj = herm && idemErr <= tol;
  let hermFail: string | null = null;
  if (!herm) {
    if (Math.abs(e[0].im) > tol) hermFail = 'Im A₁₁ ≠ 0';
    else if (Math.abs(e[3].im) > tol) hermFail = 'Im A₂₂ ≠ 0';
    else hermFail = 'A₁₂ ≠ A₂₁*';
  }
  return {
    herm,
    unit,
    proj,
    hermFail,
    unitFail: unit ? null : 'A†A ≠ 1',
    projFail: proj ? null : !herm ? 'A ≠ A†' : 'A² ≠ A',
  };
}

export const det2 = (e: Entries): Complex => C.sub(C.mul(e[0], e[3]), C.mul(e[1], e[2]));
export const tr2 = (e: Entries): Complex => C.add(e[0], e[3]);

export function applyTo(e: Entries, psi: Ket2): Ket2 {
  return [C.add(C.mul(e[0], psi[0]), C.mul(e[1], psi[1])), C.add(C.mul(e[2], psi[0]), C.mul(e[3], psi[1]))];
}

/** cos(θ/2)|1⟩ + e^{iφ} sin(θ/2)|2⟩ (the engine's `spinState`) */
export function ketOf(theta: number, phi: number): Ket2 {
  const v = L.spinState(theta, phi);
  return [c(v.re[0]!, v.im[0]!), c(v.re[1]!, v.im[1]!)];
}

/** (θ, φ) of a ket given by two components, up to a global phase; a zero ket gives (0, 0) */
export function anglesOfKet(k: Ket2): { theta: number; phi: number } {
  const a = C.abs(k[0]);
  const b = C.abs(k[1]);
  if (a + b < 1e-12) return { theta: 0, phi: 0 };
  return { theta: 2 * Math.atan2(b, a), phi: b < 1e-12 || a < 1e-12 ? 0 : wrapPhi(C.arg(k[1]) - C.arg(k[0])) };
}

export const norm2 = (k: Ket2) => Math.hypot(C.abs(k[0]), C.abs(k[1]));
export const inner = (u: Ket2, v: Ket2): Complex => C.add(C.mul(C.conj(u[0]), v[0]), C.mul(C.conj(u[1]), v[1]));

// ------------------------------------------------------------------ eigenproblem

export interface EigenInfo {
  hermitian: boolean;
  values: [Complex, Complex];
  /** unit eigenvectors v1, v2 (v2 = v1 when the matrix is defective) */
  vectors: [Ket2, Ket2];
  /** both eigenvalues real (to 1e-9) */
  real: boolean;
  /** equal eigenvalues */
  degenerate: boolean;
  /** equal eigenvalues and not a multiple of 1: a single eigenvector */
  defective: boolean;
  /** |⟨v1|v2⟩| */
  overlap: number;
}

function unit(v: Ket2): Ket2 {
  const n = norm2(v);
  return n < 1e-300 ? v : [C.scale(v[0], 1 / n), C.scale(v[1], 1 / n)];
}

function eigenvector(e: Entries, lam: Complex): Ket2 {
  const p: Ket2 = [e[1], C.sub(lam, e[0])];
  const q: Ket2 = [C.sub(lam, e[3]), e[2]];
  return unit(norm2(p) >= norm2(q) ? p : q);
}

export function eigenInfo(e: Entries): EigenInfo {
  const m = toMatrix(e);
  if (L.isHermitian(m, 1e-9)) {
    const { values, vectors } = L.eigHermitian(m);
    const col = (j: number): Ket2 => [c(vectors.re[j]!, vectors.im[j]!), c(vectors.re[2 + j]!, vectors.im[2 + j]!)];
    const v: [Ket2, Ket2] = [col(0), col(1)];
    return {
      hermitian: true,
      values: [c(values[0]!), c(values[1]!)],
      vectors: v,
      real: true,
      degenerate: Math.abs(values[0]! - values[1]!) < 1e-9,
      defective: false,
      overlap: C.abs(inner(v[0], v[1])),
    };
  }
  let values: [Complex, Complex];
  let vectors: [Ket2, Ket2];
  let defective = false;
  if (Math.hypot(C.abs(e[1]), C.abs(e[2])) < 1e-12) {
    values = [e[0], e[3]];
    vectors = [[c(1), c(0)], [c(0), c(1)]];
  } else {
    const half = C.scale(tr2(e), 0.5);
    const disc = C.sqrt(C.sub(C.mul(half, half), det2(e)));
    // order by real part, then imaginary part
    const lp = C.add(half, disc);
    const lm = C.sub(half, disc);
    const first = lm.re < lp.re - 1e-12 || (Math.abs(lm.re - lp.re) <= 1e-12 && lm.im <= lp.im) ? lm : lp;
    const second = first === lm ? lp : lm;
    values = [first, second];
    const v1 = eigenvector(e, first);
    if (C.abs(disc) < 1e-9) {
      defective = true;
      vectors = [v1, v1];
    } else vectors = [v1, eigenvector(e, second)];
  }
  const degenerate = C.abs(C.sub(values[0], values[1])) < 1e-9;
  return {
    hermitian: false,
    values,
    vectors,
    real: Math.abs(values[0].im) < 1e-9 && Math.abs(values[1].im) < 1e-9,
    degenerate,
    defective,
    overlap: C.abs(inner(vectors[0], vectors[1])),
  };
}

/** Σ_a a P_a with P_a = (A − b)/(a − b) for the two distinct eigenvalues; one term (the identity) for a multiple of 1;
 *  null for a defective matrix. For a Hermitian A these are the orthogonal projectors |v⟩⟨v|. */
export function spectralTerms(e: Entries, info: EigenInfo = eigenInfo(e)): { value: Complex; P: Entries }[] | null {
  if (info.defective) return null;
  if (info.degenerate) return [{ value: info.values[0], P: [c(1), c(0), c(0), c(1)] }];
  const [a, b] = info.values;
  const proj = (x: Complex, y: Complex): Entries => {
    const d = C.sub(x, y);
    const f = (z: Complex, diag: boolean) => C.div(diag ? C.sub(z, y) : z, d);
    return [f(e[0], true), f(e[1], false), f(e[2], false), f(e[3], true)];
  };
  return [
    { value: a, P: proj(a, b) },
    { value: b, P: proj(b, a) },
  ];
}

// ------------------------------------------------------------------ f(A)

/** the scalar function on one number (complex), θ the parameter of exp(iθ·) */
export function scalarF(f: FnId, theta: number, z: Complex): Complex {
  if (f === 'exp') return C.exp(C.mul(c(0, theta), z));
  if (f === 'square') return C.mul(z, z);
  return C.sqrt(z);
}

/** f(A) = Σ f(a) P_a from the spectral decomposition; Hermitian A only (null otherwise, and for √A with a negative eigenvalue) */
export function fSpectral(e: Entries, f: FnId, theta: number): Entries | null {
  const info = eigenInfo(e);
  if (!info.hermitian) return null;
  if (f === 'sqrt' && info.values[0].re < -1e-9) return null;
  const terms = spectralTerms(e, info);
  if (!terms) return null;
  const out: Entries = [c(0), c(0), c(0), c(0)];
  for (const t of terms) {
    const lam = f === 'sqrt' ? c(Math.max(0, t.value.re)) : t.value;
    const fv = scalarF(f, theta, lam);
    for (let k = 0; k < 4; k++) out[k] = C.add(out[k]!, C.mul(fv, t.P[k]!));
  }
  return out;
}

/** f applied to each entry separately: for a non-diagonal A this is not f(A) */
export function fEntrywise(e: Entries, f: FnId, theta: number): Entries {
  return e.map((z) => scalarF(f, theta, z)) as Entries;
}

/** Frobenius norm of X − Y */
export function distance(x: Entries, y: Entries): number {
  let s = 0;
  for (let k = 0; k < 4; k++) s += C.abs(C.sub(x[k]!, y[k]!)) ** 2;
  return Math.sqrt(s);
}

// ------------------------------------------------------------------ commutation, basis change

/** Frobenius norm of [A, B] (engine `commutator`) */
export function commNorm(a: Entries, b: Entries): number {
  const m = L.commutator(toMatrix(a), toMatrix(b));
  let s = 0;
  for (let k = 0; k < 4; k++) s += m.re[k]! ** 2 + m.im[k]! ** 2;
  return Math.sqrt(s);
}

export interface CommonBasis {
  vectors: [Ket2, Ket2];
  /** eigenvalues of A and of B on each vector */
  a: [number, number];
  b: [number, number];
}

const expect2 = (e: Entries, v: Ket2) => inner(v, applyTo(e, v));

/** A common eigenbasis of two commuting Hermitian matrices (null when they do not commute or A is not Hermitian):
 *  the eigenvectors of A when A is not a multiple of 1, else those of B. */
export function commonEigenbasis(a: Entries, b: Entries, tol = 1e-9): CommonBasis | null {
  if (commNorm(a, b) > tol) return null;
  const ia = eigenInfo(a);
  const ib = eigenInfo(b);
  if (!ia.hermitian || !ib.hermitian) return null;
  const v = !ia.degenerate ? ia.vectors : ib.vectors;
  return {
    vectors: v,
    a: [expect2(a, v[0]).re, expect2(a, v[1]).re],
    b: [expect2(b, v[0]).re, expect2(b, v[1]).re],
  };
}

/** U = R_z(γ) R_y(χ), a unitary with det U = 1; every U(2) rotation of the basis up to a global phase */
export function rotationU(chi: number, gamma: number): Entries {
  const cs = Math.cos(chi / 2);
  const sn = Math.sin(chi / 2);
  const ph = (s: number) => c(Math.cos(s * gamma / 2), Math.sin(s * gamma / 2));
  const m = (z: Complex, x: number) => C.scale(z, x);
  return [m(ph(-1), cs), m(ph(-1), -sn), m(ph(1), sn), m(ph(1), cs)];
}

/** A' = U†AU */
export function conjugate(a: Entries, u: Entries): Entries {
  const um = toMatrix(u);
  return fromMatrix(L.mul(L.adjoint(um), L.mul(toMatrix(a), um)));
}

// ------------------------------------------------------------------ state, read-outs, tasks

export interface State {
  mode: Mode;
  preset: PresetOrFree;
  A: Entries;
  /** parameters of `custom-hermitian` */
  h: HermParams;
  /** rank-one strength of `degenerate` */
  s: number;
  theta: number;
  phi: number;
  /** B of the commute mode, a·1 + b·σ */
  B: HermParams;
  fn: FnId;
  fTheta: number;
  chi: number;
  gamma: number;
}

export interface Readouts {
  props: Props3;
  det: Complex;
  tr: Complex;
  psi: Ket2;
  out: Ket2;
  normIn: number;
  normOut: number;
  eig: EigenInfo;
  trSum: Complex;
  detProd: Complex;
  comm: number;
  Bm: Entries;
  common: CommonBasis | null;
  Ap: Entries;
  trP: Complex;
  detP: Complex;
}

export function readouts(s: State): Readouts {
  const psi = ketOf(s.theta, s.phi);
  const out = applyTo(s.A, psi);
  const eig = eigenInfo(s.A);
  const Bm = hermitianFrom(s.B);
  const Ap = conjugate(s.A, rotationU(s.chi, s.gamma));
  return {
    props: properties(s.A),
    det: det2(s.A),
    tr: tr2(s.A),
    psi,
    out,
    normIn: norm2(psi),
    normOut: norm2(out),
    eig,
    trSum: C.add(eig.values[0], eig.values[1]),
    detProd: C.mul(eig.values[0], eig.values[1]),
    comm: commNorm(s.A, Bm),
    Bm,
    common: commonEigenbasis(s.A, Bm),
    Ap,
    trP: tr2(Ap),
    detP: det2(Ap),
  };
}

const matrixSize = (e: Entries) => Math.sqrt(e.reduce((t, z) => t + C.abs(z) ** 2, 0));

/** The task predicates. A learner action that makes one true ticks it; a step never does (the figure checks). */
export function taskDone(id: string, s: State, r: Readouts): boolean {
  switch (id) {
    case 'make-hermitian':
      return s.preset === 'free' && r.props.herm && matrixSize(s.A) > 0.05;
    case 'real-eigen':
      return r.props.herm && Math.abs(r.eig.values[0].re - 1) < 0.01 && Math.abs(r.eig.values[1].re - 3) < 0.01;
    case 'degenerate':
      return r.props.herm && Math.abs(r.eig.values[0].re - r.eig.values[1].re) < 0.005 && matrixSize(s.A) > 0.05;
    case 'commute':
      return s.mode === 'commute' && r.comm < 0.01 && Math.hypot(s.B.bx, s.B.by, s.B.bz) > 0.05 && C.abs(s.A[1]) > 0.05;
    default:
      return false;
  }
}

/** a number as the read-out shows it, with a true minus sign and no "−0.00" */
export function fmt(x: number, d = 3): string {
  const v = Math.abs(x) < 0.5 * 10 ** -d ? 0 : x;
  return v.toFixed(d).replace('-', '−');
}

/** a complex number: 1.000, 0.500i, 0.707 − 0.707i */
export function fmtC(z: Complex, d = 3): string {
  const re = Math.abs(z.re) < 0.5 * 10 ** -d ? 0 : z.re;
  const im = Math.abs(z.im) < 0.5 * 10 ** -d ? 0 : z.im;
  if (im === 0) return fmt(re, d);
  if (re === 0) return `${fmt(im, d)}i`;
  return `${fmt(re, d)} ${im < 0 ? '−' : '+'} ${fmt(Math.abs(im), d)}i`;
}

// ------------------------------------------------------------------ layout

export interface FlowItem {
  w: number;
  h: number;
}

/** Left-to-right flow with wrapping: positions (top-left) of items of given sizes in a width `W`, and the total height.
 *  Each row is centred. */
export function flowLayout(items: FlowItem[], W: number, gap: number): { pos: { x: number; y: number }[]; height: number } {
  const pos: { x: number; y: number }[] = new Array(items.length);
  let y = 0;
  let i = 0;
  while (i < items.length) {
    let j = i;
    let w = 0;
    while (j < items.length && (j === i || w + gap + items[j]!.w <= W)) {
      w += (j === i ? 0 : gap) + items[j]!.w;
      j++;
    }
    let x = Math.max(0, (W - w) / 2);
    let rowH = 0;
    for (let k = i; k < j; k++) {
      pos[k] = { x, y };
      x += items[k]!.w + gap;
      rowH = Math.max(rowH, items[k]!.h);
    }
    y += rowH + gap;
    i = j;
  }
  return { pos, height: Math.max(0, y - gap) };
}
