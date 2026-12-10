/**
 * MODEL SPECIFICATION
 *
 * System:        small dense complex matrices (up to about 8×8) for spin-½ and few-level systems: `CMatrix`, a
 *                row-major pair of Float64Arrays {rows, cols, re, im}; state vectors are `CVec` (see complex.ts).
 *                Operations: multiply, add, adjoint, commutator, Kronecker product, trace, partial trace of a
 *                bipartite matrix, expectation value ⟨ψ|A|ψ⟩, Hermiticity check, eigen-decomposition of Hermitian
 *                matrices, Pauli matrices, spin-½ states along (θ, φ), the Bloch vector of a 2×2 density matrix and
 *                the unitary exp(−iHt/ħ).
 * Dynamics:      U(t) = V·diag(e^{−iEₖt/ħ})·V† for H = V·diag(Eₖ)·V† (course convention e^{−iHt/ħ}); ħ is an
 *                argument with default 1.
 * Boundary:      none (finite-dimensional).
 * Ignored:       sparse structure; matrices beyond ~8×8 work but the Jacobi sweeps cost O(n³) each.
 * Valid when:    `eigHermitian` input is Hermitian to ~1e-9 (it reads the upper triangle as authoritative for 2×2 and
 *                symmetrises for n > 2). Eigenvalues are returned ascending; eigenvectors are the columns of
 *                `vectors`, orthonormal to ~1e-14. Degenerate eigenvalues get an orthonormal basis of the eigenspace
 *                (not unique).
 * Failure modes: non-Hermitian input gives meaningless eigenvalues (use `isHermitian` first); Jacobi stops after 100
 *                sweeps (never reached for n ≤ 8 in practice, then the result is the best sweep so far).
 *                Eigenvector phases are not canonical (each column is defined up to a unit phase).
 */

import { cvec, type CVec, type Complex } from './complex';

export interface CMatrix {
  rows: number;
  cols: number;
  re: Float64Array;
  im: Float64Array;
}

export function zeros(rows: number, cols = rows): CMatrix {
  return { rows, cols, re: new Float64Array(rows * cols), im: new Float64Array(rows * cols) };
}
export function identity(n: number): CMatrix {
  const m = zeros(n);
  for (let k = 0; k < n; k++) m.re[k * n + k] = 1;
  return m;
}
/** build from nested arrays of reals (and optionally imaginary parts) */
export function fromRows(re: number[][], im?: number[][]): CMatrix {
  const rows = re.length;
  const cols = re[0]!.length;
  const m = zeros(rows, cols);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      m.re[i * cols + j] = re[i]![j]!;
      m.im[i * cols + j] = im ? im[i]![j]! : 0;
    }
  }
  return m;
}
export function get(m: CMatrix, i: number, j: number): Complex {
  return { re: m.re[i * m.cols + j]!, im: m.im[i * m.cols + j]! };
}
export function set(m: CMatrix, i: number, j: number, z: Complex): void {
  m.re[i * m.cols + j] = z.re;
  m.im[i * m.cols + j] = z.im;
}
export function copy(m: CMatrix): CMatrix {
  return { rows: m.rows, cols: m.cols, re: Float64Array.from(m.re), im: Float64Array.from(m.im) };
}
export function add(a: CMatrix, b: CMatrix): CMatrix {
  const o = zeros(a.rows, a.cols);
  for (let k = 0; k < a.re.length; k++) {
    o.re[k] = a.re[k]! + b.re[k]!;
    o.im[k] = a.im[k]! + b.im[k]!;
  }
  return o;
}
export function sub(a: CMatrix, b: CMatrix): CMatrix {
  const o = zeros(a.rows, a.cols);
  for (let k = 0; k < a.re.length; k++) {
    o.re[k] = a.re[k]! - b.re[k]!;
    o.im[k] = a.im[k]! - b.im[k]!;
  }
  return o;
}
/** z·A for a complex scalar z */
export function scaleMatrix(a: CMatrix, z: Complex): CMatrix {
  const o = zeros(a.rows, a.cols);
  for (let k = 0; k < a.re.length; k++) {
    o.re[k] = a.re[k]! * z.re - a.im[k]! * z.im;
    o.im[k] = a.re[k]! * z.im + a.im[k]! * z.re;
  }
  return o;
}
export function mul(a: CMatrix, b: CMatrix): CMatrix {
  const o = zeros(a.rows, b.cols);
  for (let i = 0; i < a.rows; i++) {
    for (let k = 0; k < a.cols; k++) {
      const ar = a.re[i * a.cols + k]!;
      const ai = a.im[i * a.cols + k]!;
      if (ar === 0 && ai === 0) continue;
      for (let j = 0; j < b.cols; j++) {
        const br = b.re[k * b.cols + j]!;
        const bi = b.im[k * b.cols + j]!;
        o.re[i * b.cols + j] = o.re[i * b.cols + j]! + ar * br - ai * bi;
        o.im[i * b.cols + j] = o.im[i * b.cols + j]! + ar * bi + ai * br;
      }
    }
  }
  return o;
}
/** conjugate transpose A† */
export function adjoint(a: CMatrix): CMatrix {
  const o = zeros(a.cols, a.rows);
  for (let i = 0; i < a.rows; i++) {
    for (let j = 0; j < a.cols; j++) {
      o.re[j * a.rows + i] = a.re[i * a.cols + j]!;
      o.im[j * a.rows + i] = -a.im[i * a.cols + j]!;
    }
  }
  return o;
}
/** [A, B] = AB − BA */
export function commutator(a: CMatrix, b: CMatrix): CMatrix {
  return sub(mul(a, b), mul(b, a));
}
/** {A, B} = AB + BA */
export function anticommutator(a: CMatrix, b: CMatrix): CMatrix {
  return add(mul(a, b), mul(b, a));
}
/** Kronecker product A ⊗ B (index of (i, k) is i·rows(B) + k) */
export function kron(a: CMatrix, b: CMatrix): CMatrix {
  const o = zeros(a.rows * b.rows, a.cols * b.cols);
  for (let i = 0; i < a.rows; i++) {
    for (let j = 0; j < a.cols; j++) {
      const ar = a.re[i * a.cols + j]!;
      const ai = a.im[i * a.cols + j]!;
      for (let k = 0; k < b.rows; k++) {
        for (let l = 0; l < b.cols; l++) {
          const br = b.re[k * b.cols + l]!;
          const bi = b.im[k * b.cols + l]!;
          const r = i * b.rows + k;
          const c = j * b.cols + l;
          o.re[r * o.cols + c] = ar * br - ai * bi;
          o.im[r * o.cols + c] = ar * bi + ai * br;
        }
      }
    }
  }
  return o;
}
export function trace(a: CMatrix): Complex {
  let re = 0;
  let im = 0;
  for (let k = 0; k < Math.min(a.rows, a.cols); k++) {
    re += a.re[k * a.cols + k]!;
    im += a.im[k * a.cols + k]!;
  }
  return { re, im };
}
/**
 * Partial trace of ρ on H_A ⊗ H_B (dimensions dA, dB; ρ is (dA·dB)²). `traceOut: 'B'` returns ρ_A = Tr_B ρ
 * (dA×dA), `'A'` returns ρ_B = Tr_A ρ (dB×dB).
 */
export function partialTrace(rho: CMatrix, dA: number, dB: number, traceOut: 'A' | 'B'): CMatrix {
  const n = dA * dB;
  const d = traceOut === 'B' ? dA : dB;
  const o = zeros(d);
  for (let i = 0; i < d; i++) {
    for (let j = 0; j < d; j++) {
      let re = 0;
      let im = 0;
      const s = traceOut === 'B' ? dB : dA;
      for (let k = 0; k < s; k++) {
        const r = traceOut === 'B' ? i * dB + k : k * dB + i;
        const c = traceOut === 'B' ? j * dB + k : k * dB + j;
        re += rho.re[r * n + c]!;
        im += rho.im[r * n + c]!;
      }
      o.re[i * d + j] = re;
      o.im[i * d + j] = im;
    }
  }
  return o;
}
/** A|ψ⟩ */
export function apply(a: CMatrix, psi: CVec): CVec {
  const o = cvec(a.rows);
  for (let i = 0; i < a.rows; i++) {
    let re = 0;
    let im = 0;
    for (let j = 0; j < a.cols; j++) {
      const ar = a.re[i * a.cols + j]!;
      const ai = a.im[i * a.cols + j]!;
      re += ar * psi.re[j]! - ai * psi.im[j]!;
      im += ar * psi.im[j]! + ai * psi.re[j]!;
    }
    o.re[i] = re;
    o.im[i] = im;
  }
  return o;
}
/** ⟨ψ|A|ψ⟩ for normalised ψ (complex in general; real for Hermitian A) */
export function expectation(a: CMatrix, psi: CVec): Complex {
  const w = apply(a, psi);
  let re = 0;
  let im = 0;
  for (let k = 0; k < w.re.length; k++) {
    re += psi.re[k]! * w.re[k]! + psi.im[k]! * w.im[k]!;
    im += psi.re[k]! * w.im[k]! - psi.im[k]! * w.re[k]!;
  }
  return { re, im };
}
/** uncertainty ΔA = √(⟨A²⟩ − ⟨A⟩²) of a Hermitian A in the normalised state ψ */
export function uncertainty(a: CMatrix, psi: CVec): number {
  const m = expectation(a, psi).re;
  const m2 = expectation(mul(a, a), psi).re;
  return Math.sqrt(Math.max(0, m2 - m * m));
}
/** Tr(ρA), real part (A Hermitian, ρ density matrix) */
export function traceExpectation(rho: CMatrix, a: CMatrix): number {
  return trace(mul(rho, a)).re;
}
/** |ψ⟩⟨φ| */
export function outer(psi: CVec, phi: CVec): CMatrix {
  const o = zeros(psi.re.length, phi.re.length);
  const m = phi.re.length;
  for (let i = 0; i < psi.re.length; i++) {
    for (let j = 0; j < m; j++) {
      o.re[i * m + j] = psi.re[i]! * phi.re[j]! + psi.im[i]! * phi.im[j]!;
      o.im[i * m + j] = psi.im[i]! * phi.re[j]! - psi.re[i]! * phi.im[j]!;
    }
  }
  return o;
}
/** density matrix |ψ⟩⟨ψ| */
export function densityMatrix(psi: CVec): CMatrix {
  return outer(psi, psi);
}
/** Kronecker product of two state vectors */
export function kronVec(a: CVec, b: CVec): CVec {
  const o = cvec(a.re.length * b.re.length);
  for (let i = 0; i < a.re.length; i++) {
    for (let k = 0; k < b.re.length; k++) {
      o.re[i * b.re.length + k] = a.re[i]! * b.re[k]! - a.im[i]! * b.im[k]!;
      o.im[i * b.re.length + k] = a.re[i]! * b.im[k]! + a.im[i]! * b.re[k]!;
    }
  }
  return o;
}
/** max |A − A†| ≤ tol */
export function isHermitian(a: CMatrix, tol = 1e-12): boolean {
  if (a.rows !== a.cols) return false;
  const n = a.rows;
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      if (Math.abs(a.re[i * n + j]! - a.re[j * n + i]!) > tol) return false;
      if (Math.abs(a.im[i * n + j]! + a.im[j * n + i]!) > tol) return false;
    }
  }
  return true;
}
/** max |U†U − 1| over entries */
export function unitarityError(u: CMatrix): number {
  const p = mul(adjoint(u), u);
  let e = 0;
  for (let i = 0; i < p.rows; i++) {
    for (let j = 0; j < p.cols; j++) {
      e = Math.max(e, Math.hypot(p.re[i * p.cols + j]! - (i === j ? 1 : 0), p.im[i * p.cols + j]!));
    }
  }
  return e;
}

// ------------------------------------------------------------ Hermitian eigenproblem

export interface Eigen {
  /** ascending */
  values: number[];
  /** columns are the orthonormal eigenvectors, in the order of `values` */
  vectors: CMatrix;
}

function eigen2(h: CMatrix): Eigen {
  const a = h.re[0]!;
  const d = h.re[3]!;
  const br = h.re[1]!;
  const bi = h.im[1]!;
  const mean = (a + d) / 2;
  const delta = (a - d) / 2;
  const rad = Math.hypot(delta, Math.hypot(br, bi));
  const v = zeros(2);
  if (rad < 1e-300) {
    v.re[0] = 1;
    v.re[3] = 1;
    return { values: [mean, mean], vectors: v };
  }
  // λ₊ = mean + rad: two equivalent forms (b, rad − δ) and (rad + δ, b*); take the larger one
  let x1r: number, x1i: number, x2r: number, x2i: number;
  if (rad - delta > rad + delta) {
    x1r = br;
    x1i = bi;
    x2r = rad - delta;
    x2i = 0;
  } else {
    x1r = rad + delta;
    x1i = 0;
    x2r = br;
    x2i = -bi;
  }
  const nn = Math.hypot(x1r, x1i, x2r, x2i);
  x1r /= nn;
  x1i /= nn;
  x2r /= nn;
  x2i /= nn;
  // columns: [0] = λ₋ = (−conj(v₂), conj(v₁)),  [1] = λ₊ = (v₁, v₂)
  v.re[0] = -x2r;
  v.im[0] = x2i;
  v.re[2] = x1r;
  v.im[2] = -x1i;
  v.re[1] = x1r;
  v.im[1] = x1i;
  v.re[3] = x2r;
  v.im[3] = x2i;
  return { values: [mean - rad, mean + rad], vectors: v };
}

/** Eigen-decomposition of a Hermitian matrix (closed form for 2×2, cyclic complex Jacobi otherwise). */
export function eigHermitian(h: CMatrix): Eigen {
  const n = h.rows;
  if (n === 1) return { values: [h.re[0]!], vectors: identity(1) };
  if (n === 2) return eigen2(h);
  const a = copy(h);
  const v = identity(n);
  // symmetrise
  for (let i = 0; i < n; i++) {
    a.im[i * n + i] = 0;
    for (let j = i + 1; j < n; j++) {
      const re = (a.re[i * n + j]! + a.re[j * n + i]!) / 2;
      const im = (a.im[i * n + j]! - a.im[j * n + i]!) / 2;
      a.re[i * n + j] = re;
      a.im[i * n + j] = im;
      a.re[j * n + i] = re;
      a.im[j * n + i] = -im;
    }
  }
  let scale = 0;
  for (let k = 0; k < a.re.length; k++) scale += a.re[k]! * a.re[k]! + a.im[k]! * a.im[k]!;
  scale = Math.sqrt(scale) || 1;
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) off += a.re[p * n + q]! ** 2 + a.im[p * n + q]! ** 2;
    }
    if (Math.sqrt(off) < 1e-15 * scale) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const ar = a.re[p * n + q]!;
        const ai = a.im[p * n + q]!;
        const r = Math.hypot(ar, ai);
        if (r < 1e-300) continue;
        const phr = ar / r;
        const phi = ai / r;
        const theta = 0.5 * Math.atan2(2 * r, a.re[q * n + q]! - a.re[p * n + p]!);
        const c = Math.cos(theta);
        const s = Math.sin(theta);
        // J: Jpp = c, Jpq = s·ph, Jqp = −s·conj(ph), Jqq = c
        const jpqR = s * phr;
        const jpqI = s * phi;
        const jqpR = -s * phr;
        const jqpI = s * phi;
        // A ← A J  (columns p, q)
        for (let k = 0; k < n; k++) {
          const xr = a.re[k * n + p]!;
          const xi = a.im[k * n + p]!;
          const yr = a.re[k * n + q]!;
          const yi = a.im[k * n + q]!;
          a.re[k * n + p] = xr * c + (yr * jqpR - yi * jqpI);
          a.im[k * n + p] = xi * c + (yr * jqpI + yi * jqpR);
          a.re[k * n + q] = xr * jpqR - xi * jpqI + yr * c;
          a.im[k * n + q] = xr * jpqI + xi * jpqR + yi * c;
          const vr = v.re[k * n + p]!;
          const vi = v.im[k * n + p]!;
          const wr = v.re[k * n + q]!;
          const wi = v.im[k * n + q]!;
          v.re[k * n + p] = vr * c + (wr * jqpR - wi * jqpI);
          v.im[k * n + p] = vi * c + (wr * jqpI + wi * jqpR);
          v.re[k * n + q] = vr * jpqR - vi * jpqI + wr * c;
          v.im[k * n + q] = vr * jpqI + vi * jpqR + wi * c;
        }
        // A ← J† A  (rows p, q); J† entries: (p,p)=c, (p,q)=conj(Jqp), (q,p)=conj(Jpq), (q,q)=c
        for (let k = 0; k < n; k++) {
          const xr = a.re[p * n + k]!;
          const xi = a.im[p * n + k]!;
          const yr = a.re[q * n + k]!;
          const yi = a.im[q * n + k]!;
          a.re[p * n + k] = c * xr + (jqpR * yr + jqpI * yi);
          a.im[p * n + k] = c * xi + (jqpR * yi - jqpI * yr);
          a.re[q * n + k] = jpqR * xr + jpqI * xi + c * yr;
          a.im[q * n + k] = jpqR * xi - jpqI * xr + c * yi;
        }
      }
    }
  }
  const order = Array.from({ length: n }, (_, k) => k).sort((i, j) => a.re[i * n + i]! - a.re[j * n + j]!);
  const vectors = zeros(n);
  const values: number[] = [];
  order.forEach((src, dst) => {
    values.push(a.re[src * n + src]!);
    for (let k = 0; k < n; k++) {
      vectors.re[k * n + dst] = v.re[k * n + src]!;
      vectors.im[k * n + dst] = v.im[k * n + src]!;
    }
  });
  return { values, vectors };
}

/** U = exp(−iHt/ħ) = V diag(e^{−iEₖ t/ħ}) V† for Hermitian H (ħ defaults to 1). */
export function unitaryEvolution(h: CMatrix, t: number, hbar = 1): CMatrix {
  const { values, vectors } = eigHermitian(h);
  const n = h.rows;
  const vd = zeros(n);
  for (let j = 0; j < n; j++) {
    const ph = (-values[j]! * t) / hbar;
    const c = Math.cos(ph);
    const s = Math.sin(ph);
    for (let i = 0; i < n; i++) {
      const re = vectors.re[i * n + j]!;
      const im = vectors.im[i * n + j]!;
      vd.re[i * n + j] = re * c - im * s;
      vd.im[i * n + j] = re * s + im * c;
    }
  }
  return mul(vd, adjoint(vectors));
}

// ------------------------------------------------------------------------ spin ½

/** Pauli σ_x, σ_y, σ_z and the 2×2 identity (fresh copies) */
export function sigmaX(): CMatrix {
  return fromRows([[0, 1], [1, 0]]);
}
export function sigmaY(): CMatrix {
  return fromRows([[0, 0], [0, 0]], [[0, -1], [1, 0]]);
}
export function sigmaZ(): CMatrix {
  return fromRows([[1, 0], [0, -1]]);
}
export function identity2(): CMatrix {
  return identity(2);
}
/** σ·n̂ for n̂ = (sinθ cosφ, sinθ sinφ, cosθ) */
export function sigmaAlong(theta: number, phi: number): CMatrix {
  const st = Math.sin(theta);
  return fromRows(
    [
      [Math.cos(theta), st * Math.cos(phi)],
      [st * Math.cos(phi), -Math.cos(theta)],
    ],
    [
      [0, -st * Math.sin(phi)],
      [st * Math.sin(phi), 0],
    ],
  );
}
/**
 * Spin-½ state pointing along (θ, φ), in the S_z basis (|+⟩, |−⟩):
 * cos(θ/2)|+⟩ + e^{iφ} sin(θ/2)|−⟩, the +1 eigenvector of σ·n̂.
 */
export function spinState(theta: number, phi: number): CVec {
  const v = cvec(2);
  v.re[0] = Math.cos(theta / 2);
  v.re[1] = Math.cos(phi) * Math.sin(theta / 2);
  v.im[1] = Math.sin(phi) * Math.sin(theta / 2);
  return v;
}
/** the singlet (|+−⟩ − |−+⟩)/√2 in the basis |++⟩, |+−⟩, |−+⟩, |−−⟩ */
export function singletState(): CVec {
  const v = cvec(4);
  v.re[1] = Math.SQRT1_2;
  v.re[2] = -Math.SQRT1_2;
  return v;
}
/** Bloch vector (Tr ρσ_x, Tr ρσ_y, Tr ρσ_z) of a 2×2 density matrix; its length is 1 for a pure state */
export function blochVector(rho: CMatrix): [number, number, number] {
  return [
    traceExpectation(rho, sigmaX()),
    traceExpectation(rho, sigmaY()),
    traceExpectation(rho, sigmaZ()),
  ];
}
/** (θ, φ) of a Bloch vector (φ ∈ (−π, π]); θ = 0 at +z */
export function blochAngles(v: [number, number, number]): { theta: number; phi: number; r: number } {
  const r = Math.hypot(v[0], v[1], v[2]);
  return { theta: r > 0 ? Math.acos(Math.max(-1, Math.min(1, v[2] / r))) : 0, phi: Math.atan2(v[1], v[0]), r };
}
/** ρ = (1 + r·σ)/2 from a Bloch vector */
export function densityFromBloch(v: [number, number, number]): CMatrix {
  return fromRows(
    [
      [(1 + v[2]) / 2, v[0] / 2],
      [v[0] / 2, (1 - v[2]) / 2],
    ],
    [
      [0, -v[1] / 2],
      [v[1] / 2, 0],
    ],
  );
}
