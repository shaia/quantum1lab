/**
 * MODEL SPECIFICATION
 *
 * System:        complex numbers z = re + i·im for the quantum engine, in two forms:
 *                  - `Complex`, an immutable-by-convention object {re, im}, for scalars (amplitudes, phases);
 *                  - `CVec`, a split representation {re: Float64Array, im: Float64Array} of equal length, for
 *                    wave functions and state vectors in hot loops (no per-element allocation).
 * Dynamics:      none. Pure arithmetic: add, sub, mul, div, conj, abs, abs2, arg, exp, fromPolar, scale.
 *                Scalar functions allocate one small object per call; the `CVec` functions with the suffix
 *                `InPlace` (or an `out` argument) allocate nothing.
 * Boundary:      none.
 * Ignored:       overflow of intermediate squares (abs uses Math.hypot, abs2 does not guard against 1e154+).
 *                No branch-cut conventions beyond arg ∈ (−π, π] (Math.atan2).
 * Valid when:    arguments are finite doubles.
 * Failure modes: NaN propagates silently; `div` by 0 gives Infinity/NaN components (IEEE), it does not throw.
 *                `CVec` functions that take two vectors assume equal length and do not check it.
 */

export interface Complex {
  re: number;
  im: number;
}

export const ZERO: Complex = { re: 0, im: 0 };
export const ONE: Complex = { re: 1, im: 0 };
export const I: Complex = { re: 0, im: 1 };

export function complex(re: number, im = 0): Complex {
  return { re, im };
}
export function add(a: Complex, b: Complex): Complex {
  return { re: a.re + b.re, im: a.im + b.im };
}
export function sub(a: Complex, b: Complex): Complex {
  return { re: a.re - b.re, im: a.im - b.im };
}
export function mul(a: Complex, b: Complex): Complex {
  return { re: a.re * b.re - a.im * b.im, im: a.re * b.im + a.im * b.re };
}
export function div(a: Complex, b: Complex): Complex {
  const d = b.re * b.re + b.im * b.im;
  return { re: (a.re * b.re + a.im * b.im) / d, im: (a.im * b.re - a.re * b.im) / d };
}
export function conj(a: Complex): Complex {
  return { re: a.re, im: -a.im };
}
/** |z| */
export function abs(a: Complex): number {
  return Math.hypot(a.re, a.im);
}
/** |z|² */
export function abs2(a: Complex): number {
  return a.re * a.re + a.im * a.im;
}
/** arg z ∈ (−π, π] */
export function arg(a: Complex): number {
  return Math.atan2(a.im, a.re);
}
/** e^z */
export function exp(a: Complex): Complex {
  const m = Math.exp(a.re);
  return { re: m * Math.cos(a.im), im: m * Math.sin(a.im) };
}
/** r·e^{iθ} */
export function fromPolar(r: number, theta: number): Complex {
  return { re: r * Math.cos(theta), im: r * Math.sin(theta) };
}
/** s·z for real s */
export function scale(a: Complex, s: number): Complex {
  return { re: a.re * s, im: a.im * s };
}
/** principal square root */
export function sqrt(a: Complex): Complex {
  const r = Math.hypot(a.re, a.im);
  const re = Math.sqrt((r + a.re) / 2);
  const im = Math.sqrt(Math.max(0, (r - a.re) / 2));
  return { re, im: a.im < 0 ? -im : im };
}

// ---------------------------------------------------------------- split arrays

export interface CVec {
  re: Float64Array;
  im: Float64Array;
}

/** zero vector of length n */
export function cvec(n: number): CVec {
  return { re: new Float64Array(n), im: new Float64Array(n) };
}
/** copy of re (and im, zeros when omitted) */
export function cvecFrom(re: ArrayLike<number>, im?: ArrayLike<number>): CVec {
  const v = cvec(re.length);
  v.re.set(re);
  if (im) v.im.set(im);
  return v;
}
export function cvecCopy(a: CVec): CVec {
  return { re: Float64Array.from(a.re), im: Float64Array.from(a.im) };
}
/** Σ |aₖ|² */
export function cvecNorm2(a: CVec): number {
  let s = 0;
  for (let k = 0; k < a.re.length; k++) s += a.re[k]! * a.re[k]! + a.im[k]! * a.im[k]!;
  return s;
}
/** Σ conj(aₖ)·bₖ  (inner product ⟨a|b⟩, antilinear in the first argument) */
export function cvecDot(a: CVec, b: CVec): Complex {
  let re = 0;
  let im = 0;
  for (let k = 0; k < a.re.length; k++) {
    const ar = a.re[k]!;
    const ai = a.im[k]!;
    const br = b.re[k]!;
    const bi = b.im[k]!;
    re += ar * br + ai * bi;
    im += ar * bi - ai * br;
  }
  return { re, im };
}
/** a ← s·a for real s */
export function cvecScaleInPlace(a: CVec, s: number): void {
  for (let k = 0; k < a.re.length; k++) {
    a.re[k] = a.re[k]! * s;
    a.im[k] = a.im[k]! * s;
  }
}
/** a ← a·b elementwise (complex product) */
export function cvecMulInPlace(a: CVec, b: CVec): void {
  for (let k = 0; k < a.re.length; k++) {
    const ar = a.re[k]!;
    const ai = a.im[k]!;
    const br = b.re[k]!;
    const bi = b.im[k]!;
    a.re[k] = ar * br - ai * bi;
    a.im[k] = ar * bi + ai * br;
  }
}
/** out[k] = |aₖ|² (allocates when out is omitted) */
export function cvecAbs2(a: CVec, out?: Float64Array): Float64Array {
  const o = out ?? new Float64Array(a.re.length);
  for (let k = 0; k < a.re.length; k++) o[k] = a.re[k]! * a.re[k]! + a.im[k]! * a.im[k]!;
  return o;
}
/** a ← a/√(Σ|aₖ|²) ; returns the old norm */
export function cvecNormalizeInPlace(a: CVec): number {
  const n = Math.sqrt(cvecNorm2(a));
  if (n > 0) cvecScaleInPlace(a, 1 / n);
  return n;
}
