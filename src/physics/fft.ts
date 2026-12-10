/**
 * MODEL SPECIFICATION
 *
 * System:        the discrete Fourier transform of N = 2^m samples on split arrays (re, im), radix-2
 *                decimation-in-time. Convention: forward X_k = Σ_j x_j e^{−2πi jk/N} (unnormalised), inverse
 *                x_j = (1/N) Σ_k X_k e^{+2πi jk/N}. For a function sampled on a grid xⱼ = x₀ + j·dx the wavenumbers
 *                are kₖ = 2π·k/(N·dx) for k < N/2 and 2π·(k − N)/(N·dx) otherwise (`fftWavenumbers`), the same sign
 *                as the course's ⟨x|p⟩ = e^{ipx/ħ}/√(2πħ) (ψ(x) = ∫φ(k)e^{ikx}dk/√(2π), φ(k) = ∫ψ(x)e^{−ikx}dx/√(2π)).
 * Dynamics:      none.
 * Boundary:      periodic (the DFT treats the samples as one period).
 * Ignored:       non-power-of-two lengths (throws), real-input optimisations.
 * Valid when:    the function is negligible at the grid ends (no wrap-around) and band-limited below π/dx
 *                (else aliasing).
 * Failure modes: N not a power of two → RangeError. Twiddle tables are cached per size (module-level, read-only
 *                after creation: safe for single-threaded use).
 */

export function isPow2(n: number): boolean {
  return Number.isInteger(n) && n >= 1 && (n & (n - 1)) === 0;
}

const twiddleCache = new Map<number, { cos: Float64Array; sin: Float64Array; rev: Uint32Array }>();

function tables(n: number): { cos: Float64Array; sin: Float64Array; rev: Uint32Array } {
  let t = twiddleCache.get(n);
  if (!t) {
    const cos = new Float64Array(n / 2);
    const sin = new Float64Array(n / 2);
    for (let k = 0; k < n / 2; k++) {
      cos[k] = Math.cos((2 * Math.PI * k) / n);
      sin[k] = Math.sin((2 * Math.PI * k) / n);
    }
    const rev = new Uint32Array(n);
    let bits = 0;
    while (1 << bits < n) bits++;
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
      rev[i] = r;
    }
    t = { cos, sin, rev };
    twiddleCache.set(n, t);
  }
  return t;
}

function transform(re: Float64Array, im: Float64Array, sign: 1 | -1): void {
  const n = re.length;
  if (!isPow2(n) || im.length !== n) throw new RangeError('fft: length must be a power of two and re/im equal');
  if (n === 1) return;
  const { cos, sin, rev } = tables(n);
  for (let i = 0; i < n; i++) {
    const j = rev[i]!;
    if (j > i) {
      const tr = re[i]!;
      re[i] = re[j]!;
      re[j] = tr;
      const ti = im[i]!;
      im[i] = im[j]!;
      im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const step = n / len;
    for (let start = 0; start < n; start += len) {
      for (let k = 0; k < half; k++) {
        const wr = cos[k * step]!;
        const wi = sign * sin[k * step]!;
        const a = start + k;
        const b = a + half;
        const xr = re[b]! * wr - im[b]! * wi;
        const xi = re[b]! * wi + im[b]! * wr;
        re[b] = re[a]! - xr;
        im[b] = im[a]! - xi;
        re[a] = re[a]! + xr;
        im[a] = im[a]! + xi;
      }
    }
  }
}

/** in-place forward DFT, X_k = Σ x_j e^{−2πi jk/N} */
export function fft(re: Float64Array, im: Float64Array): void {
  transform(re, im, -1);
}
/** in-place inverse DFT including the factor 1/N */
export function ifft(re: Float64Array, im: Float64Array): void {
  transform(re, im, 1);
  const n = re.length;
  for (let i = 0; i < n; i++) {
    re[i] = re[i]! / n;
    im[i] = im[i]! / n;
  }
}
/** wavenumbers kₖ (rad per unit length) in FFT order for N samples spaced dx */
export function fftWavenumbers(n: number, dx: number): Float64Array {
  const k = new Float64Array(n);
  const f = (2 * Math.PI) / (n * dx);
  for (let i = 0; i < n; i++) k[i] = (i < n / 2 ? i : i - n) * f;
  return k;
}

export interface Spectrum {
  /** wavenumbers, ascending */
  k: Float64Array;
  re: Float64Array;
  im: Float64Array;
}

/**
 * φ(k) = (1/√(2π)) ∫ ψ(x) e^{−ikx} dx (ħ = 1) for ψ sampled at xⱼ = x0 + j·dx, as an ascending-k array
 * (the phase of the grid origin x0 is included, so φ is the continuous transform up to aliasing).
 * Parseval: Σ|φ|²dk = Σ|ψ|²dx with dk = 2π/(N dx).
 */
export function continuousFourier(psiRe: ArrayLike<number>, psiIm: ArrayLike<number>, dx: number, x0: number): Spectrum {
  const n = psiRe.length;
  const re = Float64Array.from(psiRe);
  const im = Float64Array.from(psiIm);
  fft(re, im);
  const kf = fftWavenumbers(n, dx);
  const pre = dx / Math.sqrt(2 * Math.PI);
  const k = new Float64Array(n);
  const ore = new Float64Array(n);
  const oim = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const j = (i + n / 2) % n; // ascending order starts at k = −π/dx
    const kk = kf[j]!;
    const c = Math.cos(-kk * x0);
    const s = Math.sin(-kk * x0);
    k[i] = kk;
    ore[i] = pre * (re[j]! * c - im[j]! * s);
    oim[i] = pre * (re[j]! * s + im[j]! * c);
  }
  return { k, re: ore, im: oim };
}
