/**
 * MODEL SPECIFICATION (FourierPair)
 *
 * System:        a function f(x) and its transform F(k) = (2π)^(−1/2) ∫ f(x) e^{−ikx} dx (the course convention;
 *                in quantum mode ħ = 1, p = ħk, φ(p) = F(p/ħ)/√ħ, ⟨x|p⟩ = e^{ipx/ħ}/√(2πħ)). Five shapes, every one
 *                normalised ∫|f|²dx = 1 so that Parseval gives ∫|F|²dk = 1. `sigma` is Δx = √(⟨x²⟩ − ⟨x⟩²) of |f|²
 *                for every shape except two-gaussians, where it is the std of each lobe:
 *                  gaussian       f = (2πσ²)^(−1/4) e^{−x²/4σ²}          F = (2σ²/π)^(1/4) e^{−σ²k²}   Δx = σ, Δk = 1/2σ
 *                  box            f = (2a)^(−1/2) on |x| < a, a = σ√3    F = √(a/π) sin(ka)/(ka)       Δk = ∞
 *                  exp-abs        f = b^(−1/2) e^{−|x|/b}, b = σ√2       F = √(2b/π)/(1 + b²k²)        Δx = σ, Δk = 1/b
 *                  packet         f = gaussian · e^{ik₀x}                F = gaussian F shifted to k₀   Δx = σ, Δk = 1/2σ
 *                  two-gaussians  f = N[g(x − s/2) + g(x + s/2)]         F = 2N cos(ks/2) G(k)          closed forms below
 *                where N⁻² = 2(1 + e^{−s²/8σ²}).
 * Dynamics:      none.
 * Boundary:      the FFT overlay samples f on 1024 points of [−16, 16) (dx = 1/32, Nyquist k = 100) and uses
 *                `continuousFourier` of src/physics/fft.ts; the drawn curves are the closed forms, the FFT dots the check.
 * Ignored:       none of the closed forms is approximated; only the FFT dots carry discretisation error.
 * Valid when:    σ ∈ [0.2, 2], |k₀| ≤ 6, s ≤ 8, so that f is negligible at the grid ends (wrap-around) and F below the
 *                Nyquist wavenumber (aliasing).
 * Failure modes: the box has Δk = ∞ (|F|² ~ 1/k²): `dk` is Infinity, never a number from a truncated grid. A box edge that
 *                falls inside a cell is sampled with the covered fraction of that cell, so the sampled area is exact.
 */

import { continuousFourier, type Spectrum } from '~/physics/fft';

export type Mode = 'math' | 'quantum';
export type Shape = 'gaussian' | 'box' | 'exp-abs' | 'two-gaussians' | 'packet';

export const SHAPES: Shape[] = ['gaussian', 'box', 'exp-abs', 'two-gaussians', 'packet'];

export const SIGMA = { min: 0.2, max: 2, step: 0.05, def: 1 };
export const K0 = { min: -6, max: 6, step: 0.1, def: 2 };
export const SEP = { min: 0, max: 8, step: 0.25, def: 3 };

/** the FFT sampling grid: 1024 points of [−16, 16) */
export const GRID = { n: 1024, xmin: -16, dx: 1 / 32 };
/** both panels show [−VIEW, VIEW] (x and k, or x and p) */
export const VIEW = 10;

export interface Params {
  shape: Shape;
  sigma: number;
  k0: number;
  sep: number;
}

export const isShape = (v: unknown): v is Shape => typeof v === 'string' && (SHAPES as string[]).includes(v);

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const snap = (v: number, lo: number, hi: number, step: number) => clamp(Math.round(Math.round(v / step) * step * 1e6) / 1e6, lo, hi);

/** every number clamped to its slider range and snapped to its step */
export function clampParams(p: Params): Params {
  return {
    shape: isShape(p.shape) ? p.shape : 'gaussian',
    sigma: snap(p.sigma, SIGMA.min, SIGMA.max, SIGMA.step),
    k0: snap(p.k0, K0.min, K0.max, K0.step),
    sep: snap(p.sep, SEP.min, SEP.max, SEP.step),
  };
}

// ---------------------------------------------------------------- closed forms

const boxHalf = (sigma: number) => sigma * Math.sqrt(3);
const expScale = (sigma: number) => sigma * Math.SQRT2;
/** overlap of the two lobes, e^{−s²/8σ²} */
const overlap = (sigma: number, sep: number) => Math.exp(-(sep * sep) / (8 * sigma * sigma));
const twoNorm = (sigma: number, sep: number) => 1 / Math.sqrt(2 * (1 + overlap(sigma, sep)));
const gaussAmp = (sigma: number) => Math.pow(2 * Math.PI * sigma * sigma, -0.25);
const gaussAmpK = (sigma: number) => Math.pow((2 * sigma * sigma) / Math.PI, 0.25);

/** f(x) = [Re, Im] */
export function fAt(p: Params, x: number): [number, number] {
  const { sigma } = p;
  switch (p.shape) {
    case 'gaussian':
      return [gaussAmp(sigma) * Math.exp(-(x * x) / (4 * sigma * sigma)), 0];
    case 'packet': {
      const e = gaussAmp(sigma) * Math.exp(-(x * x) / (4 * sigma * sigma));
      return [e * Math.cos(p.k0 * x), e * Math.sin(p.k0 * x)];
    }
    case 'box': {
      const a = boxHalf(sigma);
      return [Math.abs(x) < a ? 1 / Math.sqrt(2 * a) : 0, 0];
    }
    case 'exp-abs': {
      const b = expScale(sigma);
      return [Math.exp(-Math.abs(x) / b) / Math.sqrt(b), 0];
    }
    case 'two-gaussians': {
      const h = p.sep / 2;
      const g = (u: number) => gaussAmp(sigma) * Math.exp(-(u * u) / (4 * sigma * sigma));
      return [twoNorm(sigma, p.sep) * (g(x - h) + g(x + h)), 0];
    }
  }
}

/** F(k) = [Re, Im] (every shape here has a real transform) */
export function FAt(p: Params, k: number): [number, number] {
  const { sigma } = p;
  switch (p.shape) {
    case 'gaussian':
      return [gaussAmpK(sigma) * Math.exp(-sigma * sigma * k * k), 0];
    case 'packet':
      return [gaussAmpK(sigma) * Math.exp(-sigma * sigma * (k - p.k0) ** 2), 0];
    case 'box': {
      const a = boxHalf(sigma);
      const u = k * a;
      return [Math.sqrt(a / Math.PI) * (Math.abs(u) < 1e-9 ? 1 : Math.sin(u) / u), 0];
    }
    case 'exp-abs': {
      const b = expScale(sigma);
      return [Math.sqrt((2 * b) / Math.PI) / (1 + b * b * k * k), 0];
    }
    case 'two-gaussians':
      return [2 * twoNorm(sigma, p.sep) * Math.cos((k * p.sep) / 2) * gaussAmpK(sigma) * Math.exp(-sigma * sigma * k * k), 0];
  }
}

export interface Widths {
  /** ⟨x⟩ and Δx */
  xMean: number;
  dx: number;
  /** ⟨k⟩ and Δk (Infinity for the box) */
  kMean: number;
  dk: number;
}

/** the exact standard deviations of |f|² and |F|² */
export function widths(p: Params): Widths {
  const { sigma } = p;
  switch (p.shape) {
    case 'gaussian':
      return { xMean: 0, dx: sigma, kMean: 0, dk: 1 / (2 * sigma) };
    case 'packet':
      return { xMean: 0, dx: sigma, kMean: p.k0, dk: 1 / (2 * sigma) };
    case 'box':
      return { xMean: 0, dx: boxHalf(sigma) / Math.sqrt(3), kMean: 0, dk: Infinity };
    case 'exp-abs':
      return { xMean: 0, dx: expScale(sigma) / Math.SQRT2, kMean: 0, dk: 1 / expScale(sigma) };
    case 'two-gaussians': {
      const a = p.sep / 2;
      const ov = overlap(sigma, p.sep);
      const s2 = 1 / (4 * sigma * sigma);
      const dx2 = sigma * sigma + (a * a) / (1 + ov);
      const dk2 = s2 - (4 * a * a * s2 * s2 * ov) / (1 + ov);
      return { xMean: 0, dx: Math.sqrt(dx2), kMean: 0, dk: Math.sqrt(Math.max(dk2, 0)) };
    }
  }
}

export const product = (w: Widths) => w.dx * w.dk;

// ---------------------------------------------------------------- FFT overlay

export interface Sampled {
  x: Float64Array;
  re: Float64Array;
  im: Float64Array;
}

/** f on the FFT grid; a box edge inside a cell is weighted by the covered fraction of the cell (exact sampled area) */
export function sampleF(p: Params): Sampled {
  const { n, xmin, dx } = GRID;
  const x = new Float64Array(n);
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  const a = p.shape === 'box' ? boxHalf(p.sigma) : 0;
  for (let j = 0; j < n; j++) {
    const xj = xmin + j * dx;
    x[j] = xj;
    const [r, i] = fAt(p, xj);
    let w = 1;
    if (p.shape === 'box') {
      const lo = Math.max(xj - dx / 2, -a);
      const hi = Math.min(xj + dx / 2, a);
      w = Math.max(0, hi - lo) / dx;
      re[j] = w / Math.sqrt(2 * a);
      im[j] = 0;
      continue;
    }
    re[j] = r * w;
    im[j] = i * w;
  }
  return { x, re, im };
}

/** the course-convention transform of the sampled f (ascending k) */
export function fftSpectrum(p: Params): Spectrum {
  const s = sampleF(p);
  return continuousFourier(s.re, s.im, GRID.dx, GRID.xmin);
}

export interface Parseval {
  /** Σ|f_j|²dx */
  nx: number;
  /** Σ|φ_FFT|²dk, dk = 2π/(N dx) */
  nk: number;
}

/** the discrete Parseval identity of the FFT samples (holds to rounding: it checks the scale factors of the convention) */
export function parseval(p: Params, spec: Spectrum = fftSpectrum(p)): Parseval {
  const s = sampleF(p);
  let nx = 0;
  for (let j = 0; j < s.re.length; j++) nx += s.re[j]! ** 2 + s.im[j]! ** 2;
  nx *= GRID.dx;
  const dk = (2 * Math.PI) / (GRID.n * GRID.dx);
  let nk = 0;
  for (let j = 0; j < spec.re.length; j++) nk += spec.re[j]! ** 2 + spec.im[j]! ** 2;
  return { nx, nk: nk * dk };
}

// ---------------------------------------------------------------- tasks

export const TASK_IDS = ['narrow', 'minimum', 'shifted', 'fringes'] as const;
export type TaskId = (typeof TASK_IDS)[number];

/**
 * whether the state satisfies the task (the figure calls this only after a learner's own change):
 *   narrow   σ ≤ 0.3
 *   minimum  ΔxΔk within 1% of ½ (a Gaussian or a packet)
 *   shifted  packet with k₀ = 3 ± 0.1
 *   fringes  two-gaussians with sep ≥ 4
 */
export function taskHolds(id: string, p: Params): boolean {
  switch (id) {
    case 'narrow':
      return p.sigma <= 0.3 + 1e-9;
    case 'minimum': {
      const pr = product(widths(p));
      return Number.isFinite(pr) && Math.abs(pr / 0.5 - 1) <= 0.01;
    }
    case 'shifted':
      return p.shape === 'packet' && Math.abs(p.k0 - 3) <= 0.1 + 1e-9;
    case 'fringes':
      return p.shape === 'two-gaussians' && p.sep >= 4 - 1e-9;
    default:
      return false;
  }
}

// ---------------------------------------------------------------- norms of the closed forms

/** ∫|f|²dx of the closed form: midpoint sum on [−24, 24] (1e-3 spacing); the box is exactly (2a)·1/(2a) = 1 */
export function normX(p: Params): number {
  if (p.shape === 'box') return 1;
  const n = 48000;
  const h = 48 / n;
  let s = 0;
  for (let i = 0; i < n; i++) {
    const [re, im] = fAt(p, -24 + (i + 0.5) * h);
    s += re * re + im * im;
  }
  return s * h;
}

/**
 * ∫|F|²dk of the closed form: midpoint sum on [−300, 300] (0.01 spacing); the box adds the mean tail
 * 2∫_K^∞ (a/π) sin²(ka)/(ka)² dk ≈ 1/(πaK) of |F|² ~ 1/k² beyond K
 */
export function normK(p: Params): number {
  const K = 300;
  const n = 60000;
  const h = (2 * K) / n;
  let s = 0;
  for (let i = 0; i < n; i++) {
    const [re, im] = FAt(p, -K + (i + 0.5) * h);
    s += re * re + im * im;
  }
  s *= h;
  if (p.shape === 'box') s += 1 / (Math.PI * boxHalf(p.sigma) * K);
  return s;
}
