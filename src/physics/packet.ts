/**
 * MODEL SPECIFICATION
 *
 * System:        a 1D wave packet ψ(x, t) in dimensionless units ħ = m = 1 (mapping to SI as in grid1d.ts), on a
 *                periodic uniform grid xⱼ = xmin + j·dx, j = 0…N−1, N = 2^m ≤ 1024 (figures keep N ≤ 1024).
 *                Course convention: Gaussian packet
 *                  ψ(x) = (2πσ²)^{−1/4} exp(−(x − x₀)²/(4σ²)) e^{i p₀ x},
 *                so |ψ|² is a Gaussian of standard deviation σ = Δx, ⟨x⟩ = x₀, ⟨p⟩ = p₀, Δp = 1/(2σ), ΔxΔp = ½
 *                (ħ = 1). Free spreading: σ(t) = σ√(1 + (t/τ)²), τ = 2mσ²/ħ = 2σ².
 * Dynamics:      second-order split operator, one step of dt:
 *                  ψ ← e^{−iV dt/2} · F⁻¹ e^{−i k² dt/2} F · e^{−iV dt/2} ψ        (ħ = m = 1)
 *                Unitary to round-off (norm drift ~1e-16 per step) when there is no absorber; the splitting error is
 *                O(dt³) per step, O(dt²) overall, proportional to the commutator [T, V].
 * Boundary:      periodic through the FFT. Optional absorbing boundary: a negative imaginary potential −iW(x) with
 *                W(x) = strength·(d/width)² within `width` of either end (d the depth into the layer, 0 at the inner
 *                edge and `width` at the grid end), applied as the factor e^{−W dt/2} in each half-step; it removes norm.
 * Ignored:       the fast-oscillating phase of the exact propagator beyond second order; reflection from the absorber
 *                (small if the packet's wavelength ≪ width and strength·width/p ~ 1…10).
 * Valid when:    packet content stays below k_max = π/dx (p₀ + 5/(2σ) ≪ π/dx); dt·V_max ≲ 1 and dt·k²/2 ≲ 1 for
 *                phase accuracy; the packet does not reach the grid ends (periodic wrap) unless absorbing.
 * Failure modes: N not a power of two → RangeError; a packet touching the edge wraps around to the other side;
 *                momentum beyond π/dx aliases silently (no warning), shows as a packet moving the wrong way.
 */

import { fft, fftWavenumbers, ifft, isPow2 } from './fft';

export interface PeriodicGrid {
  n: number;
  xmin: number;
  dx: number;
  x: Float64Array;
  /** wavenumbers in FFT order */
  k: Float64Array;
}

/** n = 2^m points on [xmin, xmax) (the point xmax is the same as xmin by periodicity) */
export function makePeriodicGrid(xmin: number, xmax: number, n: number): PeriodicGrid {
  if (!isPow2(n)) throw new RangeError('makePeriodicGrid: n must be a power of two');
  const dx = (xmax - xmin) / n;
  const x = new Float64Array(n);
  for (let j = 0; j < n; j++) x[j] = xmin + j * dx;
  return { n, xmin, dx, x, k: fftWavenumbers(n, dx) };
}

export interface Wavefunction {
  re: Float64Array;
  im: Float64Array;
}

export interface GaussianParams {
  x0: number;
  p0: number;
  /** standard deviation of |ψ|² (= Δx) */
  sigma: number;
}

/** the course's Gaussian packet on a grid (normalised in the continuum; discrete norm = 1 to ~1e-15 when resolved) */
export function gaussianPacket(grid: PeriodicGrid, p: GaussianParams): Wavefunction {
  const re = new Float64Array(grid.n);
  const im = new Float64Array(grid.n);
  const a = Math.pow(2 * Math.PI * p.sigma * p.sigma, -0.25);
  for (let j = 0; j < grid.n; j++) {
    const x = grid.x[j]!;
    const env = a * Math.exp(-((x - p.x0) ** 2) / (4 * p.sigma * p.sigma));
    re[j] = env * Math.cos(p.p0 * x);
    im[j] = env * Math.sin(p.p0 * x);
  }
  return { re, im };
}

/** width σ(t) = σ√(1 + (t/τ)²), τ = 2σ² (free packet, ħ = m = 1) */
export function freeWidth(sigma: number, t: number): number {
  const tau = 2 * sigma * sigma;
  return sigma * Math.sqrt(1 + (t / tau) ** 2);
}

export interface Absorber {
  /** thickness of the absorbing layer at each end, in length units */
  width: number;
  /** W₀: the rate (energy units) at the outer edge */
  strength: number;
}

export interface Propagator {
  grid: PeriodicGrid;
  dt: number;
  /** advance ψ by one step, in place */
  step(psi: Wavefunction): void;
  /** advance by `steps` steps, in place */
  evolve(psi: Wavefunction, steps: number): void;
}

/** split-operator propagator for V(x) (use `() => 0` for a free particle) */
export function createPropagator(
  grid: PeriodicGrid,
  V: (x: number) => number,
  dt: number,
  options: { absorber?: Absorber } = {},
): Propagator {
  const n = grid.n;
  const vr = new Float64Array(n);
  const vi = new Float64Array(n);
  const kr = new Float64Array(n);
  const ki = new Float64Array(n);
  const xmax = grid.xmin + n * grid.dx;
  const ab = options.absorber;
  for (let j = 0; j < n; j++) {
    const x = grid.x[j]!;
    let w = 0;
    if (ab) {
      const dl = ab.width - (x - grid.xmin);
      const dr = ab.width - (xmax - x);
      const d = Math.max(dl, dr, 0);
      w = ab.strength * (d / ab.width) ** 2;
    }
    const ph = (-V(x) * dt) / 2;
    const damp = Math.exp((-w * dt) / 2);
    vr[j] = damp * Math.cos(ph);
    vi[j] = damp * Math.sin(ph);
    const kph = (-grid.k[j]! * grid.k[j]! * dt) / 2;
    kr[j] = Math.cos(kph);
    ki[j] = Math.sin(kph);
  }
  const mulPhase = (psi: Wavefunction, pr: Float64Array, pi: Float64Array) => {
    for (let j = 0; j < n; j++) {
      const a = psi.re[j]!;
      const b = psi.im[j]!;
      psi.re[j] = a * pr[j]! - b * pi[j]!;
      psi.im[j] = a * pi[j]! + b * pr[j]!;
    }
  };
  const step = (psi: Wavefunction) => {
    mulPhase(psi, vr, vi);
    fft(psi.re, psi.im);
    mulPhase(psi, kr, ki);
    ifft(psi.re, psi.im);
    mulPhase(psi, vr, vi);
  };
  return {
    grid,
    dt,
    step,
    evolve(psi, steps) {
      for (let s = 0; s < steps; s++) step(psi);
    },
  };
}

export interface Moments {
  /** Σ|ψ|²dx */
  norm: number;
  /** ⟨x⟩, ⟨p⟩ (normalised by the norm) */
  x: number;
  p: number;
  /** Δx, Δp */
  dx: number;
  dp: number;
}

/** norm, ⟨x⟩, ⟨p⟩, Δx, Δp of ψ (⟨p⟩ and Δp from the FFT, ħ = 1) */
export function moments(grid: PeriodicGrid, psi: Wavefunction): Moments {
  const n = grid.n;
  let s = 0;
  let sx = 0;
  let sxx = 0;
  for (let j = 0; j < n; j++) {
    const d = psi.re[j]! ** 2 + psi.im[j]! ** 2;
    s += d;
    sx += d * grid.x[j]!;
    sxx += d * grid.x[j]! ** 2;
  }
  const fr = Float64Array.from(psi.re);
  const fi = Float64Array.from(psi.im);
  fft(fr, fi);
  let t = 0;
  let sp = 0;
  let spp = 0;
  for (let j = 0; j < n; j++) {
    const d = fr[j]! ** 2 + fi[j]! ** 2;
    t += d;
    sp += d * grid.k[j]!;
    spp += d * grid.k[j]! ** 2;
  }
  const mx = sx / s;
  const mp = sp / t;
  return {
    norm: s * grid.dx,
    x: mx,
    p: mp,
    dx: Math.sqrt(Math.max(0, sxx / s - mx * mx)),
    dp: Math.sqrt(Math.max(0, spp / t - mp * mp)),
  };
}

/** Σ|ψ|²dx */
export function norm(grid: PeriodicGrid, psi: Wavefunction): number {
  let s = 0;
  for (let j = 0; j < grid.n; j++) s += psi.re[j]! ** 2 + psi.im[j]! ** 2;
  return s * grid.dx;
}

/** ⟨f(x)⟩ for a normalised ψ (e.g. the force −V'(x) for Ehrenfest's theorem) */
export function expectFunction(grid: PeriodicGrid, psi: Wavefunction, f: (x: number) => number): number {
  let s = 0;
  let w = 0;
  for (let j = 0; j < grid.n; j++) {
    const d = psi.re[j]! ** 2 + psi.im[j]! ** 2;
    s += d * f(grid.x[j]!);
    w += d;
  }
  return s / w;
}

/** ⟨H⟩ = ⟨p²⟩/2 + ⟨V⟩ for a normalised ψ */
export function energy(grid: PeriodicGrid, psi: Wavefunction, V: (x: number) => number): number {
  const fr = Float64Array.from(psi.re);
  const fi = Float64Array.from(psi.im);
  fft(fr, fi);
  let t = 0;
  let spp = 0;
  for (let j = 0; j < grid.n; j++) {
    const d = fr[j]! ** 2 + fi[j]! ** 2;
    t += d;
    spp += d * grid.k[j]! ** 2;
  }
  return spp / t / 2 + expectFunction(grid, psi, V);
}

/** |ψ(x)|² on the grid */
export function density(psi: Wavefunction): Float64Array {
  const o = new Float64Array(psi.re.length);
  for (let j = 0; j < o.length; j++) o[j] = psi.re[j]! ** 2 + psi.im[j]! ** 2;
  return o;
}

/** |φ(k)|² in ascending-k order (φ normalised so that Σ|φ|²dk = Σ|ψ|²dx), with the k axis */
export function momentumDensity(grid: PeriodicGrid, psi: Wavefunction): { k: Float64Array; rho: Float64Array } {
  const n = grid.n;
  const fr = Float64Array.from(psi.re);
  const fi = Float64Array.from(psi.im);
  fft(fr, fi);
  const k = new Float64Array(n);
  const rho = new Float64Array(n);
  const f = (grid.dx * grid.dx) / (2 * Math.PI);
  for (let i = 0; i < n; i++) {
    const j = (i + n / 2) % n;
    k[i] = grid.k[j]!;
    rho[i] = f * (fr[j]! ** 2 + fi[j]! ** 2);
  }
  return { k, rho };
}
