/**
 * MODEL SPECIFICATION
 *
 * System:        the 1D harmonic oscillator H = p²/2m + mω²x²/2 in scaled units: ξ = x/x₀ with x₀ = √(ħ/mω), momentum
 *                in units √(mħω), energy in ħω, time in 1/ω (so ħ = m = ω = 1). Eₙ = n + ½.
 *                  ψₙ(ξ) = (2ⁿ n!)^{−1/2} π^{−1/4} Hₙ(ξ) e^{−ξ²/2}    (physicists' Hₙ, H₁ = 2ξ),
 *                computed by the stable recurrence ψ₀ = π^{−1/4}e^{−ξ²/2}, ψ_{n+1} = √(2/(n+1)) ξ ψₙ − √(n/(n+1)) ψ_{n−1}
 *                (no factorials, so no overflow). Momentum space (course convention ⟨x|p⟩ = e^{ipx/ħ}/√(2πħ)):
 *                φₙ(p) = (−i)ⁿ ψₙ(p) in these units. Coherent states |α⟩ = e^{−|α|²/2} Σ αⁿ/√n! |n⟩, α = |α|e^{iφ}:
 *                Poisson weights Pₙ = e^{−|α|²}|α|^{2n}/n!, ⟨ξ⟩(t) = √2 |α| cos(t − φ), ⟨p⟩(t) = −√2 |α| sin(t − φ),
 *                ψ_α(ξ, t) = π^{−1/4} exp(−(ξ − ξ_c)²/2 + i p_c ξ − i ξ_c p_c/2 − it/2) with (ξ_c, p_c) = (⟨ξ⟩, ⟨p⟩)(t).
 *                Classical probability density of an orbit of energy E: ρ(ξ) = 1/(π√(2E − ξ²)) for |ξ| < √(2E).
 * Dynamics:      |α(t)⟩ = |α e^{−it}⟩ up to the global phase e^{−it/2}.
 * Boundary:      ψₙ → 0 as |ξ| → ∞; the recurrence underflows to 0 beyond |ξ| ≈ 38 (e^{−ξ²/2} < 1e-308).
 * Ignored:       anharmonicity; for the classical density, the quantum oscillations (it is the n → ∞ average).
 * Valid when:    n ≲ 200 (checked orthonormal to ~1e-12 on a grid with spacing ≤ 0.02); `coherentExpansion` needs
 *                nmax ≳ |α|² + 8|α| + 20 for 1e-12 accuracy.
 * Failure modes: ρ_classical has integrable 1/√ singularities at the turning points (returned as Infinity at exactly
 *                ±√(2E)); the Poisson weights use log-factorials (relative error ~1e-15·n for large n).
 */

import type { Complex } from './complex';

/** alias of `Complex` from complex.ts, kept for callers of `momentumFunction` */
export type Complex2 = Complex;

/** Eₙ = n + ½ (units of ħω) */
export function oscillatorEnergy(n: number): number {
  return n + 0.5;
}

/** ψ₀…ψ_nmax at ξ (one pass of the recurrence) */
export function hermiteFunctions(nmax: number, xi: number): Float64Array {
  const out = new Float64Array(nmax + 1);
  out[0] = Math.pow(Math.PI, -0.25) * Math.exp((-xi * xi) / 2);
  if (nmax >= 1) out[1] = Math.sqrt(2) * xi * out[0]!;
  for (let n = 1; n < nmax; n++) {
    out[n + 1] = Math.sqrt(2 / (n + 1)) * xi * out[n]! - Math.sqrt(n / (n + 1)) * out[n - 1]!;
  }
  return out;
}
/** ψₙ(ξ) */
export function hermiteFunction(n: number, xi: number): number {
  return hermiteFunctions(n, xi)[n]!;
}
/** ψₙ on the points xis (ascending or not) */
export function hermiteFunctionArray(n: number, xis: ArrayLike<number>): Float64Array {
  const o = new Float64Array(xis.length);
  for (let i = 0; i < xis.length; i++) o[i] = hermiteFunction(n, xis[i]!);
  return o;
}
/** φₙ(p) = (−i)ⁿ ψₙ(p) */
export function momentumFunction(n: number, p: number): Complex2 {
  const v = hermiteFunction(n, p);
  switch (n % 4) {
    case 0:
      return { re: v, im: 0 };
    case 1:
      return { re: 0, im: -v };
    case 2:
      return { re: -v, im: 0 };
    default:
      return { re: 0, im: v };
  }
}

/** |ψₙ(ξ)|² */
export function quantumDensity(n: number, xi: number): number {
  const v = hermiteFunction(n, xi);
  return v * v;
}
/** classical density 1/(π√(2E − ξ²)) of the oscillator of energy E (units ħω), 0 outside |ξ| < √(2E) */
export function classicalDensity(xi: number, E: number): number {
  const a2 = 2 * E;
  if (xi * xi > a2) return 0;
  if (xi * xi === a2) return Infinity;
  return 1 / (Math.PI * Math.sqrt(a2 - xi * xi));
}
/** classical turning points ±√(2E) */
export function classicalAmplitude(E: number): number {
  return Math.sqrt(2 * E);
}

// ----------------------------------------------------------------- coherent states

/** ln n!: exact table for n < 30, Stirling series (absolute error < 1e-13) beyond */
function lnFactorial(n: number): number {
  if (n < 30) {
    let s = 0;
    for (let k = 2; k <= n; k++) s += Math.log(k);
    return s;
  }
  return n * Math.log(n) - n + 0.5 * Math.log(2 * Math.PI * n) + 1 / (12 * n) - 1 / (360 * n ** 3) + 1 / (1260 * n ** 5);
}

/**
 * Poisson weights Pₙ = e^{−λ}λⁿ/n! for n = 0…nmax with λ = |α|². Evaluated at the mode with ln n! and propagated by
 * the recurrence Pₙ₊₁ = Pₙ·λ/(n+1) up and down (relative error ~n·1e-16, no cancellation, valid for λ ≫ 745).
 */
export function coherentWeights(lambda: number, nmax: number): Float64Array {
  const o = new Float64Array(nmax + 1);
  if (lambda === 0) {
    o[0] = 1;
    return o;
  }
  const m = Math.min(Math.floor(lambda), nmax);
  o[m] = Math.exp(-lambda + m * Math.log(lambda) - lnFactorial(m));
  for (let n = m; n < nmax; n++) o[n + 1] = (o[n]! * lambda) / (n + 1);
  for (let n = m; n > 0; n--) o[n - 1] = (o[n]! * n) / lambda;
  return o;
}
/** cₙ = e^{−|α|²/2} αⁿ/√n! for α = |α|e^{iφ}, n = 0…nmax, as split arrays */
export function coherentAmplitudes(modulus: number, phase: number, nmax: number): { re: Float64Array; im: Float64Array } {
  const w = coherentWeights(modulus * modulus, nmax);
  const re = new Float64Array(nmax + 1);
  const im = new Float64Array(nmax + 1);
  for (let n = 0; n <= nmax; n++) {
    const r = Math.sqrt(w[n]!);
    re[n] = r * Math.cos(n * phase);
    im[n] = r * Math.sin(n * phase);
  }
  return { re, im };
}
/** ⟨ξ⟩(t) = √2|α|cos(t − φ) */
export function coherentPosition(modulus: number, phase: number, t: number): number {
  return Math.SQRT2 * modulus * Math.cos(t - phase);
}
/** ⟨p⟩(t) = −√2|α|sin(t − φ) */
export function coherentMomentum(modulus: number, phase: number, t: number): number {
  return -Math.SQRT2 * modulus * Math.sin(t - phase);
}
/** closed form ψ_α(ξ, t) on the points xis (see the module header), as split arrays */
export function coherentWavefunction(
  modulus: number,
  phase: number,
  t: number,
  xis: ArrayLike<number>,
): { re: Float64Array; im: Float64Array } {
  const xc = coherentPosition(modulus, phase, t);
  const pc = coherentMomentum(modulus, phase, t);
  const a = Math.pow(Math.PI, -0.25);
  const re = new Float64Array(xis.length);
  const im = new Float64Array(xis.length);
  for (let i = 0; i < xis.length; i++) {
    const x = xis[i]!;
    const env = a * Math.exp(-((x - xc) ** 2) / 2);
    const ph = pc * x - (xc * pc) / 2 - t / 2;
    re[i] = env * Math.cos(ph);
    im[i] = env * Math.sin(ph);
  }
  return { re, im };
}
/** the same state as Σ cₙ e^{−i(n+½)t} ψₙ(ξ), truncated at nmax (the number-basis picture) */
export function coherentExpansion(
  modulus: number,
  phase: number,
  t: number,
  xis: ArrayLike<number>,
  nmax: number,
): { re: Float64Array; im: Float64Array } {
  const c = coherentAmplitudes(modulus, phase, nmax);
  const re = new Float64Array(xis.length);
  const im = new Float64Array(xis.length);
  for (let i = 0; i < xis.length; i++) {
    const psi = hermiteFunctions(nmax, xis[i]!);
    let sr = 0;
    let si = 0;
    for (let n = 0; n <= nmax; n++) {
      const ph = -(n + 0.5) * t;
      const er = Math.cos(ph);
      const ei = Math.sin(ph);
      sr += psi[n]! * (c.re[n]! * er - c.im[n]! * ei);
      si += psi[n]! * (c.re[n]! * ei + c.im[n]! * er);
    }
    re[i] = sr;
    im[i] = si;
  }
  return { re, im };
}
