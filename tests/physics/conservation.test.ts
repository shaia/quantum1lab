/**
 * Conservation laws of the split-operator packet evolution (ħ = m = 1): norm, free spreading, momentum, Ehrenfest.
 * Each test steps in plain code, records the worst deviation and asserts once.
 */

import { describe, expect, it } from 'vitest';
import {
  createPropagator,
  energy,
  expectFunction,
  freeWidth,
  gaussianPacket,
  makePeriodicGrid,
  moments,
  norm,
  momentumDensity,
} from '~/physics/packet';
import { fft, ifft } from '~/physics/fft';
import { relativeError } from '~/math/analysis';

describe('norm conservation', () => {
  it('the split-operator norm stays within 1e-10 of 1 over 2000 steps in a harmonic potential (N = 512)', () => {
    const grid = makePeriodicGrid(-20, 20, 512);
    const psi = gaussianPacket(grid, { x0: 3, p0: 1, sigma: 0.8 });
    const prop = createPropagator(grid, (x) => 0.5 * x * x, 0.005);
    let worst = Math.abs(norm(grid, psi) - 1);
    for (let s = 0; s < 2000; s++) {
      prop.step(psi);
      if (s % 50 === 49) worst = Math.max(worst, Math.abs(norm(grid, psi) - 1));
    }
    expect(worst).toBeLessThan(1e-10);
  });
  it('the norm is also conserved through a barrier collision (N = 1024, 1500 steps)', () => {
    const grid = makePeriodicGrid(-60, 60, 1024);
    const psi = gaussianPacket(grid, { x0: -20, p0: 2, sigma: 2 });
    const prop = createPropagator(grid, (x) => (Math.abs(x) < 1 ? 3 : 0), 0.02);
    prop.evolve(psi, 1500);
    expect(Math.abs(norm(grid, psi) - 1)).toBeLessThan(1e-10);
  });
  it('FFT then inverse FFT returns the input to 1e-14 and the forward transform obeys Parseval', () => {
    const n = 256;
    const re = new Float64Array(n);
    const im = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      re[i] = Math.sin(0.3 * i) + 0.1 * Math.cos(2.7 * i);
      im[i] = Math.cos(0.11 * i * i / n);
    }
    const r0 = Float64Array.from(re);
    const i0 = Float64Array.from(im);
    let e0 = 0;
    for (let i = 0; i < n; i++) e0 += re[i]! ** 2 + im[i]! ** 2;
    fft(re, im);
    let e1 = 0;
    for (let i = 0; i < n; i++) e1 += re[i]! ** 2 + im[i]! ** 2;
    ifft(re, im);
    let worst = 0;
    for (let i = 0; i < n; i++) worst = Math.max(worst, Math.abs(re[i]! - r0[i]!), Math.abs(im[i]! - i0[i]!));
    expect(worst).toBeLessThan(1e-14);
    expect(relativeError(e1 / n, e0)).toBeLessThan(1e-14);
  });
  it('an absorbing boundary removes a packet that leaves the grid (norm < 1e-3 afterwards) and never adds norm', () => {
    const grid = makePeriodicGrid(-50, 50, 512);
    const psi = gaussianPacket(grid, { x0: 0, p0: 3, sigma: 1.5 });
    const prop = createPropagator(grid, () => 0, 0.02, { absorber: { width: 12, strength: 4 } });
    let prev = norm(grid, psi);
    let monotone = true;
    for (let s = 0; s < 1200; s++) {
      prop.step(psi);
      const n = norm(grid, psi);
      if (n > prev + 1e-12) monotone = false;
      prev = n;
    }
    expect(monotone).toBe(true);
    expect(prev).toBeLessThan(1e-3);
  });
});

describe('free evolution', () => {
  const grid = makePeriodicGrid(-120, 120, 1024);
  it('the width follows σ√(1 + (t/τ)²), τ = 2σ², to 1e-8 relative at t = 0…12 (1200 steps)', () => {
    const sigma = 1.2;
    const psi = gaussianPacket(grid, { x0: 0, p0: 0, sigma });
    const prop = createPropagator(grid, () => 0, 0.01);
    let worst = 0;
    for (let s = 1; s <= 1200; s++) {
      prop.step(psi);
      if (s % 100 === 0) worst = Math.max(worst, relativeError(moments(grid, psi).dx, freeWidth(sigma, s * 0.01)));
    }
    expect(worst).toBeLessThan(1e-8);
  });
  it('⟨p⟩ and Δp are constant and ⟨x⟩ = x₀ + p₀t for a free packet', () => {
    const p0 = 1.5;
    const psi = gaussianPacket(grid, { x0: -30, p0, sigma: 1 });
    const prop = createPropagator(grid, () => 0, 0.02);
    const m0 = moments(grid, psi);
    let worstP = 0;
    let worstDp = 0;
    let worstX = 0;
    for (let s = 1; s <= 1000; s++) {
      prop.step(psi);
      if (s % 50 === 0) {
        const m = moments(grid, psi);
        worstP = Math.max(worstP, Math.abs(m.p - p0));
        worstDp = Math.max(worstDp, Math.abs(m.dp - m0.dp));
        worstX = Math.max(worstX, Math.abs(m.x - (-30 + p0 * s * 0.02)));
      }
    }
    expect(worstP).toBeLessThan(1e-10);
    expect(worstDp).toBeLessThan(1e-10);
    expect(worstX).toBeLessThan(1e-8);
  });
  it('the initial Gaussian saturates the uncertainty relation: Δx Δp = 1/2, with Δx = σ and Δp = 1/(2σ)', () => {
    const m = moments(grid, gaussianPacket(grid, { x0: 5, p0: 2, sigma: 0.9 }));
    expect([relativeError(m.dx, 0.9), relativeError(m.dp, 1 / 1.8), relativeError(m.dx * m.dp, 0.5)].every((e) => e < 1e-9)).toBe(true);
    expect(Math.abs(m.x - 5)).toBeLessThan(1e-9);
    expect(Math.abs(m.p - 2)).toBeLessThan(1e-9);
  });
  it('the momentum density is a Gaussian of mean p₀ and variance 1/(4σ²) with unit integral', () => {
    const psi = gaussianPacket(grid, { x0: 0, p0: 2, sigma: 0.9 });
    const { k, rho } = momentumDensity(grid, psi);
    const dk = k[1]! - k[0]!;
    let s = 0;
    let mean = 0;
    let m2 = 0;
    for (let i = 0; i < k.length; i++) {
      s += rho[i]! * dk;
      mean += k[i]! * rho[i]! * dk;
      m2 += k[i]! ** 2 * rho[i]! * dk;
    }
    expect(Math.abs(s - 1)).toBeLessThan(1e-10);
    expect(Math.abs(mean - 2)).toBeLessThan(1e-9);
    expect(relativeError(Math.sqrt(m2 - mean * mean), 1 / 1.8)).toBeLessThan(1e-9);
  });
});

describe('Ehrenfest theorem and energy', () => {
  it('in V = x²/2 the packet centre follows x₀cos t and ⟨p⟩ = −x₀sin t to 2e-3 (t = 0…5, dt = 0.005)', () => {
    const grid = makePeriodicGrid(-20, 20, 512);
    const x0 = 4;
    const psi = gaussianPacket(grid, { x0, p0: 0, sigma: 1.3 });
    const prop = createPropagator(grid, (x) => 0.5 * x * x, 0.005);
    let worst = 0;
    for (let s = 1; s <= 1000; s++) {
      prop.step(psi);
      if (s % 25 === 0) {
        const t = s * 0.005;
        const m = moments(grid, psi);
        worst = Math.max(worst, Math.abs(m.x - x0 * Math.cos(t)), Math.abs(m.p + x0 * Math.sin(t)));
      }
    }
    expect(worst).toBeLessThan(2e-3);
  });
  it('d⟨p⟩/dt = ⟨−V′⟩ in an anharmonic potential: the finite difference of ⟨p⟩ matches the force average to 1e-3', () => {
    const grid = makePeriodicGrid(-20, 20, 512);
    const V = (x: number) => 0.5 * x * x + 0.1 * x ** 4 * 0.1;
    const F = (x: number) => -(x + 0.04 * x ** 3);
    const psi = gaussianPacket(grid, { x0: 2, p0: 0, sigma: 0.7 });
    const dt = 0.002;
    const prop = createPropagator(grid, V, dt);
    let worst = 0;
    for (let s = 0; s < 400; s++) {
      const p0 = moments(grid, psi).p;
      const f0 = expectFunction(grid, psi, F);
      prop.step(psi);
      const p1 = moments(grid, psi).p;
      const f1 = expectFunction(grid, psi, F);
      worst = Math.max(worst, Math.abs((p1 - p0) / dt - 0.5 * (f0 + f1)));
    }
    expect(worst).toBeLessThan(1e-3);
  });
  it('the energy ⟨H⟩ is conserved to 1e-3 relative over 2000 steps in a double well', () => {
    const grid = makePeriodicGrid(-15, 15, 512);
    const V = (x: number) => 0.05 * (x * x - 16) ** 2 / 16;
    const psi = gaussianPacket(grid, { x0: -3, p0: 0.5, sigma: 1 });
    const prop = createPropagator(grid, V, 0.005);
    const e0 = energy(grid, psi, V);
    let worst = 0;
    for (let s = 1; s <= 2000; s++) {
      prop.step(psi);
      if (s % 100 === 0) worst = Math.max(worst, relativeError(energy(grid, psi, V), e0));
    }
    expect(worst).toBeLessThan(1e-3);
  });
});
