import { describe, expect, it } from 'vitest';
import {
  clampC,
  effectivePsi,
  inner,
  isOrthonormal,
  normOf,
  normalise,
  primedBasis,
  primedComponents,
  readouts,
  setPsiComponent,
  sumSq,
  taskDone,
  type Ket,
  type KetState,
} from '~/sims/ketplane-model';

const base: KetState = {
  mode: 'state',
  psi: [[0.6, 0.2], [-0.3, 0.7]],
  phi: [[0.5, -0.4], [0.2, 0.1]],
  beta: 0.7,
  gamma: 1.1,
  alpha: 0,
  delta: 0,
};

describe('the inner product and the Cauchy–Schwarz bound', () => {
  it('⟨φ|ψ⟩ = Σ φᵢ*ψᵢ and ⟨ψ|φ⟩ is its conjugate', () => {
    const a = inner(base.phi, base.psi);
    const b = inner(base.psi, base.phi);
    expect(a.re).toBeCloseTo(0.5 * 0.6 + -0.4 * 0.2 + 0.2 * -0.3 + 0.1 * 0.7, 12);
    expect(a.im).toBeCloseTo(0.5 * 0.2 - -0.4 * 0.6 + 0.2 * 0.7 - 0.1 * -0.3, 12);
    expect(b.re).toBeCloseTo(a.re, 12);
    expect(b.im).toBeCloseTo(-a.im, 12);
  });
  it('|⟨φ|ψ⟩| ≤ ‖φ‖‖ψ‖ over a sweep of states, with equality for parallel kets', () => {
    for (let i = 0; i < 200; i++) {
      const t = i * 0.37;
      const s: KetState = {
        ...base,
        psi: [[Math.cos(t), Math.sin(2 * t)], [Math.sin(3 * t) * 0.5, Math.cos(5 * t) * 0.4]],
        phi: [[Math.sin(t * 1.3) * 0.7, Math.cos(t) * 0.2], [Math.cos(t * 0.7) * 0.6, Math.sin(t * 2.1) * 0.3]],
      };
      const r = readouts(s);
      expect(r.ipAbs).toBeLessThanOrEqual(r.csBound + 1e-12);
    }
    const par: KetState = { ...base, phi: [[0.3, 0.1], [-0.15, 0.35]], psi: [[0.6, 0.2], [-0.3, 0.7]] };
    const r = readouts(par);
    expect(r.ipAbs).toBeCloseTo(r.csBound, 12);
  });
  it('normalise gives unit norm to both kets and leaves a zero ket alone', () => {
    const n = normalise(base);
    expect(normOf(n.psi)).toBeCloseTo(1, 12);
    expect(normOf(n.phi)).toBeCloseTo(1, 12);
    const z = normalise({ ...base, psi: [[0, 0], [0, 0]] });
    expect(normOf(z.psi)).toBe(0);
  });
  it('clampC keeps a component inside the dial', () => {
    const c = clampC([3, 4]);
    expect(Math.hypot(c[0], c[1])).toBeCloseTo(1, 12);
    expect(clampC([0.3, 0.2])).toEqual([0.3, 0.2]);
  });
});

describe('the global phase leaves |⟨φ|ψ⟩| unchanged and the relative phase does not', () => {
  it('multiplying ψ by e^{iα} rotates ⟨φ|ψ⟩ and keeps its modulus, for every α', () => {
    const r0 = readouts(base);
    for (let k = -180; k <= 180; k += 15) {
      const a = (k * Math.PI) / 180;
      const r = readouts({ ...base, alpha: a });
      expect(r.ipAbs).toBeCloseTo(r0.ipAbs, 12);
      expect(r.normPsi).toBeCloseTo(r0.normPsi, 12);
      // the complex value turns by e^{iα}
      expect(r.ipRe).toBeCloseTo(r0.ipRe * Math.cos(a) - r0.ipIm * Math.sin(a), 12);
      expect(r.ipIm).toBeCloseTo(r0.ipRe * Math.sin(a) + r0.ipIm * Math.cos(a), 12);
    }
  });
  it('a phase on the second component of ψ alone changes |⟨φ|ψ⟩|', () => {
    const r0 = readouts(base);
    const r = readouts({ ...base, delta: 1.2 });
    expect(Math.abs(r.ipAbs - r0.ipAbs)).toBeGreaterThan(0.05);
    expect(r.normPsi).toBeCloseTo(r0.normPsi, 12);
  });
  it('a drag on a dial lands on the drawn component whatever the sliders say', () => {
    const s: KetState = { ...base, alpha: 0.9, delta: -0.4 };
    const moved = setPsiComponent(s, 1, [0.25, -0.5]);
    const eff = effectivePsi(moved);
    expect(eff[1][0]).toBeCloseTo(0.25, 12);
    expect(eff[1][1]).toBeCloseTo(-0.5, 12);
    expect(eff[0]).toEqual(effectivePsi(s)[0]);
  });
});

describe('the primed basis', () => {
  const angles: [number, number][] = [[0, 0], [0.7, 1.1], [Math.PI / 4, Math.PI / 2], [1.4, -2.5], [Math.PI / 2, 3]];
  it('is orthonormal for every β, γ', () => {
    for (const [b, g] of angles) expect(isOrthonormal(primedBasis(b, g))).toBe(true);
    for (let i = 0; i < 100; i++) expect(isOrthonormal(primedBasis(i * 0.13, i * 0.71 - 3))).toBe(true);
  });
  it('β = 0 is the old basis and β = π/2, γ = 0 swaps it with a sign', () => {
    const [a, b] = primedBasis(0, 0);
    expect(a[0][0]).toBeCloseTo(1, 12);
    expect(b[1][0]).toBeCloseTo(1, 12);
    const [c, d] = primedBasis(Math.PI / 2, 0);
    expect(c[1][0]).toBeCloseTo(1, 12);
    expect(d[0][0]).toBeCloseTo(-1, 12);
  });
  it('Σ|c|² is the same in both bases, and the components rebuild ψ', () => {
    for (const [b, g] of angles) {
      const s: KetState = { ...base, mode: 'basis', beta: b, gamma: g, alpha: 0.4, delta: 0.3 };
      const r = readouts(s);
      expect(r.sumSqPrimed).toBeCloseTo(r.sumSq, 12);
      expect(r.sumSq).toBeCloseTo(sumSq(effectivePsi(s)), 12);
      // ψ = Σ cᵢ′ |i′⟩
      const [b1, b2] = primedBasis(b, g);
      for (const j of [0, 1] as const) {
        const re = r.primed[0][0] * b1[j][0] - r.primed[0][1] * b1[j][1] + r.primed[1][0] * b2[j][0] - r.primed[1][1] * b2[j][1];
        const im = r.primed[0][0] * b1[j][1] + r.primed[0][1] * b1[j][0] + r.primed[1][0] * b2[j][1] + r.primed[1][1] * b2[j][0];
        expect(re).toBeCloseTo(r.psi[j][0], 12);
        expect(im).toBeCloseTo(r.psi[j][1], 12);
      }
      expect(r.orthoCheck).toBeLessThan(1e-12);
    }
  });
  it('a ket along |1′⟩ has a zero second component there', () => {
    const [b1] = primedBasis(0.7, 1.1);
    const p = primedComponents(b1 as Ket, 0.7, 1.1);
    expect(Math.hypot(p[0][0] - 1, p[0][1])).toBeLessThan(1e-12);
    expect(Math.hypot(p[1][0], p[1][1])).toBeLessThan(1e-12);
  });
});

describe('tasks', () => {
  const ctx = { alphaAnchor: 0 };
  it('orthogonal needs two real kets with ⟨φ|ψ⟩ ≈ 0, not a zero ket', () => {
    const s: KetState = { ...base, psi: [[1, 0], [0, 0]], phi: [[0, 0], [1, 0]] };
    expect(taskDone('orthogonal', s, ctx)).toBe(true);
    expect(taskDone('orthogonal', { ...s, phi: [[0, 0], [0, 0]] }, ctx)).toBe(false);
    expect(taskDone('orthogonal', base, ctx)).toBe(false);
  });
  it('cs-equality holds for parallel kets only', () => {
    const par: KetState = { ...base, phi: [[0.3, 0.1], [-0.15, 0.35]] };
    expect(taskDone('cs-equality', par, ctx)).toBe(true);
    expect(taskDone('cs-equality', base, ctx)).toBe(false);
  });
  it('phase-invariant ticks once α has moved by more than 90° from its anchor', () => {
    expect(taskDone('phase-invariant', { ...base, alpha: 1.0 }, ctx)).toBe(false);
    expect(taskDone('phase-invariant', { ...base, alpha: 1.7 }, ctx)).toBe(true);
    expect(taskDone('phase-invariant', { ...base, alpha: -2 }, ctx)).toBe(true);
  });
  it('basis-zero needs a zero primed component of a non-zero ψ', () => {
    const [b1] = primedBasis(0.7, 1.1);
    const s: KetState = { ...base, mode: 'basis', psi: b1, beta: 0.7, gamma: 1.1 };
    expect(taskDone('basis-zero', s, ctx)).toBe(true);
    expect(taskDone('basis-zero', { ...s, beta: 0.2 }, ctx)).toBe(false);
  });
});
