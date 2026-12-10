/**
 * Unitarity and flux conservation: exp(−iHt) is unitary, R + T = 1 for every scatterer, det M = 1 for the transfer
 * matrices. Worst cases are computed in plain code and asserted once.
 */

import { describe, expect, it } from 'vitest';
import {
  adjoint,
  eigHermitian,
  fromRows,
  isHermitian,
  mul,
  sub,
  unitaryEvolution,
  unitarityError,
  zeros,
  type CMatrix,
} from '~/physics/linalg';
import {
  deltaProfile,
  doubleDeltaProfile,
  piecewiseProfile,
  rectProfile,
  RT,
  scatter,
  stepProfile,
  transferMatrix,
  transferPsi,
  type Profile,
} from '~/physics/scatter';

/** deterministic LCG in [0, 1) */
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}
function randomHermitian(n: number, r: () => number): CMatrix {
  const m = zeros(n);
  for (let i = 0; i < n; i++) {
    m.re[i * n + i] = 4 * r() - 2;
    for (let j = i + 1; j < n; j++) {
      const a = 4 * r() - 2;
      const b = 4 * r() - 2;
      m.re[i * n + j] = a;
      m.im[i * n + j] = b;
      m.re[j * n + i] = a;
      m.im[j * n + i] = -b;
    }
  }
  return m;
}
const maxAbs = (m: CMatrix): number => {
  let e = 0;
  for (let k = 0; k < m.re.length; k++) e = Math.max(e, Math.hypot(m.re[k]!, m.im[k]!));
  return e;
};

describe('exp(−iHt) is unitary', () => {
  it('U†U = 1 to 1e-13 for random Hermitian H of size 2, 3, 4 and 8 at t = 0.7 and t = 25', () => {
    const r = rng(7);
    let worst = 0;
    for (const n of [2, 3, 4, 8]) {
      const h = randomHermitian(n, r);
      for (const t of [0.7, 25]) worst = Math.max(worst, unitarityError(unitaryEvolution(h, t)));
    }
    expect(worst).toBeLessThan(1e-13);
  });
  it('U(t₁)U(t₂) = U(t₁ + t₂), U(0) = 1 and i dU/dt = HU (central difference, 1e-7)', () => {
    const r = rng(11);
    const h = randomHermitian(4, r);
    const u12 = mul(unitaryEvolution(h, 0.4), unitaryEvolution(h, 1.1));
    const u = unitaryEvolution(h, 1.5);
    const t = 0.9;
    const e = 1e-5;
    const dU = unitaryEvolution(h, t + e);
    const dUm = unitaryEvolution(h, t - e);
    let worstDiff = 0;
    const hu = mul(h, unitaryEvolution(h, t));
    for (let k = 0; k < 16; k++) {
      const ur = (dU.re[k]! - dUm.re[k]!) / (2 * e);
      const ui = (dU.im[k]! - dUm.im[k]!) / (2 * e);
      // i(ur + i ui) = −ui + i ur
      worstDiff = Math.max(worstDiff, Math.abs(-ui - hu.re[k]!), Math.abs(ur - hu.im[k]!));
    }
    expect(maxAbs(sub(u12, u))).toBeLessThan(1e-13);
    expect(unitarityError(unitaryEvolution(h, 0))).toBeLessThan(1e-15);
    expect(worstDiff).toBeLessThan(1e-7);
  });
  it('the Jacobi eigen-decomposition reconstructs H = V diag V† to 1e-13 with orthonormal V (sizes 3…8)', () => {
    const r = rng(3);
    let worst = 0;
    let sorted = true;
    for (const n of [3, 4, 5, 6, 7, 8]) {
      const h = randomHermitian(n, r);
      const { values, vectors } = eigHermitian(h);
      const d = zeros(n);
      for (let i = 0; i < n; i++) d.re[i * n + i] = values[i]!;
      worst = Math.max(worst, maxAbs(sub(mul(mul(vectors, d), adjoint(vectors)), h)), unitarityError(vectors));
      if (!values.every((v, i) => i === 0 || v >= values[i - 1]!)) sorted = false;
    }
    expect(worst).toBeLessThan(1e-13);
    expect(sorted).toBe(true);
  });
  it('the 2×2 closed form handles diagonal, degenerate, tiny and general Hermitian matrices (1e-14)', () => {
    const cases = [
      fromRows([[1, 0], [0, -1]]),
      fromRows([[2, 0], [0, 2]]),
      fromRows([[0, 0], [0, 3]]),
      fromRows([[0.3, 1.1], [1.1, -0.7]], [[0, 0.4], [-0.4, 0]]),
      fromRows([[1e-9, 1e-9], [1e-9, 1e-9]]),
    ];
    let worst = 0;
    let herm = true;
    for (const h of cases) {
      if (!isHermitian(h)) herm = false;
      const { values, vectors } = eigHermitian(h);
      const d = zeros(2);
      d.re[0] = values[0]!;
      d.re[3] = values[1]!;
      worst = Math.max(worst, maxAbs(sub(mul(mul(vectors, d), adjoint(vectors)), h)), unitarityError(vectors));
    }
    expect(herm).toBe(true);
    expect(worst).toBeLessThan(1e-14);
  });
});

const scatterers: [string, Profile][] = [
  ['step up', stepProfile(2)],
  ['step down', stepProfile(-1.5)],
  ['rectangular barrier', rectProfile(5, 0.8)],
  ['rectangular well', rectProfile(-5, 1.3)],
  ['δ barrier', deltaProfile(1.2)],
  ['δ well', deltaProfile(-0.9)],
  ['double δ barrier', doubleDeltaProfile(2, 1.5)],
  ['double δ well', doubleDeltaProfile(-2, 1.5)],
  ['staircase with δ', piecewiseProfile([-1, 0, 0.7, 2], [0, 1.3, -0.4, 2.2, 0.5], [0, 0.8, 0, -0.5])],
];

describe('R + T = 1 and det M = 1', () => {
  const energies: number[] = [];
  for (let i = 0; i < 200; i++) energies.push(2.6 + 0.07 * i * (1 + 0.01 * i));

  it('R + T = 1 to 1e-12 for steps, barriers, wells, δ and double δ over 200 energies', () => {
    let worst = 0;
    for (const [, p] of scatterers) {
      for (const E of energies) {
        const { R, T } = RT(p, E);
        worst = Math.max(worst, Math.abs(R + T - 1));
      }
    }
    expect(worst).toBeLessThan(1e-12);
  });
  it('R + T = 1 below the barrier top too (E from 0.05 to 4.95 over the rectangular barrier V₀ = 5)', () => {
    let worst = 0;
    for (let i = 1; i < 100; i++) {
      const { R, T } = RT(rectProfile(5, 0.8), 0.05 * i);
      worst = Math.max(worst, Math.abs(R + T - 1));
    }
    expect(worst).toBeLessThan(1e-12);
  });
  it('a step whose right side is closed (E < V) reflects totally: R = 1, T = 0, |r| = 1', () => {
    const s = scatter(stepProfile(2), 1);
    expect(s.T).toBe(0);
    expect(Math.abs(s.R - 1)).toBeLessThan(1e-14);
    expect(Math.abs(Math.hypot(s.rRe, s.rIm) - 1)).toBeLessThan(1e-14);
  });
  it('det of the (ψ, ψ′) transfer matrix is 1 and det of the flux-normalised amplitude matrix is 1 + 0i, to 1e-11', () => {
    let worstPsi = 0;
    let worstAmp = 0;
    for (const [, p] of scatterers) {
      for (const E of energies) {
        const P = transferPsi(p, E);
        worstPsi = Math.max(worstPsi, Math.abs(P[0] * P[3] - P[1] * P[2] - 1));
        const M = transferMatrix(p, E);
        const dr = M.re[0]! * M.re[3]! - M.im[0]! * M.im[3]! - (M.re[1]! * M.re[2]! - M.im[1]! * M.im[2]!);
        const di = M.re[0]! * M.im[3]! + M.im[0]! * M.re[3]! - (M.re[1]! * M.im[2]! + M.im[1]! * M.re[2]!);
        worstAmp = Math.max(worstAmp, Math.abs(dr - 1), Math.abs(di));
      }
    }
    expect(worstPsi).toBeLessThan(1e-11);
    expect(worstAmp).toBeLessThan(1e-11);
  });
  it('T from the amplitude matrix, 1/|M22|², equals T from the back-propagated solution (1e-11)', () => {
    let worst = 0;
    for (const [, p] of scatterers) {
      for (const E of energies.slice(0, 40)) {
        const M = transferMatrix(p, E);
        const T = 1 / (M.re[3]! ** 2 + M.im[3]! ** 2);
        worst = Math.max(worst, Math.abs(T - RT(p, E).T));
      }
    }
    expect(worst).toBeLessThan(1e-11);
  });
  it('the reflection amplitude from M, −M21/M22, equals r (1e-11)', () => {
    const p = piecewiseProfile([-1, 0, 0.7, 2], [0, 1.3, -0.4, 2.2, 0.5], [0, 0.8, 0, -0.5]);
    const E = 3.3;
    const M = transferMatrix(p, E);
    const d = M.re[3]! ** 2 + M.im[3]! ** 2;
    const rRe = -(M.re[2]! * M.re[3]! + M.im[2]! * M.im[3]!) / d;
    const rIm = -(M.im[2]! * M.re[3]! - M.re[2]! * M.im[3]!) / d;
    const s = scatter(p, E);
    expect(Math.hypot(rRe - s.rRe, rIm - s.rIm)).toBeLessThan(1e-11);
  });
});
