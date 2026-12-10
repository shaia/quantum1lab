/**
 * Known results: closed-form transmission, resonances, Bohr–Sommerfeld, Airy-zero spectra, spin algebra,
 * Hermite orthonormality and coherent states, CODATA consistency. Each test names its tolerance.
 */

import { describe, expect, it } from 'vitest';
import { relativeError } from '~/math/analysis';
import {
  A0_SI,
  ALPHA_FS,
  C_SI,
  E_SI,
  EPS0_SI,
  HBAR2_OVER_2ME_EV_NM2,
  HBAR_C_EV_NM,
  HBAR_SI,
  HC_EV_NM,
  H_SI,
  KB_EV_PER_K,
  KB_SI,
  ME_C2_EV,
  ME_SI,
  RYDBERG_EV,
} from '~/physics/constants';
import {
  anticommutator,
  blochAngles,
  blochVector,
  commutator,
  densityFromBloch,
  densityMatrix,
  expectation,
  fromRows,
  identity,
  kron,
  kronVec,
  mul,
  partialTrace,
  scaleMatrix,
  sigmaAlong,
  sigmaX,
  sigmaY,
  sigmaZ,
  singletState,
  spinState,
  sub,
  trace,
  traceExpectation,
  uncertainty,
  type CMatrix,
} from '~/physics/linalg';
import {
  deltaProfile,
  doubleDeltaProfile,
  findResonances,
  probabilityCurrent,
  rectProfile,
  RT,
  scatteringWavefunction,
  stepProfile,
} from '~/physics/scatter';
import {
  bohrSommerfeldEnergies,
  halfPeriod,
  phaseIntegral,
  phaseSpaceOrbit,
  tunnelingExponent,
  turningPoints,
  wkbTransmission,
  wkbWavefunction,
} from '~/physics/wkb';
import { makeGrid, solve } from '~/physics/grid1d';
import {
  classicalDensity,
  coherentAmplitudes,
  coherentExpansion,
  coherentMomentum,
  coherentPosition,
  coherentWavefunction,
  coherentWeights,
  hermiteFunction,
  hermiteFunctions,
  momentumFunction,
} from '~/physics/oscillator';
import { continuousFourier } from '~/physics/fft';
import { gaussianPacket, makePeriodicGrid } from '~/physics/packet';

const maxAbs = (m: CMatrix): number => {
  let e = 0;
  for (let k = 0; k < m.re.length; k++) e = Math.max(e, Math.hypot(m.re[k]!, m.im[k]!));
  return e;
};

describe('scattering results', () => {
  it('rectangular barrier: T = [1 + V₀² sinh²(κa)/(4E(V₀−E))]⁻¹ below and [1 + V₀² sin²(qa)/(4E(E−V₀))]⁻¹ above, to 1e-12', () => {
    const V0 = 5;
    const w = 0.9;
    let worst = 0;
    for (let i = 1; i <= 60; i++) {
      const E = 0.17 * i;
      if (Math.abs(E - V0) < 1e-6) continue;
      const exact =
        E < V0
          ? 1 / (1 + (V0 * V0 * Math.sinh(Math.sqrt(2 * (V0 - E)) * w) ** 2) / (4 * E * (V0 - E)))
          : 1 / (1 + (V0 * V0 * Math.sin(Math.sqrt(2 * (E - V0)) * w) ** 2) / (4 * E * (E - V0)));
      worst = Math.max(worst, relativeError(RT(rectProfile(V0, w), E).T, exact));
    }
    expect(worst).toBeLessThan(1e-12);
  });
  it('step: R = ((k₁ − k₂)/(k₁ + k₂))² and T = 4k₁k₂/(k₁ + k₂)², to 1e-13', () => {
    let worst = 0;
    for (const [V0, E] of [[2, 3], [2, 2.01], [-1, 0.5], [5, 40]] as const) {
      const k1 = Math.sqrt(2 * E);
      const k2 = Math.sqrt(2 * (E - V0));
      const { R, T } = RT(stepProfile(V0), E);
      worst = Math.max(worst, Math.abs(R - ((k1 - k2) / (k1 + k2)) ** 2), Math.abs(T - (4 * k1 * k2) / (k1 + k2) ** 2));
    }
    expect(worst).toBeLessThan(1e-13);
  });
  it('δ potential: T = 1/(1 + g²/(2E)) = 1/(1 + mα²/2ħ²E) for g = ±α, to 1e-13', () => {
    let worst = 0;
    for (const g of [0.7, -0.7, 2.5]) {
      for (const E of [0.01, 0.3, 1, 7, 100]) {
        worst = Math.max(worst, relativeError(RT(deltaProfile(g), E).T, 1 / (1 + (g * g) / (2 * E))));
      }
    }
    expect(worst).toBeLessThan(1e-13);
  });
  it('Ramsauer–Townsend: a square well of width 2a is perfectly transparent when 2qa = nπ (T = 1 to 1e-12)', () => {
    const V0 = 5;
    const a = 0.8;
    let worst = 0;
    let used = 0;
    for (const n of [2, 3, 4, 7]) {
      const q = (n * Math.PI) / (2 * a);
      const E = (q * q) / 2 - V0;
      if (E <= 0) continue;
      used++;
      worst = Math.max(worst, Math.abs(RT(rectProfile(-V0, 2 * a), E).T - 1));
    }
    expect(used).toBe(4);
    expect(worst).toBeLessThan(1e-12);
  });
  it('findResonances locates every T = 1 peak of that well at E = n²π²/(8a²) − V₀ in (1, 60) to 1e-6 (flat maximum: golden section resolves it to ~√ε)', () => {
    const V0 = 5;
    const a = 0.8;
    const found = findResonances(rectProfile(-V0, 2 * a), 1, 60, 1500);
    const want: number[] = [];
    for (let n = 1; n <= 9; n++) {
      const E = (n * n * Math.PI * Math.PI) / (8 * a * a) - V0;
      if (E > 1 && E < 60) want.push(E);
    }
    const got = found.filter((f) => f.T > 1 - 1e-6).map((f) => f.E);
    expect(got.length).toBe(want.length);
    expect(Math.max(...want.map((E, i) => Math.abs(got[i]! - E) / E))).toBeLessThan(1e-6);
    expect(found.every((f) => Number.isNaN(f.fwhm) || f.fwhm > 0)).toBe(true);
  });
  it('a double δ barrier has transmission peaks that reach T = 1 (to 1e-6) wherever the scan resolves them', () => {
    const found = findResonances(doubleDeltaProfile(6, 2), 0.2, 30, 3000);
    const strong = found.filter((f) => f.T > 0.5);
    expect(strong.length).toBeGreaterThan(2);
    expect(Math.min(...strong.map((f) => f.T))).toBeGreaterThan(1 - 1e-6);
  });
  it('the scattering wave function carries the constant current j = k·T on the whole line: spread < 2e-3 relative', () => {
    const p = rectProfile(5, 0.9);
    const E = 3;
    const n = 4001;
    const dx = 12 / (n - 1);
    const xs = new Float64Array(n);
    for (let i = 0; i < n; i++) xs[i] = -6 + i * dx;
    const w = scatteringWavefunction(p, E, xs);
    const j = probabilityCurrent(w.re, w.im, dx);
    const { T } = RT(p, E);
    const k = Math.sqrt(2 * E);
    let worst = 0;
    for (let i = 5; i < n - 5; i++) {
      if (Math.abs(xs[i]!) < 3 * dx || Math.abs(xs[i]! - 0.9) < 3 * dx) continue;
      worst = Math.max(worst, Math.abs(j[i]! - k * T) / (k * T));
    }
    expect(worst).toBeLessThan(2e-3);
  });
  it('the wave function is continuous at the interfaces and |ψ|² on the left stays within (1 ± √R)²', () => {
    const p = rectProfile(5, 0.9);
    const E = 3;
    const e = 1e-9;
    const a = scatteringWavefunction(p, E, [-e, e, 0.9 - e, 0.9 + e]);
    const rr = RT(p, E);
    const cont = Math.max(
      Math.abs(a.re[0]! - a.re[1]!),
      Math.abs(a.im[0]! - a.im[1]!),
      Math.abs(a.re[2]! - a.re[3]!),
      Math.abs(a.im[2]! - a.im[3]!),
    );
    const xs: number[] = [];
    for (let x = -6; x < -0.01; x += 0.013) xs.push(x);
    const left = scatteringWavefunction(p, E, xs);
    let lo = Infinity;
    let hi = 0;
    xs.forEach((_, i) => {
      const m2 = left.re[i]! ** 2 + left.im[i]! ** 2;
      lo = Math.min(lo, m2);
      hi = Math.max(hi, m2);
    });
    expect(cont).toBeLessThan(1e-7);
    expect(hi).toBeLessThanOrEqual((1 + Math.sqrt(rr.R)) ** 2 + 1e-12);
    expect(lo).toBeGreaterThanOrEqual((1 - Math.sqrt(rr.R)) ** 2 - 1e-12);
  });
});

describe('Bohr–Sommerfeld and WKB', () => {
  const osc = (x: number) => 0.5 * x * x;
  it('Bohr–Sommerfeld (γ = ½) is exact for the oscillator: Eₙ = n + ½ to 1e-9 for n = 0…9', () => {
    const E = bohrSommerfeldEnergies(osc, { xmin: -12, xmax: 12, rule: 'soft-soft' }, 10, 0.01, 12);
    let worst = 0;
    E.forEach((e, n) => (worst = Math.max(worst, relativeError(e, n + 0.5))));
    expect(worst).toBeLessThan(1e-9);
  });
  it('the phase integral ∫p dx = πE for the oscillator, and the classical half-period is π (to 1e-10)', () => {
    const E = 3.7;
    const [a, b] = turningPoints(osc, E, -10, 10);
    expect(relativeError(phaseIntegral(osc, E, a!, b!), Math.PI * E)).toBeLessThan(1e-10);
    expect(relativeError(halfPeriod(osc, E, a!, b!), Math.PI)).toBeLessThan(1e-10);
  });
  it('the infinite well with two hard walls (γ = 1) gives exactly n²π²/(2L²), n ≥ 1 (1e-9)', () => {
    const E = bohrSommerfeldEnergies(() => 0, { xmin: 0, xmax: 2, rule: 'hard-hard' }, 4, 0.01, 100);
    const worst = Math.max(...E.map((e, n) => relativeError(e, ((n + 1) * Math.PI) ** 2 / (2 * 4))));
    expect(worst).toBeLessThan(1e-9);
  });
  it('V = F|x| (F = 1): WKB levels match the Airy zeros (odd: Ai, even: Ai′) × (F²/2)^{1/3}: n = 0 within 10 %, n ≥ 1 within 1 %', () => {
    const F = 1;
    const unit = Math.cbrt((F * F) / 2);
    const zeros = [1.01879, 2.33811, 3.2482, 4.08795, 4.8201, 5.52056];
    const E = bohrSommerfeldEnergies((x) => F * Math.abs(x), { xmin: -30, xmax: 30, rule: 'soft-soft' }, 6, 0.1, 20);
    const rel = E.map((e, n) => relativeError(e, zeros[n]! * unit));
    expect(rel[0]!).toBeLessThan(0.1);
    expect(Math.max(...rel.slice(1))).toBeLessThan(0.01);
  });
  it('the exact grid levels of V = |x| are (F²/2)^{1/3} × (1.01879, 2.33811, 3.2482, 4.08795, 4.8201, 5.52056) to 1e-4', () => {
    const unit = Math.cbrt(0.5);
    const zeros = [1.01879, 2.33811, 3.2482, 4.08795, 4.8201, 5.52056];
    const sol = solve(makeGrid(-14, 14, 2800), (x) => Math.abs(x), 6);
    const worst = Math.max(...zeros.map((z, n) => relativeError(sol.energies[n]!, z * unit)));
    expect(worst).toBeLessThan(1e-4);
  });
  it('the half-line V = Fx with a hard wall (γ = ¾) gives [3π(4n+3)/8]^{2/3}(F²/2)^{1/3} (1e-8), within 1.2 % of the Ai zeros', () => {
    const E = bohrSommerfeldEnergies((x) => x, { xmin: 0, xmax: 40, rule: 'soft-hard' }, 4, 0.1, 20);
    const zeros = [2.33811, 4.08795, 5.52056, 6.78671];
    const worst = Math.max(...E.map((e, n) => relativeError(e, zeros[n]! * Math.cbrt(0.5))));
    const asym = Math.max(...E.map((e, n) => relativeError(e, Math.cbrt(0.5) * Math.pow((3 * Math.PI * (4 * n + 3)) / 8, 2 / 3))));
    expect(asym).toBeLessThan(1e-8);
    expect(worst).toBeLessThan(0.012);
  });
  it('tunnelling exponent through the inverted parabola V = V₀ − x²/2 is π(V₀ − E) (1e-9) and T ≈ e^{−2π(V₀−E)}', () => {
    const V0 = 3;
    const E = 1.2;
    const V = (x: number) => V0 - 0.5 * x * x;
    const a = Math.sqrt(2 * (V0 - E));
    expect(relativeError(tunnelingExponent(V, E, -a, a), Math.PI * (V0 - E))).toBeLessThan(1e-9);
    expect(relativeError(wkbTransmission(V, E, -a, a), Math.exp(-2 * Math.PI * (V0 - E)))).toBeLessThan(1e-8);
  });
  it('for a thick rectangular barrier ln T_exact = ln T_WKB + ln(16E(V₀−E)/V₀²) to 1e-6 (κa = 8.5)', () => {
    const V0 = 5;
    const E = 1;
    const w = 3;
    const exact = RT(rectProfile(V0, w), E).T;
    const approx = wkbTransmission(() => V0, E, 0, w);
    expect(Math.abs(Math.log(exact) - (Math.log(approx) + Math.log((16 * E * (V0 - E)) / (V0 * V0))))).toBeLessThan(1e-6);
  });
  it('the WKB wave function of the oscillator n = 10 matches ψ₁₀ away from the turning points (|x| ≤ 0.8A) to 2e-2 absolute', () => {
    const n = 10;
    const E = n + 0.5;
    const A = Math.sqrt(2 * E);
    const xs: number[] = [];
    for (let x = -0.8 * A; x <= 0.8 * A; x += 0.05) xs.push(x);
    const w = wkbWavefunction(osc, E, -A, A, xs);
    let worst = 0;
    xs.forEach((x, i) => (worst = Math.max(worst, Math.abs(w[i]! - hermiteFunction(n, x)))));
    expect(worst).toBeLessThan(2e-2);
  });
  it('the phase-space orbit of the oscillator is the circle ξ² + p² = 2E, closed, to 1e-12', () => {
    const E = 2.5;
    const A = Math.sqrt(2 * E);
    const o = phaseSpaceOrbit(osc, E, -A, A, 200);
    let worst = 0;
    for (let i = 0; i < 200; i++) worst = Math.max(worst, Math.abs(o.x[i]! ** 2 + o.p[i]! ** 2 - 2 * E));
    expect(worst).toBeLessThan(1e-12);
    expect(Math.hypot(o.x[0]! - o.x[199]!, o.p[0]! - o.p[199]!)).toBeLessThan(1e-12);
  });
});

describe('spin-½ algebra', () => {
  it('Pauli matrices: [σ_x, σ_y] = 2iσ_z, {σ_x, σ_y} = 0, σ_y² = 1 (exact)', () => {
    const c = commutator(sigmaX(), sigmaY());
    const twoIz = scaleMatrix(sigmaZ(), { re: 0, im: 2 });
    expect(maxAbs(sub(c, twoIz))).toBe(0);
    expect(maxAbs(anticommutator(sigmaX(), sigmaY()))).toBe(0);
    expect(maxAbs(sub(mul(sigmaY(), sigmaY()), identity(2)))).toBe(0);
  });
  it('the singlet’s reduced states are ½·1 for both subsystems (partial trace, exact to 1e-15), and the singlet has zero total spin', () => {
    const rho = densityMatrix(singletState());
    const half = scaleMatrix(identity(2), { re: 0.5, im: 0 });
    expect(maxAbs(sub(partialTrace(rho, 2, 2, 'B'), half))).toBeLessThan(1e-15);
    expect(maxAbs(sub(partialTrace(rho, 2, 2, 'A'), half))).toBeLessThan(1e-15);
    const s = singletState();
    let worst = 0;
    for (const p of [sigmaX(), sigmaY(), sigmaZ()]) {
      const tot = fromTwo(p);
      worst = Math.max(worst, Math.abs(expectation(tot, s).re), maxAbs(sub(mul(tot, tot), mul(tot, tot))));
      // (σ₁ + σ₂)|singlet⟩ = 0
      const w = mulVec(tot, s);
      worst = Math.max(worst, Math.hypot(...Array.from(w.re), ...Array.from(w.im)));
    }
    expect(worst).toBeLessThan(1e-15);
  });
  it('a product state’s partial traces are the factors’ density matrices; purity is 1 for a factor and ½ for the singlet’s half', () => {
    const up = spinState(0, 0);
    const plus = spinState(Math.PI / 2, 0);
    const prod = densityMatrix(kronVec(up, plus));
    const ra = partialTrace(prod, 2, 2, 'B');
    const rb = partialTrace(prod, 2, 2, 'A');
    expect(maxAbs(sub(ra, densityMatrix(up)))).toBeLessThan(1e-15);
    expect(maxAbs(sub(rb, densityMatrix(plus)))).toBeLessThan(1e-15);
    expect(trace(mul(ra, ra)).re).toBeCloseTo(1, 14);
    const rs = partialTrace(densityMatrix(singletState()), 2, 2, 'B');
    expect(trace(mul(rs, rs)).re).toBeCloseTo(0.5, 14);
  });
  it('spin states along (θ, φ) are +1 eigenvectors of σ·n̂ and their Bloch vector is n̂ (to 1e-14)', () => {
    let worst = 0;
    for (const [th, ph] of [[0, 0], [0.4, 1.1], [Math.PI / 2, 2.5], [2.2, -1.3], [Math.PI, 0]] as const) {
      const psi = spinState(th, ph);
      worst = Math.max(worst, Math.abs(expectation(sigmaAlong(th, ph), psi).re - 1));
      const b = blochVector(densityMatrix(psi));
      const n = [Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th)];
      worst = Math.max(worst, ...b.map((v, i) => Math.abs(v - n[i]!)));
    }
    expect(worst).toBeLessThan(1e-14);
  });
  it('a mixed state has Bloch length < 1; densityFromBloch and blochVector are inverse; blochAngles recovers (θ, φ)', () => {
    const v: [number, number, number] = [0.3, -0.4, 0.5];
    const rho = densityFromBloch(v);
    const b = blochVector(rho);
    const ang = blochAngles(b);
    expect(Math.max(...b.map((x, i) => Math.abs(x - v[i]!)))).toBeLessThan(1e-15);
    expect(relativeError(ang.r, Math.hypot(0.3, 0.4, 0.5))).toBeLessThan(1e-15);
    expect(ang.r).toBeLessThan(1);
    expect(traceExpectation(rho, identity(2))).toBeCloseTo(1, 15);
    const pure = blochAngles(blochVector(densityMatrix(spinState(1.1, -0.6))));
    expect(Math.abs(pure.theta - 1.1) + Math.abs(pure.phi + 0.6) + Math.abs(pure.r - 1)).toBeLessThan(1e-14);
  });
  it('singlet correlations: E(a, b) = −cos(a − b) in a plane and the CHSH sum is 2√2 (1e-14)', () => {
    const s = singletState();
    const E = (a: number, b: number) => expectation(kron(sigmaAlong(a, 0), sigmaAlong(b, 0)), s).re;
    const S = E(0, Math.PI / 4) - E(0, (3 * Math.PI) / 4) + E(Math.PI / 2, Math.PI / 4) + E(Math.PI / 2, (3 * Math.PI) / 4);
    expect(Math.abs(E(0.3, 1.9) + Math.cos(0.3 - 1.9))).toBeLessThan(1e-14);
    expect(Math.abs(Math.abs(S) - 2 * Math.SQRT2)).toBeLessThan(1e-14);
  });
  it('Robertson: ΔA ΔB ≥ ½|⟨[A, B]⟩| for 2000 random spin states and 3 operator pairs (slack ≥ −1e-12), with equality at |+z⟩ for (σ_x, σ_y)', () => {
    let s = 12345;
    const r = () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296;
    };
    const pairs: [CMatrix, CMatrix][] = [
      [sigmaX(), sigmaY()],
      [sigmaY(), sigmaZ()],
      [sigmaAlong(0.7, 0.3), sigmaAlong(1.9, -0.8)],
    ];
    const slack = (A: CMatrix, B: CMatrix, psi: ReturnType<typeof spinState>) => {
      const c = expectation(commutator(A, B), psi);
      return uncertainty(A, psi) * uncertainty(B, psi) - 0.5 * Math.hypot(c.re, c.im);
    };
    let minSlack = Infinity;
    for (let n = 0; n < 2000; n++) {
      const psi = spinState(Math.acos(1 - 2 * r()), 2 * Math.PI * r());
      for (const [A, B] of pairs) minSlack = Math.min(minSlack, slack(A, B, psi));
    }
    expect(minSlack).toBeGreaterThan(-1e-12);
    expect(Math.abs(slack(sigmaX(), sigmaY(), spinState(0, 0)))).toBeLessThan(1e-14);
  });
});

function fromTwo(p: CMatrix): CMatrix {
  const a = kron(p, identity(2));
  const b = kron(identity(2), p);
  return fromAdd(a, b);
}
function fromAdd(a: CMatrix, b: CMatrix): CMatrix {
  const o = fromRows(
    Array.from({ length: a.rows }, () => new Array<number>(a.cols).fill(0)),
    Array.from({ length: a.rows }, () => new Array<number>(a.cols).fill(0)),
  );
  for (let k = 0; k < a.re.length; k++) {
    o.re[k] = a.re[k]! + b.re[k]!;
    o.im[k] = a.im[k]! + b.im[k]!;
  }
  return o;
}
function mulVec(a: CMatrix, v: ReturnType<typeof spinState>) {
  const col = fromRows(
    Array.from(v.re, (x) => [x]),
    Array.from(v.im, (x) => [x]),
  );
  const w = mul(a, col);
  return { re: w.re, im: w.im };
}

describe('oscillator functions', () => {
  it('Hermite functions are orthonormal for n = 0…50: max |⟨ψₘ|ψₙ⟩ − δₘₙ| < 1e-10 on [−16, 16] (dx = 0.02)', () => {
    const nmax = 50;
    const dx = 0.02;
    const pts = Math.round(32 / dx) + 1;
    const rows: Float64Array[] = Array.from({ length: nmax + 1 }, () => new Float64Array(pts));
    for (let i = 0; i < pts; i++) {
      const f = hermiteFunctions(nmax, -16 + i * dx);
      for (let n = 0; n <= nmax; n++) rows[n]![i] = f[n]!;
    }
    let worst = 0;
    for (let m = 0; m <= nmax; m++) {
      for (let n = 0; n <= m; n++) {
        let s = 0;
        for (let i = 0; i < pts; i++) s += rows[m]![i]! * rows[n]![i]!;
        worst = Math.max(worst, Math.abs(s * dx - (m === n ? 1 : 0)));
      }
    }
    expect(worst).toBeLessThan(1e-10);
  });
  it('the recurrence is stable and finite up to n = 200: ∫ψ₂₀₀² = 1 to 1e-9, no NaN or Infinity', () => {
    const dx = 0.02;
    let s = 0;
    let finite = true;
    for (let x = -30; x <= 30; x += dx) {
      const v = hermiteFunction(200, x);
      if (!Number.isFinite(v)) finite = false;
      s += v * v * dx;
    }
    expect(finite).toBe(true);
    expect(Math.abs(s - 1)).toBeLessThan(1e-9);
  });
  it('ψₙ matches closed forms ψ₀, ψ₁ = √2 ξ ψ₀, ψ₂ = (2ξ² − 1)ψ₀/√2 at ξ = 0.8 (1e-14) and has parity (−1)ⁿ', () => {
    const x = 0.8;
    const p0 = Math.pow(Math.PI, -0.25) * Math.exp((-x * x) / 2);
    const f = hermiteFunctions(5, x);
    const g = hermiteFunctions(5, -x);
    expect(Math.abs(f[0]! - p0) + Math.abs(f[1]! - Math.SQRT2 * x * p0) + Math.abs(f[2]! - ((2 * x * x - 1) * p0) / Math.SQRT2)).toBeLessThan(1e-14);
    expect(f.every((v, n) => Math.abs(g[n]! - (n % 2 === 0 ? v : -v)) < 1e-15)).toBe(true);
  });
  it('the momentum function is the Fourier transform of ψₙ: φₙ(p) = (−i)ⁿψₙ(p) to 1e-9 for n = 0…5 (FFT of a sampled ψₙ)', () => {
    const grid = makePeriodicGrid(-20, 20, 1024);
    let worst = 0;
    for (let n = 0; n <= 5; n++) {
      const re = new Float64Array(grid.n);
      const im = new Float64Array(grid.n);
      for (let j = 0; j < grid.n; j++) re[j] = hermiteFunction(n, grid.x[j]!);
      const sp = continuousFourier(re, im, grid.dx, grid.xmin);
      for (let i = 0; i < grid.n; i += 7) {
        if (Math.abs(sp.k[i]!) > 7) continue;
        const want = momentumFunction(n, sp.k[i]!);
        worst = Math.max(worst, Math.abs(sp.re[i]! - want.re), Math.abs(sp.im[i]! - want.im));
      }
    }
    expect(worst).toBeLessThan(1e-9);
  });
  it('the Fourier transform of the Gaussian packet has modulus (2σ²/π)^{1/4}e^{−σ²(k−p₀)²} to 1e-9', () => {
    const grid = makePeriodicGrid(-40, 40, 1024);
    const sigma = 1.1;
    const p0 = 1.3;
    const psi = gaussianPacket(grid, { x0: 0, p0, sigma });
    const sp = continuousFourier(psi.re, psi.im, grid.dx, grid.xmin);
    let worst = 0;
    for (let i = 0; i < grid.n; i++) {
      const k = sp.k[i]!;
      const want = Math.pow((2 * sigma * sigma) / Math.PI, 0.25) * Math.exp(-sigma * sigma * (k - p0) ** 2);
      worst = Math.max(worst, Math.abs(Math.hypot(sp.re[i]!, sp.im[i]!) - want));
    }
    expect(worst).toBeLessThan(1e-9);
  });
  it('the classical density integrates to 1 (1e-9) and equals the window average of |ψ₄₀|² within 5 % (correspondence)', () => {
    const E = 40.5;
    const A = Math.sqrt(2 * E);
    let s = 0;
    const N = 20000;
    for (let i = 0; i < N; i++) {
      const th = -Math.PI / 2 + ((i + 0.5) * Math.PI) / N;
      s += classicalDensity(A * Math.sin(th), E) * A * Math.cos(th) * (Math.PI / N);
    }
    expect(Math.abs(s - 1)).toBeLessThan(1e-9);
    let avg = 0;
    let cl = 0;
    let cnt = 0;
    for (let x = 1; x <= 5; x += 0.001) {
      avg += hermiteFunction(40, x) ** 2;
      cl += classicalDensity(x, E);
      cnt++;
    }
    expect(relativeError(avg / cnt, cl / cnt)).toBeLessThan(0.05);
  });
});

describe('coherent states', () => {
  it('Poisson weights sum to 1 with mean λ and variance λ (all to 1e-12), for λ = 0.5, 4, 50, 900', () => {
    let worst = 0;
    for (const lam of [0.5, 4, 50, 900]) {
      const w = coherentWeights(lam, Math.ceil(lam + 12 * Math.sqrt(lam) + 40));
      let s = 0;
      let m = 0;
      let v = 0;
      w.forEach((p, n) => {
        s += p;
        m += n * p;
        v += (n - lam) ** 2 * p;
      });
      worst = Math.max(worst, Math.abs(s - 1), Math.abs(m - lam) / lam, Math.abs(v - lam) / lam);
    }
    expect(worst).toBeLessThan(1e-12);
  });
  it('the closed-form ψ_α(ξ, t) equals Σ cₙ e^{−i(n+½)t} ψₙ(ξ) to 1e-12 (|α| = 2.2, φ = 0.7, t = 0, 1.3, 4)', () => {
    const xs: number[] = [];
    for (let x = -9; x <= 9; x += 0.3) xs.push(x);
    let worst = 0;
    for (const t of [0, 1.3, 4]) {
      const a = coherentWavefunction(2.2, 0.7, t, xs);
      const b = coherentExpansion(2.2, 0.7, t, xs, 60);
      xs.forEach((_, i) => (worst = Math.max(worst, Math.abs(a.re[i]! - b.re[i]!), Math.abs(a.im[i]! - b.im[i]!))));
    }
    expect(worst).toBeLessThan(1e-12);
  });
  it('⟨ξ⟩(t) = √2|α|cos(t − φ) and ⟨p⟩(t) = −√2|α|sin(t − φ) are the moments of |ψ_α|² and of its Fourier transform (1e-8)', () => {
    const grid = makePeriodicGrid(-20, 20, 1024);
    let worst = 0;
    for (const t of [0, 0.9, 2.5, 5]) {
      const w = coherentWavefunction(2.2, 0.7, t, grid.x);
      let nrm = 0;
      let mx = 0;
      let mp = 0;
      for (let j = 0; j < grid.n; j++) {
        const d = w.re[j]! ** 2 + w.im[j]! ** 2;
        nrm += d * grid.dx;
        mx += d * grid.x[j]! * grid.dx;
      }
      const sp = continuousFourier(w.re, w.im, grid.dx, grid.xmin);
      const dk = sp.k[1]! - sp.k[0]!;
      for (let i = 0; i < grid.n; i++) mp += (sp.re[i]! ** 2 + sp.im[i]! ** 2) * sp.k[i]! * dk;
      worst = Math.max(
        worst,
        Math.abs(nrm - 1),
        Math.abs(mx - coherentPosition(2.2, 0.7, t)),
        Math.abs(mp - coherentMomentum(2.2, 0.7, t)),
      );
    }
    expect(worst).toBeLessThan(1e-8);
  });
  it('coherent amplitudes are eigenvectors of â: √(n+1) c_{n+1} = α cₙ to 1e-14', () => {
    const c = coherentAmplitudes(1.7, 0.4, 30);
    let worst = 0;
    for (let n = 0; n < 30; n++) {
      const lhsRe = c.re[n + 1]! * Math.sqrt(n + 1);
      const lhsIm = c.im[n + 1]! * Math.sqrt(n + 1);
      const rhsRe = 1.7 * (Math.cos(0.4) * c.re[n]! - Math.sin(0.4) * c.im[n]!);
      const rhsIm = 1.7 * (Math.cos(0.4) * c.im[n]! + Math.sin(0.4) * c.re[n]!);
      worst = Math.max(worst, Math.abs(lhsRe - rhsRe), Math.abs(lhsIm - rhsIm));
    }
    expect(worst).toBeLessThan(1e-14);
  });
});

describe('constants (CODATA 2018)', () => {
  it('ħc, hc, m_ec², the Rydberg energy, a₀, k_B and ħ²/2m_e agree with the SI constants to 1e-8', () => {
    const hbarC = (HBAR_SI * C_SI) / E_SI / 1e-9;
    const hc = (H_SI * C_SI) / E_SI / 1e-9;
    const mc2 = (ME_SI * C_SI * C_SI) / E_SI;
    const ry = (mc2 * ALPHA_FS * ALPHA_FS) / 2;
    const worst = Math.max(
      relativeError(HBAR_C_EV_NM, hbarC),
      relativeError(HC_EV_NM, hc),
      relativeError(ME_C2_EV, mc2),
      relativeError(RYDBERG_EV, ry),
      relativeError(HBAR2_OVER_2ME_EV_NM2, (HBAR_SI * HBAR_SI) / (2 * ME_SI) / E_SI / 1e-18),
      relativeError(KB_EV_PER_K, KB_SI / E_SI),
      relativeError(A0_SI, (4 * Math.PI * EPS0_SI * HBAR_SI * HBAR_SI) / (ME_SI * E_SI * E_SI)),
    );
    expect(worst).toBeLessThan(1e-8);
    expect(HBAR2_OVER_2ME_EV_NM2).toBeCloseTo(0.0380998, 6);
  });
});
