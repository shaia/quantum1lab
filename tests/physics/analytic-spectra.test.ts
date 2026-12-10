/**
 * Analytic spectra: the grid (finite-difference) and Numerov solvers reproduce the textbook levels, the finite-well
 * roots satisfy their transcendental equations, and the δ wells have their closed-form energies.
 * Units ħ = m = 1 throughout. Each test computes the worst case in plain code and asserts once.
 */

import { describe, expect, it } from 'vitest';
import { makeGrid, solve, overlap } from '~/physics/grid1d';
import { eigenEnergies, eigenEnergy, eigenEnergyByTail, eigenstate, shoot } from '~/physics/numerov';
import {
  boundStateCount,
  deltaWellEnergy,
  deltaWellPsi,
  doubleDeltaPsi,
  doubleDeltaStates,
  finiteWellPsi,
  finiteWellStates,
  infiniteWellEnergy,
  infiniteWellMomentumPsi,
  infiniteWellPsi,
  wellStrength,
} from '~/physics/wells';
import { relativeError } from '~/math/analysis';

const worstRel = (got: ArrayLike<number>, want: number[]): number => {
  let w = 0;
  for (let i = 0; i < want.length; i++) w = Math.max(w, relativeError(got[i]!, want[i]!));
  return w;
};

describe('infinite well and oscillator from the finite-difference grid', () => {
  it('the lowest 5 levels of the infinite well on [0, 1] match n²π²/2 to 1e-4 (800 nodes)', () => {
    const sol = solve(makeGrid(0, 1, 800), () => 0, 5);
    expect(worstRel(sol.energies, [1, 2, 3, 4, 5].map((n) => infiniteWellEnergy(n, 1)))).toBeLessThan(1e-4);
  });
  it('the lowest 8 oscillator levels match n + 1/2 to 1e-4 (2000 nodes on [−8, 8])', () => {
    const sol = solve(makeGrid(-8, 8, 2000), (x) => 0.5 * x * x, 8);
    expect(worstRel(sol.energies, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5])).toBeLessThan(1e-4);
  });
  it('grid states are normalised, orthogonal, with k nodes and a positive first lobe', () => {
    const grid = makeGrid(-8, 8, 800);
    const sol = solve(grid, (x) => 0.5 * x * x, 5);
    let worst = 0;
    for (let a = 0; a < 5; a++) {
      for (let b = 0; b <= a; b++) worst = Math.max(worst, Math.abs(overlap(sol.states[a]!, sol.states[b]!, grid.dx) - (a === b ? 1 : 0)));
    }
    let nodesOk = true;
    let firstOk = true;
    sol.states.forEach((s, k) => {
      let c = 0;
      let prev = 0;
      let first = 0;
      for (const v of s) {
        if (Math.abs(v) < 1e-9) continue;
        const sg = Math.sign(v);
        if (first === 0) first = sg;
        if (prev !== 0 && sg !== prev) c++;
        prev = sg;
      }
      if (c !== k) nodesOk = false;
      if (first !== 1) firstOk = false;
    });
    expect(worst).toBeLessThan(1e-9);
    expect(nodesOk).toBe(true);
    expect(firstOk).toBe(true);
  });
  it('the infinite-well grid ground state matches √2 sin(πx) to 1e-3 pointwise', () => {
    const grid = makeGrid(0, 1, 400);
    const sol = solve(grid, () => 0, 1);
    let w = 0;
    for (let i = 0; i < grid.n; i++) w = Math.max(w, Math.abs(sol.states[0]![i]! - infiniteWellPsi(1, grid.x[i]!, 1)));
    expect(w).toBeLessThan(1e-3);
  });
});

describe('infinite well and oscillator from Numerov shooting', () => {
  it('node-count bisection gives the infinite-well levels on [0, 1] to 1e-7 (400 intervals)', () => {
    const d = { xmin: 0, xmax: 1, n: 400 };
    const E = eigenEnergies(() => 0, 5, d, 1, 200);
    expect(worstRel(E, [1, 2, 3, 4, 5].map((n) => infiniteWellEnergy(n, 1)))).toBeLessThan(1e-7);
  });
  it('node-count bisection gives the oscillator levels to 1e-7 (1600 intervals on [−8, 8])', () => {
    const d = { xmin: -8, xmax: 8, n: 1600 };
    const E = eigenEnergies((x) => 0.5 * x * x, 6, d, 0.1, 8);
    expect(worstRel(E, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5])).toBeLessThan(1e-7);
  });
  it('the tail sign of the shot flips across each level and bisection on it finds the ground state', () => {
    const V = (x: number) => 0.5 * x * x;
    const d = { xmin: -8, xmax: 8, n: 1600 };
    const signs = [0.3, 0.7, 1.8, 3.0].map((E) => shoot(V, E, d).endSign);
    expect(signs).toEqual([signs[0], -signs[0]!, signs[0], -signs[0]!]);
    expect(relativeError(eigenEnergyByTail(V, d, 0.3, 0.7), 0.5)).toBeLessThan(1e-7);
  });
  it('shoot reports k nodes below the (k+1)-th level', () => {
    const V = (x: number) => 0.5 * x * x;
    const d = { xmin: -8, xmax: 8, n: 800 };
    expect([0.4, 0.6, 1.6, 2.6, 3.6].map((E) => shoot(V, E, d).nodes)).toEqual([0, 1, 2, 3, 4]);
  });
  it('the matched eigenstate at n = 3 is normalised, has 3 nodes and matches the grid solver', () => {
    const V = (x: number) => 0.5 * x * x;
    const d = { xmin: -8, xmax: 8, n: 1600 };
    const E = eigenEnergy(V, 3, d, 0.1, 8);
    const st = eigenstate(V, E, d);
    const h = 16 / 1600;
    let s = 0;
    for (const v of st.psi) s += v * v * h;
    // first lobe positive, so the state is −ψ₃ of the physicists' convention (ψ₃ → −∞ as x → −∞)
    const i1 = Math.round((1 + 8) / h);
    const psi3 = (x: number) => (Math.pow(Math.PI, -0.25) / Math.sqrt(48)) * (8 * x ** 3 - 12 * x) * Math.exp(-x * x / 2);
    expect(st.nodes).toBe(3);
    expect(Math.abs(s - 1)).toBeLessThan(1e-12);
    expect(Math.abs(st.psi[i1]! + psi3(1))).toBeLessThan(1e-6);
  });
});

describe('finite well roots', () => {
  const cases: [number, number][] = [
    [0.5, 1],
    [2, 1],
    [5, 1],
    [12.5, 1],
    [50, 1],
    [200, 0.7],
    [1e-3, 1],
  ];
  it('every root satisfies ξ tan ξ = η (even) or −ξ cot ξ = η (odd) and ξ² + η² = z₀² to 1e-12', () => {
    let worst = 0;
    for (const [V0, a] of cases) {
      const z0 = wellStrength(V0, a);
      for (const s of finiteWellStates(V0, a)) {
        const lhs = s.parity === 'even' ? s.xi * Math.sin(s.xi) : s.xi * Math.cos(s.xi);
        const rhs = s.parity === 'even' ? s.eta * Math.cos(s.xi) : -s.eta * Math.sin(s.xi);
        worst = Math.max(worst, Math.abs(lhs - rhs) / z0, Math.abs(s.xi ** 2 + s.eta ** 2 - z0 ** 2) / z0 ** 2);
      }
    }
    expect(worst).toBeLessThan(1e-12);
  });
  it('the number of bound states is ⌈2z₀/π⌉, including z₀ just either side of a multiple of π/2', () => {
    const zs = [0.01, 1, Math.PI / 2 - 1e-6, Math.PI / 2 + 1e-6, 3, Math.PI - 1e-6, Math.PI + 1e-6, 7.3, 10, 31.4, 100.2];
    const bad = zs.filter((z0) => finiteWellStates((z0 * z0) / 2, 1).length !== Math.ceil((2 * z0) / Math.PI));
    expect(bad).toEqual([]);
    expect(boundStateCount(10)).toBe(7);
  });
  it('levels alternate even/odd from the ground state, lie in (−V₀, 0) and rise monotonically', () => {
    const st = finiteWellStates(30, 1);
    const alt = st.every((s, i) => s.parity === (i % 2 === 0 ? 'even' : 'odd'));
    const mono = st.every((s, i) => i === 0 || s.E > st[i - 1]!.E);
    const inside = st.every((s) => s.E > -30 && s.E < 0);
    expect([alt, mono, inside]).toEqual([true, true, true]);
  });
  it('the finite-well energies agree with the grid solver to 1e-3·V₀ and the states are normalised', () => {
    const V0 = 10;
    const a = 1;
    const grid = makeGrid(-12, 12, 1200);
    const sol = solve(grid, (x) => (Math.abs(x) < a ? -V0 : 0), 6);
    const st = finiteWellStates(V0, a);
    let worst = 0;
    for (let i = 0; i < st.length; i++) worst = Math.max(worst, Math.abs(sol.energies[i]! - st[i]!.E) / V0);
    let normErr = 0;
    for (const s of st) {
      let n = 0;
      for (let i = 0; i < grid.n; i++) n += finiteWellPsi(s, a, grid.x[i]!) ** 2 * grid.dx;
      normErr = Math.max(normErr, Math.abs(n - 1));
    }
    expect(sol.energies[st.length]).toBeGreaterThan(-1e-3); // grid finds no further bound level
    expect(worst).toBeLessThan(1e-3);
    expect(normErr).toBeLessThan(1e-6);
  });
  it('the infinite-well limit: levels approach π²n²/(8a²) − V₀ as V₀ → ∞', () => {
    const V0 = 1e7;
    const st = finiteWellStates(V0, 1);
    const E1 = st[0]!.EAboveBottom;
    expect(relativeError(E1, infiniteWellEnergy(1, 2))).toBeLessThan(1e-3);
  });
  it('the infinite-well momentum amplitude is normalised: ∫|φ|²dp = 1 to 1e-3', () => {
    let s = 0;
    const dp = 0.05;
    for (let p = -400; p <= 400; p += dp) {
      const f = infiniteWellMomentumPsi(2, p + 1e-7, 1.5);
      s += (f.re * f.re + f.im * f.im) * dp;
    }
    expect(Math.abs(s - 1)).toBeLessThan(1e-3);
  });
});

describe('δ wells', () => {
  it('the single δ well has E = −α²/2 and ψ = √α e^{−α|x|} is normalised', () => {
    expect(deltaWellEnergy(1.7)).toBeCloseTo(-1.445, 12);
    let n = 0;
    const dx = 0.001;
    for (let x = -20; x <= 20; x += dx) n += deltaWellPsi(1.7, x) ** 2 * dx;
    expect(Math.abs(n - 1)).toBeLessThan(1e-3);
  });
  it('the grid with one node of weight −α/dx at x = 0 gives −α²/2 to 1e-3 for α = 1', () => {
    const grid = makeGrid(-15, 15, 1501);
    const dx = grid.dx;
    const sol = solve(grid, (x) => (Math.abs(x) < dx / 2 ? -1 / dx : 0), 1);
    expect(relativeError(sol.energies[0]!, deltaWellEnergy(1))).toBeLessThan(1e-3);
  });
  it('double δ: roots satisfy κ = α(1 ± e^{−κd}); the odd state exists exactly when αd > 1', () => {
    let worst = 0;
    for (const [alpha, d] of [[1, 0.5], [1, 3], [2, 0.6], [0.5, 4], [1, 1.0001]] as const) {
      for (const s of doubleDeltaStates(alpha, d)) {
        const sign = s.parity === 'even' ? 1 : -1;
        worst = Math.max(worst, Math.abs(s.kappa - alpha * (1 + sign * Math.exp(-s.kappa * d))));
      }
    }
    expect(worst).toBeLessThan(1e-12);
    expect(doubleDeltaStates(1, 0.99).length).toBe(1);
    expect(doubleDeltaStates(1, 1.01).length).toBe(2);
  });
  it('double δ limits: d → 0 gives E → −2α² and d → ∞ gives both levels → −α²/2', () => {
    expect(relativeError(doubleDeltaStates(1, 1e-6)[0]!.E, -2)).toBeLessThan(1e-5);
    const far = doubleDeltaStates(1, 40);
    expect(Math.max(...far.map((s) => Math.abs(s.E + 0.5)))).toBeLessThan(1e-9);
  });
  it('double δ states are normalised and satisfy the jump condition ψ\'(+) − ψ\'(−) = −2αψ at x = d/2', () => {
    const alpha = 1.3;
    const d = 2.2;
    let worstNorm = 0;
    let worstJump = 0;
    for (const s of doubleDeltaStates(alpha, d)) {
      let n = 0;
      const dx = 0.002;
      for (let x = -25; x <= 25; x += dx) n += doubleDeltaPsi(s, d, x) ** 2 * dx;
      worstNorm = Math.max(worstNorm, Math.abs(n - 1));
      const e = 1e-6;
      const b = d / 2;
      const dp = (doubleDeltaPsi(s, d, b + 2 * e) - doubleDeltaPsi(s, d, b + e)) / e;
      const dm = (doubleDeltaPsi(s, d, b - e) - doubleDeltaPsi(s, d, b - 2 * e)) / e;
      worstJump = Math.max(worstJump, Math.abs(dp - dm + 2 * alpha * doubleDeltaPsi(s, d, b)));
    }
    expect(worstNorm).toBeLessThan(1e-4);
    expect(worstJump).toBeLessThan(1e-3);
  });
});
