import { describe, expect, it } from 'vitest';
import {
  Z0Gate,
  clampHighlight,
  curves,
  normState,
  piLabel,
  residual,
  solve,
  taskHolds,
  thresholdPassed,
  thresholds,
  V0Of,
  z0Of,
} from '~/sims/graphicalquantization-model';
import { boundStateCount, finiteWellStates, infiniteWellEnergy } from '~/physics/wells';

const zs = Array.from({ length: 300 }, (_, i) => 0.05 * (i + 1));

describe('roots of the graphical solution', () => {
  it('every root satisfies its equation (ξ tan ξ = η even, −ξ cot ξ = η odd) to 1e-10', () => {
    for (const z0 of [0.3, 1, 1.6, 3.7, 7.77, 12.3, 15]) {
      for (const r of solve(z0).roots) {
        expect(Math.abs(residual(r)), `z0=${z0} n=${r.n}`).toBeLessThan(1e-10);
        expect(r.xi ** 2 + r.eta ** 2).toBeCloseTo(z0 * z0, 10);
        if (Math.abs(Math.cos(r.xi)) > 0.3 && r.parity === 'even') expect(Math.abs(r.xi * Math.tan(r.xi) - r.eta)).toBeLessThan(1e-9);
        if (Math.abs(Math.sin(r.xi)) > 0.3 && r.parity === 'odd') expect(Math.abs(-r.xi / Math.tan(r.xi) - r.eta)).toBeLessThan(1e-9);
      }
    }
  });

  it('the number of roots is ⌈2z₀/π⌉ for z₀ in (0, 15], also a hair either side of each threshold', () => {
    for (const z0 of zs) {
      expect(solve(z0).roots.length, `z0=${z0}`).toBe(Math.ceil((2 * z0) / Math.PI - 1e-12));
      expect(solve(z0).count).toBe(boundStateCount(z0));
    }
    for (let n = 1; n <= 9; n++) {
      const t = (n * Math.PI) / 2;
      expect(solve(t - 1e-6).roots.length).toBe(n);
      expect(solve(t + 1e-6).roots.length).toBe(n + 1);
    }
  });

  it('parities alternate from the even ground state, and the roots are those of wells.ts', () => {
    const z0 = 9.1;
    const sol = solve(z0);
    expect(sol.roots.map((r) => r.parity)).toEqual(sol.roots.map((_, k) => (k % 2 === 0 ? 'even' : 'odd')));
    const ref = finiteWellStates(V0Of(z0, 1), 1);
    expect(sol.roots.map((r) => r.xi)).toEqual(ref.map((s) => s.xi));
    expect(sol.roots.map((r) => r.xi)).toEqual([...sol.roots.map((r) => r.xi)].sort((p, q) => p - q));
    // z₀ = a√(2V₀) round trip, and a changes nothing in the (ξ, η) plane
    expect(z0Of(V0Of(z0, 1.7), 1.7)).toBeCloseTo(z0, 12);
    expect(solve(z0, 2.5).roots.map((r) => r.xi)).toEqual(sol.roots.map((r) => r.xi));
  });

  it('E/V₀ = −(η/z₀)² lies in (−1, 0), rises with n, and agrees with wells.ts (E = −η²/2a²)', () => {
    const z0 = 6.2;
    const sol = solve(z0);
    sol.roots.forEach((r, k) => {
      expect(r.EoverV0).toBeLessThan(0);
      expect(r.EoverV0).toBeGreaterThan(-1);
      if (k > 0) expect(r.EoverV0).toBeGreaterThan(sol.roots[k - 1]!.EoverV0);
      expect(r.EoverV0).toBeCloseTo(r.state.E / V0Of(z0, 1), 10);
    });
  });

  it('a state is born at E ≈ 0 just above each threshold nπ/2, with ξ ≈ z₀', () => {
    for (let n = 1; n <= 6; n++) {
      const t = (n * Math.PI) / 2;
      const top = solve(t * 1.001).roots.at(-1)!;
      expect(top.n).toBe(n + 1);
      expect(top.xi).toBeCloseTo(t * 1.001, 2);
      expect(top.EoverV0).toBeGreaterThan(-0.01);
    }
  });

  it('as z₀ → ∞ the energies above the bottom approach the infinite well of width 2a', () => {
    const a = 1;
    const sol = solve(15 * 40, a);
    for (const r of sol.roots.slice(0, 5)) {
      expect(r.state.EAboveBottom / infiniteWellEnergy(r.n, 2 * a)).toBeCloseTo(1, 1);
      expect(r.xi / ((r.n * Math.PI) / 2)).toBeGreaterThan(0.99);
    }
    // closer for a deeper well
    const ratio = (z: number) => solve(z).roots[1]!.state.EAboveBottom / infiniteWellEnergy(2, 2);
    expect(Math.abs(ratio(600) - 1)).toBeLessThan(Math.abs(ratio(60) - 1));
  });

  it('`next` is N·π/2 for the N states present, and always at or above z₀', () => {
    for (const z0 of zs) {
      const s = solve(z0);
      expect(s.next).toBeCloseTo(s.count * (Math.PI / 2), 12);
      expect(s.next).toBeGreaterThanOrEqual(z0 - 1e-9);
    }
  });
});

describe('curves', () => {
  it('leave gaps (NaN) at the poles of tan and cot and never a finite jump across one', () => {
    const c = curves(9, 900);
    for (const arr of [c.even, c.odd]) {
      expect(arr.some((v) => Number.isNaN(v))).toBe(true);
      for (let i = 1; i < arr.length; i++) {
        if (Number.isFinite(arr[i]!) && Number.isFinite(arr[i - 1]!)) expect(Math.abs(arr[i]! - arr[i - 1]!)).toBeLessThan(3 * c.yMax);
      }
    }
    // the poles: tan at (k + ½)π, cot at kπ
    const nearPole = (xi: number, p: number) => Math.abs(xi - p) < 1e-3;
    c.xi.forEach((x, i) => {
      if (nearPole(x, Math.PI / 2)) expect(c.even[i]).toBeNaN();
      if (nearPole(x, Math.PI)) expect(c.odd[i]).toBeNaN();
    });
  });

  it('the circle is √(z₀² − ξ²) up to z₀ and absent beyond, and the window holds the circle', () => {
    const z0 = 5;
    const c = curves(z0);
    c.xi.forEach((x, i) => {
      if (x <= z0) expect(c.circle[i]).toBeCloseTo(Math.sqrt(z0 * z0 - x * x), 12);
      else expect(c.circle[i]).toBeNaN();
    });
    expect(c.xMax).toBeGreaterThan(z0);
    expect(c.yMax).toBeGreaterThan(z0);
  });

  it('the curves cross the circle at the roots', () => {
    const z0 = 7.3;
    const c = curves(z0, 4000);
    for (const r of solve(z0).roots) {
      const arr = r.parity === 'even' ? c.even : c.odd;
      let best = Infinity;
      c.xi.forEach((x, i) => {
        if (Math.abs(x - r.xi) < 0.01 && Number.isFinite(arr[i]!)) best = Math.min(best, Math.abs(arr[i]! - c.circle[i]!));
      });
      expect(best).toBeLessThan(0.05);
    }
  });
});

describe('thresholds, labels and clamping', () => {
  it('lists nπ/2 below the window and labels them', () => {
    expect(thresholds(5)).toEqual([Math.PI / 2, Math.PI, (3 * Math.PI) / 2]);
    expect([0, 1, 2, 3, 4, 5].map(piLabel)).toEqual(['0', 'π/2', 'π', '3π/2', '2π', '5π/2']);
  });

  it('state is clamped: z₀ in [0.2, 15], the highlight a root that exists', () => {
    expect(normState({ z0: 99, a: 1, show: 'both', highlight: 40 }).z0).toBe(15);
    expect(normState({ z0: 0, a: 1, show: 'both', highlight: -2 })).toMatchObject({ z0: 0.2, highlight: 0 });
    expect(normState({ z0: 3, a: 1, show: 'odd', highlight: 9 }).highlight).toBe(1);
    expect(clampHighlight(NaN, 3)).toBe(0);
  });
});

describe('tasks', () => {
  it('one-state: z₀ < π/2; three-states: exactly three; threshold: just above nπ/2 (within 1 %)', () => {
    expect(taskHolds('one-state', 1.5)).toBe(true);
    expect(taskHolds('one-state', 1.6)).toBe(false);
    expect(taskHolds('three-states', 4.0)).toBe(true);
    expect(taskHolds('three-states', 3.0)).toBe(false);
    expect(taskHolds('three-states', 5.0)).toBe(false);
    expect(taskHolds('threshold', 1.58)).toBe(true);
    expect(taskHolds('threshold', 1.55)).toBe(false);
    expect(taskHolds('threshold', 1.7)).toBe(false);
    expect(thresholdPassed(Math.PI * 1.003)).toBeCloseTo(Math.PI, 12);
    expect(thresholdPassed(1.2)).toBeNull();
    expect(taskHolds('nonsense', 4)).toBe(false);
  });

  it('the gate: nothing ticks before the learner moves z₀, nor in the value the last step set', () => {
    const g = new Z0Gate();
    expect(g.allows(1.2)).toBe(false);
    g.learner(1.2, 1.2);
    expect(g.allows(1.2)).toBe(false);
    g.learner(4, 1.3);
    expect(g.allows(1.3)).toBe(true);
    g.step(1.3);
    expect(g.allows(1.3)).toBe(false);
    g.learner(1.3, 1.4);
    expect(g.allows(1.4)).toBe(true);
    expect(g.allows(1.3)).toBe(false);
    g.reset();
    expect(g.allows(1.4)).toBe(false);
  });
});
