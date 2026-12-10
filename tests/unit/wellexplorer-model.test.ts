import { describe, expect, it } from 'vitest';
import {
  NX,
  buildWell,
  clampParams,
  components,
  defaultCoeffs,
  evolveStats,
  fieldAt,
  indexOf,
  levelInfo,
  periodOf,
  taskHolds,
  V0Of,
  z0Of,
  type PresetId,
  type TaskFacts,
  type WellParams,
} from '~/sims/wellexplorer-model';

const base: WellParams = { preset: 'infinite', L: 1, V0: 40, a: 1, alpha: 1, d: 2 };
const params = (preset: PresetId, extra: Partial<WellParams> = {}): WellParams => ({ ...base, preset, ...extra });
const PRESETS: PresetId[] = ['infinite', 'finite', 'delta', 'double-delta', 'oscillator'];

describe('levels and counts', () => {
  it('the finite well offers ⌈2z₀/π⌉ states; the default well (a = 1, V₀ = 40) has z₀ = √80 and 6 states', () => {
    const w = buildWell(params('finite'));
    expect(z0Of(40, 1)).toBeCloseTo(Math.sqrt(80), 12);
    expect(w.count).toBe(6);
    expect(w.total).toBe(6);
    expect(w.energies.every((e, k) => e < 0 && (k === 0 || e > w.energies[k - 1]!))).toBe(true);
    const counts = [0.6, 1.5, 1.6, 3.1, 3.2, 4.7, 4.8, 12].map((z) => buildWell(params('finite', { V0: V0Of(z, 1) })).count);
    expect(counts).toEqual([1, 1, 2, 2, 3, 3, 4, 8]);
  });

  it('infinite well Eₙ = n²π²/2L², oscillator Eₙ = n + ½, δ well −α²/2, and the numbering of the lowest level', () => {
    const inf = buildWell(params('infinite', { L: 2 }));
    expect(inf.nFirst).toBe(1);
    expect(inf.energies[2]).toBeCloseTo((9 * Math.PI ** 2) / 8, 12);
    const osc = buildWell(params('oscillator'));
    expect(osc.nFirst).toBe(0);
    expect(osc.energies).toEqual([0.5, 1.5, 2.5, 3.5, 4.5, 5.5]);
    expect(buildWell(params('delta', { alpha: 2 })).energies[0]).toBeCloseTo(-2, 12);
    expect(buildWell(params('infinite', { maxLevels: 3 })).count).toBe(3);
    expect(indexOf(inf, 99)).toBe(5);
    expect(indexOf(osc, 0)).toBe(0);
  });

  it('the double δ well has its odd state iff αd > 1', () => {
    expect(buildWell(params('double-delta', { alpha: 1, d: 0.8 })).count).toBe(1);
    expect(buildWell(params('double-delta', { alpha: 1, d: 1.2 })).count).toBe(2);
    expect(buildWell(params('double-delta', { alpha: 1, d: 1.2 })).energies[0]).toBeLessThan(buildWell(params('double-delta', { alpha: 1, d: 1.2 })).energies[1]!);
  });

  it('parameters are clamped, V₀ through z₀ in [0.5, 12]', () => {
    const c = clampParams(params('finite', { V0: 1e6, a: 1, L: 9, alpha: 0, d: 99 }));
    expect(z0Of(c.V0, c.a)).toBeCloseTo(12, 10);
    expect(c.L).toBe(2);
    expect(c.alpha).toBe(0.2);
    expect(c.d).toBe(6);
  });
});

describe('the drawn function', () => {
  it('nodes of the drawn ψ equal n − 1 (n = 0-based: n) for every preset and level; one pass over all', () => {
    const bad: string[] = [];
    for (const preset of PRESETS) {
      for (const extra of [{}, { V0: V0Of(3, 1) }, { V0: V0Of(11.5, 1.5), a: 1.5 }, { alpha: 3, d: 4 }]) {
        const w = buildWell(params(preset, extra));
        for (let i = 0; i < w.count; i++) {
          const n = i + w.nFirst;
          const nodes = levelInfo(w, i).nodes;
          if (nodes !== n - w.nFirst) bad.push(`${preset} ${JSON.stringify(extra)} n=${n}: ${nodes}`);
        }
      }
    }
    expect(bad).toEqual([]);
  });

  it('Pin: 1 in the infinite well, erf(1) for the oscillator ground state, 1 − e⁻² inside 1/α for δ', () => {
    const inf = levelInfo(buildWell(params('infinite')), 2);
    expect(inf.Pin).toBeCloseTo(1, 6);
    const osc = levelInfo(buildWell(params('oscillator')), 0);
    expect(osc.Pin).toBeCloseTo(0.8427007929, 6);
    expect(levelInfo(buildWell(params('delta')), 0).Pin).toBeCloseTo(1 - Math.exp(-2), 8);
  });

  it('finite well: Pin + Pout = 1, the top state leaks the most, and the decay length is 1/κ', () => {
    const w = buildWell(params('finite'));
    const lo = levelInfo(w, 0);
    const hi = levelInfo(w, w.count - 1);
    expect(lo.Pin + lo.Pout).toBeCloseTo(1, 12);
    expect(hi.Pout).toBeGreaterThan(lo.Pout);
    expect(hi.Pout).toBeGreaterThan(0.1);
    // a state that has just become bound (z₀ a little above 3π/2) is mostly outside the well
    const edge = buildWell(params('finite', { V0: V0Of(4.8, 1) }));
    expect(levelInfo(edge, edge.count - 1).Pout).toBeGreaterThan(0.2);
    expect(lo.decay).toBeCloseTo(1 / Math.sqrt(-2 * w.energies[0]!), 10);
  });

  it('the grid has at most 1024 points', () => {
    expect(NX).toBeLessThanOrEqual(1024);
  });
});

describe('evolution', () => {
  it('the norm stays 1 and ⟨H⟩ stays constant at several times, for every preset and a superposition of the two lowest levels', () => {
    let worst = 0;
    let worstH = 0;
    for (const preset of PRESETS) {
      const w = buildWell(params(preset));
      const comps = components(w, defaultCoeffs(w));
      const eh0 = evolveStats(w, comps, 0).eh;
      for (const t of [0, 0.3, 1, 2.7, 9]) {
        const s = evolveStats(w, comps, t);
        worst = Math.max(worst, Math.abs(s.norm - 1));
        worstH = Math.max(worstH, Math.abs(s.eh - eh0));
      }
    }
    expect(worst).toBeLessThan(2e-4);
    expect(worstH).toBe(0);
  });

  it('a complex superposition is normalised by the figure', () => {
    const w = buildWell(params('infinite'));
    const comps = components(w, [
      [1, 3, 0],
      [3, 0, 4],
    ]);
    expect(comps.reduce((s, c) => s + c.cr ** 2 + c.ci ** 2, 0)).toBeCloseTo(1, 14);
    expect(evolveStats(w, comps, 0.4).norm).toBeCloseTo(1, 6);
    // invalid n are dropped; an empty set falls back to the default
    expect(components(w, [[99, 1, 0]]).map((c) => c.n)).toEqual([1, 2]);
  });

  it('infinite well: the revival time is 4L²/π and |Ψ(T)|² and Re Ψ(T) return to the initial ones', () => {
    for (const L of [1, 1.7]) {
      const w = buildWell(params('infinite', { L }));
      const comps = components(w, [
        [1, 1, 0],
        [2, 1, 0],
        [3, 0.5, 0.5],
      ]);
      const T = (4 * L * L) / Math.PI;
      expect(w.T).toBeCloseTo(T, 14);
      expect(periodOf(w, comps)).toBeCloseTo(T, 14);
      const f0 = fieldAt(w, comps, 0);
      const fT = fieldAt(w, comps, T);
      const fHalf = fieldAt(w, comps, T / 2);
      let dRe = 0;
      let dHalf = 0;
      for (let k = 0; k < NX; k++) {
        dRe = Math.max(dRe, Math.abs(fT.re[k]! - f0.re[k]!), Math.abs(fT.im[k]! - f0.im[k]!));
        dHalf = Math.max(dHalf, Math.abs(fHalf.d[k]! - f0.d[k]!));
      }
      expect(dRe).toBeLessThan(1e-9);
      // half way the packet is not the initial one (the check discriminates)
      expect(dHalf).toBeGreaterThan(0.1);
    }
  });

  it('oscillator: period 2π; ⟨x⟩ of the n = 0, 1 superposition is (1/√2) cos t', () => {
    const w = buildWell(params('oscillator'));
    const comps = components(w, defaultCoeffs(w));
    expect(periodOf(w, comps)).toBeCloseTo(2 * Math.PI, 14);
    let worst = 0;
    for (const t of [0, 0.7, 1.9, 3.3]) worst = Math.max(worst, Math.abs(evolveStats(w, comps, t).ex - Math.SQRT1_2 * Math.cos(t)));
    expect(worst).toBeLessThan(1e-5);
    // Δx² = ⟨x²⟩ − ⟨x⟩² = 1 − cos²(t)/2
    let wdx = 0;
    for (const t of [0, 0.7, 1.9, 3.3]) wdx = Math.max(wdx, Math.abs(evolveStats(w, comps, t).dx - Math.sqrt(1 - Math.cos(t) ** 2 / 2)));
    expect(wdx).toBeLessThan(1e-5);
  });
});

describe('tasks', () => {
  const f: TaskFacts = { preset: 'infinite', mode: 'levels', nodes: 0, Pout: 0, z0: 9, alpha: 1, d: 2, t: 0, T: null, components: 2 };
  it('each predicate fires exactly on its condition', () => {
    expect(taskHolds('nodes-3', { ...f, nodes: 3 })).toBe(true);
    expect(taskHolds('nodes-3', { ...f, nodes: 2 })).toBe(false);
    expect(taskHolds('finite-three', { ...f, preset: 'finite', z0: 4 })).toBe(true);
    expect(taskHolds('finite-three', { ...f, preset: 'finite', z0: 3 })).toBe(false);
    expect(taskHolds('finite-three', { ...f, preset: 'finite', z0: 4.8 })).toBe(false);
    expect(taskHolds('shallow-one', { ...f, preset: 'finite', z0: 1.5 })).toBe(true);
    expect(taskHolds('shallow-one', { ...f, preset: 'finite', z0: 1.6 })).toBe(false);
    expect(taskHolds('double-odd', { ...f, preset: 'double-delta', alpha: 1, d: 1.01 })).toBe(true);
    expect(taskHolds('double-odd', { ...f, preset: 'double-delta', alpha: 1, d: 0.99 })).toBe(false);
    const T = 4 / Math.PI;
    expect(taskHolds('revival', { ...f, mode: 'evolve', T, t: T * 1.009 })).toBe(true);
    expect(taskHolds('revival', { ...f, mode: 'evolve', T, t: T * 1.02 })).toBe(false);
    expect(taskHolds('revival', { ...f, mode: 'levels', T, t: T })).toBe(false);
    expect(taskHolds('forbidden-prob', { ...f, preset: 'finite', Pout: 0.21 })).toBe(true);
    expect(taskHolds('forbidden-prob', { ...f, preset: 'finite', Pout: 0.19 })).toBe(false);
    expect(taskHolds('nope', f)).toBe(false);
  });
});
