import { describe, expect, it } from 'vitest';
import { eigenEnergyByTail, eigenstate } from '~/physics/numerov';
import { solve, makeGrid } from '~/physics/grid1d';
import { finiteWellStates } from '~/physics/wells';
import {
  EnergyGate,
  PRESET_IDS,
  addVisit,
  applyStep,
  defaultState,
  domainOf,
  forbiddenRuns,
  eRange,
  eScale,
  exactLevel,
  foundLevels,
  levels,
  measure,
  nodesAt,
  normState,
  potential,
  shootAt,
  stateFromProps,
  tailExit,
  taskDone,
  type ShootState,
  type Visit,
} from '~/sims/shootingmethod-model';

const tailSign = (s: ShootState, E: number) => shootAt(s, E).endSign;
const bisect = (s: ShootState, lo: number, hi: number) =>
  eigenEnergyByTail(potential(s), domainOf(s), lo * eScale(s), hi * eScale(s), 1e-12) / eScale(s);

describe('tail sign across the exact levels', () => {
  it('infinite well: flips at each E_n = n^2, nodes = n - 1 below and n above', () => {
    const s = defaultState('infinite');
    for (let n = 1; n <= 3; n++) {
      const e = exactLevel(s, n - 1)!;
      expect(e).toBeCloseTo(n * n, 12);
      expect(tailSign(s, e * 0.999)).not.toBe(tailSign(s, e * 1.001));
      expect(nodesAt(s, e * 0.999)).toBe(n - 1);
      expect(nodesAt(s, e * 1.001)).toBe(n);
    }
  });

  it('harmonic: flips at each n + 1/2, nodes = n', () => {
    const s = defaultState('harmonic');
    for (let k = 0; k <= 4; k++) {
      const e = exactLevel(s, k)!;
      expect(e).toBeCloseTo(k + 0.5, 12);
      expect(tailSign(s, e - 0.002)).not.toBe(tailSign(s, e + 0.002));
      expect(nodesAt(s, e - 0.002)).toBe(k);
      expect(nodesAt(s, e + 0.002)).toBe(k + 1);
    }
  });

  it('the eigenfunction at each level has k nodes and a positive first lobe', () => {
    for (const id of ['infinite', 'harmonic'] as const) {
      const s = defaultState(id);
      for (let k = 0; k < 4; k++) {
        const st = eigenstate(potential(s), exactLevel(s, k)! * eScale(s), domainOf(s));
        expect(st.nodes).toBe(k);
        const i = st.psi.findIndex((v) => Math.abs(v) > 1e-3 * Math.max(...st.psi.map(Math.abs)));
        expect(st.psi[i]!).toBeGreaterThan(0);
      }
    }
  });
});

describe('bisection on the tail sign reaches the exact levels', () => {
  it('infinite well to 1e-6', () => {
    const s = defaultState('infinite');
    for (let n = 1; n <= 3; n++) {
      const e = n * n;
      expect(Math.abs(bisect(s, e - 0.4, e + 0.4) - e)).toBeLessThan(1e-6);
    }
  });
  it('harmonic oscillator to 1e-6', () => {
    const s = defaultState('harmonic');
    for (let k = 0; k <= 4; k++) {
      const e = k + 0.5;
      expect(Math.abs(bisect(s, e - 0.3, e + 0.3) - e)).toBeLessThan(1e-6);
    }
  });
});

describe('the other presets agree with independent solvers', () => {
  it('finite well levels match wells.ts to 1e-3 (the walls of the domain sit in the tail)', () => {
    const s = defaultState('finite');
    const exact = finiteWellStates(s.V0, s.a).map((st) => st.E).sort((a, b) => a - b);
    const found = levels(s);
    expect(found.length).toBe(exact.length);
    exact.forEach((e, i) => expect(Math.abs(found[i]! - e)).toBeLessThan(1e-3));
  });
  it('asymmetric well levels match the grid solver to 1e-3', () => {
    const s = defaultState('asymmetric');
    const d = domainOf(s);
    const g = makeGrid(d.xmin, d.xmax, 3000);
    const V = potential(s);
    const ref = solve(g, V, 4).energies;
    const found = levels(s);
    for (let k = 0; k < 4; k++) expect(Math.abs(found[k]! - ref[k]!)).toBeLessThan(1e-3);
  });
  it('the default trial energies sit between levels', () => {
    for (const id of PRESET_IDS) {
      const s = defaultState(id);
      for (const e of levels(s)) expect(Math.abs(e - s.E)).toBeGreaterThan(0.02 * Math.abs(e - (id === 'finite' ? -s.V0 : 0)));
    }
  });
});

describe('measure and the clipped tail', () => {
  it('between levels the tail diverges and leaves the panel through the edge of its sign', () => {
    const s = { ...defaultState('harmonic'), E: 0.9 };
    const d = measure(s);
    expect(d.tail).toBe(d.shot.endSign);
    expect(d.nodes).toBe(1);
    const exit = tailExit(d, 1, 1.3)!;
    expect(exit).not.toBeNull();
    expect(exit.sign).toBe(d.tail);
    expect(exit.x).toBeGreaterThan(1);
    expect(exit.x).toBeLessThan(5.5);
  });
  it('just below a level the tail has the other sign than just above', () => {
    const s = defaultState('harmonic');
    const lo = measure({ ...s, E: 0.49 });
    const hi = measure({ ...s, E: 0.51 });
    expect(lo.tail * hi.tail).toBe(-1);
  });
  it('infinite well off a level: the tail is a finite end value, no exit', () => {
    const d = measure({ ...defaultState('infinite'), E: 2.5 });
    expect(d.tail).not.toBe(0);
    expect(tailExit(d, 1, 1.3)).toBeNull();
  });
  it('below the bottom of V the solution only grows: no node, tail +', () => {
    const d = measure({ ...defaultState('harmonic'), E: -0.3 });
    expect(d.nodes).toBe(0);
    expect(d.tail).toBe(1);
  });
  it('the first lobe is positive', () => {
    for (const id of PRESET_IDS) {
      const d = measure(defaultState(id));
      expect(d.shot.psi[1]!).toBeGreaterThan(0);
    }
  });
});

describe('the learner brackets a level', () => {
  const visit = (s: ShootState, E: number): Visit => ({ E, nodes: nodesAt(s, E) });
  it('two near energies on opposite sides are a found level; a wide pair is not', () => {
    const s = defaultState('infinite');
    let v: Visit[] = [];
    v = addVisit(v, visit(s, 0.9));
    v = addVisit(v, visit(s, 1.1));
    expect(foundLevels(v, 0)).toEqual([]);
    v = addVisit(v, visit(s, 0.996));
    v = addVisit(v, visit(s, 1.004));
    const f = foundLevels(v, 0);
    expect(f).toHaveLength(1);
    expect(f[0]!.k).toBe(0);
    expect(Math.abs(f[0]!.E - 1)).toBeLessThan(0.01);
  });
  it('a pair that straddles two levels is not a bracket', () => {
    const s = defaultState('infinite');
    const v = addVisit(addVisit([], visit(s, 0.999)), visit(s, 4.001));
    expect(v[1]!.nodes - v[0]!.nodes).toBe(2);
    expect(foundLevels(v, 0)).toEqual([]);
  });
  it('the third level has two nodes below it', () => {
    const s = defaultState('harmonic');
    let v: Visit[] = [];
    v = addVisit(v, visit(s, 2.49));
    v = addVisit(v, visit(s, 2.51));
    const f = foundLevels(v, 0);
    expect(f.map((x) => x.k)).toEqual([2]);
    expect(taskDone('find-third', s, f)).toBe(true);
    expect(taskDone('find-ground', s, f)).toBe(false);
  });
  it('the tolerance is relative to the height above the bottom of V', () => {
    const s = defaultState('finite');
    const ground = levels(s)[0]!;
    const w = 0.01 * (ground + s.V0);
    const v = addVisit(addVisit([], visit(s, ground - 0.4 * w)), visit(s, ground + 0.4 * w));
    expect(foundLevels(v, -s.V0).map((f) => f.k)).toEqual([0]);
    const wide = addVisit(addVisit([], visit(s, ground - 1.5 * w)), visit(s, ground + 1.5 * w));
    expect(foundLevels(wide, -s.V0)).toEqual([]);
  });
});

describe('tasks and state', () => {
  it('no-solution-below is about E under the bottom of V', () => {
    const s = defaultState('finite');
    expect(taskDone('no-solution-below', { ...s, E: -s.V0 - 0.5 }, [])).toBe(true);
    expect(taskDone('no-solution-below', { ...s, E: -s.V0 + 0.5 }, [])).toBe(false);
    for (const id of PRESET_IDS) {
      const t = defaultState(id);
      expect(eRange(t)[0]).toBeLessThan(taskDone('no-solution-below', t, []) ? 0 : (id === 'finite' ? -t.V0 : 0));
    }
  });
  it('asymmetric-level needs the asymmetric preset', () => {
    const f = [{ k: 0, E: 0.5, width: 0.001 }];
    expect(taskDone('asymmetric-level', defaultState('asymmetric'), f)).toBe(true);
    expect(taskDone('asymmetric-level', defaultState('harmonic'), f)).toBe(false);
  });
  it('the gate: a step never ticks, and neither does the value it set', () => {
    const g = new EnergyGate();
    g.step(-0.5);
    expect(g.allows(-0.5)).toBe(false);
    g.learner(-0.5, -0.6);
    expect(g.allows(-0.6)).toBe(true);
    expect(g.allows(-0.5)).toBe(false);
    g.step(-0.7);
    expect(g.allows(-0.8)).toBe(false);
  });
  it('props and steps normalise; a new preset takes its defaults; E is clamped to the slider range', () => {
    const s = stateFromProps({ preset: 'finite', V0: 12 });
    expect(s.E).toBeCloseTo(-4.8, 9);
    expect(normState({ ...s, E: 99 }).E).toBe(eRange(s)[1]);
    const t = applyStep(s, { preset: 'harmonic', zoom: 4 });
    expect(t.preset).toBe('harmonic');
    expect(t.E).toBe(1);
    expect(t.zoom).toBe(4);
    expect(stateFromProps({ preset: 'nonsense' }).preset).toBe('infinite');
  });
});

describe('forbidden regions', () => {
  it('harmonic: outside the classical turning points ±sqrt(2E)', () => {
    const runs = forbiddenRuns({ ...defaultState('harmonic'), E: 1.5 });
    expect(runs).toHaveLength(2);
    expect(Math.abs(runs[0]![1] + Math.sqrt(3))).toBeLessThan(0.03);
    expect(Math.abs(runs[1]![0] - Math.sqrt(3))).toBeLessThan(0.03);
  });
  it('infinite well: the walls are forbidden, the box is not above E = 0', () => {
    const runs = forbiddenRuns({ ...defaultState('infinite'), E: 2 });
    expect(runs).toHaveLength(2);
    const inBox = forbiddenRuns({ ...defaultState('infinite'), E: -0.5 });
    expect(inBox).toHaveLength(1);
  });
});
