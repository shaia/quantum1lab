import { describe, expect, it } from 'vitest';
import { cvec } from '~/physics/complex';
import { apply, uncertainty } from '~/physics/linalg';
import {
  bornProbs,
  chainProbs,
  collapse,
  detectorLabels,
  expectOf,
  fracChain,
  freqOf,
  makeRng,
  maxDeviation,
  measureOnce,
  newRun,
  observableFromMatrix,
  runChain,
  runSingle,
  runStd,
  spinObservable,
  spinPrepared,
  taskDone,
  threeMatrix,
  threeObservable,
  threeState,
  uncertOf,
  type Analyser,
  type TaskCtx,
} from '~/sims/measurementsim-model';

const Z: Analyser = { theta: 0, phi: 0, keep: 0 };
const X: Analyser = { theta: Math.PI / 2, phi: 0, keep: 0 };
const mZ: Analyser = { theta: 0, phi: 0, keep: 1 };

describe('Born rule', () => {
  it('the probabilities sum to 1 for spin and three-level observables', () => {
    for (const [th, ph, ta, pa] of [[0.3, 1.1, 2.0, 0.4], [1.9, 5.0, 0.7, 3.0], [Math.PI, 0, 1.2, 2.2]] as const) {
      const p = bornProbs(spinPrepared(th, ph), spinObservable(ta, pa));
      expect(p[0]! + p[1]!).toBeCloseTo(1, 12);
    }
    const psi = threeState([[1, 0.2], [0.5, -1], [0.3, 0.8]]);
    for (const id of ['diag', 'degenerate', 'offdiag'] as const) {
      expect(bornProbs(psi, threeObservable(id)).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    }
  });
  it('spin: P(+n̂) = cos²(Θ/2), Θ the angle between the state and the axis (lesson 1.5)', () => {
    const psi = spinPrepared(0, 0);
    for (const ta of [0, 0.5, 1.2, 2.5, Math.PI]) {
      const p = bornProbs(psi, spinObservable(ta, 0.3));
      expect(p[0]).toBeCloseTo(Math.cos(ta / 2) ** 2, 12);
      expect(p[1]).toBeCloseTo(Math.sin(ta / 2) ** 2, 12);
    }
    const a = bornProbs(spinPrepared(1.1, 0.7), spinObservable(2.0, 2.0));
    // the angle between the two directions
    const d = Math.cos(1.1) * Math.cos(2.0) + Math.sin(1.1) * Math.sin(2.0) * Math.cos(0.7 - 2.0);
    expect(a[0]).toBeCloseTo((1 + d) / 2, 12);
  });
  it('the + outcome is index 0 with eigenvalue +1; a degenerate eigenvalue has one projector of rank 2', () => {
    const o = spinObservable(1, 1);
    expect(o.values[0]).toBeCloseTo(1, 12);
    expect(o.values[1]).toBeCloseTo(-1, 12);
    const d = threeObservable('degenerate');
    expect(d.values).toEqual([1, -1]);
    expect(d.ranks).toEqual([2, 1]);
    expect(detectorLabels(d)).toEqual(['1 (×2)', '−1']);
    expect(detectorLabels(threeObservable('diag'))).toEqual(['1', '0', '−1']);
  });
  it('the expectation and the uncertainty come from the spectral decomposition: ⟨A⟩ = Σ a P(a)', () => {
    const psi = threeState([[1, 0], [1, 0.5], [0, 1]]);
    for (const id of ['diag', 'degenerate', 'offdiag'] as const) {
      const o = threeObservable(id);
      const p = bornProbs(psi, o);
      const mean = o.values.reduce((s, v, k) => s + v * p[k]!, 0);
      const m2 = o.values.reduce((s, v, k) => s + v * v * p[k]!, 0);
      expect(expectOf(psi, o)).toBeCloseTo(mean, 12);
      expect(uncertOf(psi, o)).toBeCloseTo(Math.sqrt(m2 - mean * mean), 12);
      expect(uncertOf(psi, o)).toBeCloseTo(uncertainty(o.matrix, psi), 12);
    }
  });
  it('the non-diagonal preset has eigenvalues 1, 0, −1', () => {
    const o = observableFromMatrix(threeMatrix('offdiag'));
    expect(o.values[0]).toBeCloseTo(1, 12);
    expect(o.values[1]).toBeCloseTo(0, 12);
    expect(o.values[2]).toBeCloseTo(-1, 12);
  });
});

describe('collapse', () => {
  it('a repeated measurement gives the same outcome with probability 1, and leaves the state alone', () => {
    const o = spinObservable(1.3, 0.4);
    const psi = spinPrepared(0.8, 2.1);
    for (const u of [0.01, 0.4, 0.55, 0.99]) {
      const first = measureOnce(psi, o, u);
      for (const v of [0, 0.3, 0.7, 0.999]) {
        const again = measureOnce(first.state, o, v);
        expect(again.k).toBe(first.k);
        expect(again.prob).toBeCloseTo(1, 12);
        expect(bornProbs(first.state, o)[first.k]).toBeCloseTo(1, 12);
      }
    }
  });
  it('the collapsed state is normalised and equals P|ψ⟩/‖P|ψ⟩‖', () => {
    const o = threeObservable('offdiag');
    const psi = threeState([[1, 0], [0, 1], [-1, 0.5]]);
    const c = collapse(psi, o.projectors[0]!);
    const n = Math.hypot(...Array.from(c.state.re), ...Array.from(c.state.im));
    expect(n).toBeCloseTo(1, 12);
    expect(c.prob).toBeCloseTo(bornProbs(psi, o)[0]!, 12);
  });
  it('degenerate collapse projects onto the whole eigenspace: (1,1,1)/√3, outcome 1 → (1,1,0)/√2', () => {
    const o = threeObservable('degenerate');
    const psi = threeState([[1, 0], [1, 0], [1, 0]]);
    const p = bornProbs(psi, o);
    expect(p[0]).toBeCloseTo(2 / 3, 12);
    expect(p[1]).toBeCloseTo(1 / 3, 12);
    const c = collapse(psi, o.projectors[0]!);
    expect(c.state.re[0]).toBeCloseTo(Math.SQRT1_2, 12);
    expect(c.state.re[1]).toBeCloseTo(Math.SQRT1_2, 12);
    expect(c.state.re[2]).toBeCloseTo(0, 12);
    // the projector is idempotent and leaves the collapsed state fixed; the other eigenspace is empty
    const back = apply(o.projectors[0]!, c.state);
    for (let k = 0; k < 3; k++) {
      expect(back.re[k]).toBeCloseTo(c.state.re[k]!, 12);
      expect(back.im[k]).toBeCloseTo(c.state.im[k]!, 12);
    }
    expect(bornProbs(c.state, o)).toEqual([expect.closeTo(1, 12), expect.closeTo(0, 12)]);
  });
  it('an impossible outcome gives the zero state and is never picked', () => {
    const o = spinObservable(0, 0);
    const psi = spinPrepared(0, 0);
    expect(collapse(psi, o.projectors[1]!).prob).toBe(0);
    for (const u of [0, 0.5, 0.999999]) expect(measureOnce(psi, o, u).k).toBe(0);
  });
});

describe('Stern–Gerlach chain', () => {
  const up = spinPrepared(0, 0);
  it('z, x, z: −z reappears with probability 1/4 (state |+z⟩, keep +x, then measure z)', () => {
    expect(chainProbs(up, [Z, X, mZ])).toEqual([expect.closeTo(1, 12), expect.closeTo(0.5, 12), expect.closeTo(0.25, 12)]);
    expect(chainProbs(up, [Z, mZ])[1]).toBeCloseTo(0, 12);
  });
  it('a two-analyser chain reproduces cos²(θ/2) at angle θ between the axes', () => {
    for (const th of [0.4, 1.0, 2.0]) {
      const a: Analyser = { theta: th, phi: 0, keep: 0 };
      expect(chainProbs(up, [Z, a])[1]).toBeCloseTo(Math.cos(th / 2) ** 2, 12);
    }
  });
  it('the measured fraction converges to the predicted chain probability', () => {
    const run = newRun(0, 3);
    runChain(run, up, [Z, X, mZ], makeRng(5), 20000);
    expect(run.n).toBe(20000);
    expect(fracChain(run)).toBeCloseTo(0.25, 1);
    expect(Math.abs(fracChain(run) - 0.25)).toBeLessThan(0.02);
    expect(run.survive[0]).toBe(20000);
    expect(run.survive[1]! / 20000).toBeCloseTo(0.5, 1);
  });
});

describe('statistics', () => {
  it('with a fixed seed, N = 10000 frequencies are within 0.02 of Born', () => {
    for (const seed of [1, 7, 20261210]) {
      const psi = spinPrepared(1.1, 0.7);
      const o = spinObservable(0.6, 2.2);
      const run = newRun(2);
      runSingle(run, psi, o, makeRng(seed), 10000);
      expect(run.n).toBe(10000);
      expect(maxDeviation(freqOf(run), bornProbs(psi, o))).toBeLessThan(0.02);
    }
    const psi3 = threeState([[1, 0], [1, 0], [1, 0]]);
    const o3 = threeObservable('diag');
    const run3 = newRun(3);
    runSingle(run3, psi3, o3, makeRng(3), 10000);
    expect(maxDeviation(freqOf(run3), bornProbs(psi3, o3))).toBeLessThan(0.02);
  });
  it('the same seed gives the same counts, a different seed does not', () => {
    const psi = spinPrepared(1.0, 0.0);
    const o = spinObservable(0.0, 0.0);
    const a = newRun(2);
    const b = newRun(2);
    const c = newRun(2);
    runSingle(a, psi, o, makeRng(42), 500);
    runSingle(b, psi, o, makeRng(42), 500);
    runSingle(c, psi, o, makeRng(43), 500);
    expect(a.counts).toEqual(b.counts);
    expect(a.counts).not.toEqual(c.counts);
  });
  it('the running mean and std converge to ⟨A⟩ and ΔA', () => {
    const psi = threeState([[1, 0], [0.8, 0.3], [0.5, -0.6]]);
    for (const id of ['diag', 'degenerate', 'offdiag'] as const) {
      const o = threeObservable(id);
      const run = newRun(o.values.length);
      runSingle(run, psi, o, makeRng(11), 40000);
      expect(run.mean).toBeCloseTo(expectOf(psi, o), 1);
      expect(Math.abs(run.mean - expectOf(psi, o))).toBeLessThan(0.02);
      expect(Math.abs(runStd(run) - uncertOf(psi, o))).toBeLessThan(0.02);
    }
    const s = spinPrepared(1.0, 0.5);
    const so = spinObservable(0.3, 1.0);
    const r2 = newRun(2);
    runSingle(r2, s, so, makeRng(2), 40000);
    expect(Math.abs(r2.mean - expectOf(s, so))).toBeLessThan(0.02);
    expect(Math.abs(runStd(r2) - uncertOf(s, so))).toBeLessThan(0.02);
  });
  it('an eigenstate gives std = 0 and the history is recorded in a bounded number of points', () => {
    const run = newRun(2);
    runSingle(run, spinPrepared(0.5, 0.5), spinObservable(0.5, 0.5), makeRng(1), 5000);
    expect(runStd(run)).toBeLessThan(1e-9);
    expect(run.counts[1]).toBe(0);
    expect(run.hist.length).toBeLessThan(400);
    expect(run.hist[run.hist.length - 1]!.n).toBeGreaterThan(4000);
  });
});

describe('tasks', () => {
  const base = (over: Partial<TaskCtx>): TaskCtx => {
    const o = spinObservable(0.6, 0);
    return { mode: 'single', system: 'spin', observable: 'diag', run: newRun(2), born: [0.5, 0.5], ranks: o.ranks, chain: [], ...over };
  };
  it('converge needs N ≥ 1000 and every frequency within 0.03', () => {
    const psi = spinPrepared(1.1, 0);
    const o = spinObservable(0.4, 0);
    const born = bornProbs(psi, o);
    const run = newRun(2);
    runSingle(run, psi, o, makeRng(9), 200);
    expect(taskDone('converge', base({ run, born }))).toBe(false);
    runSingle(run, psi, o, makeRng(10), 5000);
    expect(taskDone('converge', base({ run, born }))).toBe(true);
    expect(taskDone('converge', base({ run, born: [0.1, 0.9] }))).toBe(false);
  });
  it('sharp needs ≥ 100 runs with std 0', () => {
    const run = newRun(2);
    runSingle(run, spinPrepared(0, 0), spinObservable(0, 0), makeRng(1), 99);
    expect(taskDone('sharp', base({ run }))).toBe(false);
    runSingle(run, spinPrepared(0, 0), spinObservable(0, 0), makeRng(1), 1);
    expect(taskDone('sharp', base({ run }))).toBe(true);
    const run2 = newRun(2);
    runSingle(run2, spinPrepared(1.5, 0), spinObservable(0, 0), makeRng(1), 500);
    expect(taskDone('sharp', base({ run: run2 }))).toBe(false);
  });
  it('chain-revival: z+, x+, z− with N ≥ 200 and fracChain > 0.2; without the x analyser it fails', () => {
    const up = spinPrepared(0, 0);
    const chain = [Z, X, mZ];
    const run = newRun(0, 3);
    runChain(run, up, chain, makeRng(4), 2000);
    expect(taskDone('chain-revival', base({ mode: 'sequence', run, chain }))).toBe(true);
    expect(taskDone('chain-revival', base({ mode: 'single', run, chain }))).toBe(false);
    const run2 = newRun(0, 2);
    runChain(run2, up, [Z, mZ], makeRng(4), 2000);
    expect(taskDone('chain-revival', base({ mode: 'sequence', run: run2, chain: [Z, mZ] }))).toBe(false);
  });
  it('degenerate-collapse: only after the degenerate outcome moved the state', () => {
    const o = threeObservable('degenerate');
    const psi = threeState([[1, 0], [1, 0], [1, 0]]);
    const ctx = (k: number) => {
      const run = newRun(2);
      const c = collapse(psi, o.projectors[k]!);
      run.n = 1;
      run.last = { k, before: psi, after: c.state };
      return base({ system: 'three', observable: 'degenerate', run, ranks: o.ranks });
    };
    expect(taskDone('degenerate-collapse', ctx(0))).toBe(true);
    expect(taskDone('degenerate-collapse', ctx(1))).toBe(false);
    expect(taskDone('degenerate-collapse', { ...ctx(0), observable: 'diag' })).toBe(false);
    // a state already inside the eigenspace is not moved by the collapse
    const inside = threeState([[1, 0], [1, 0], [0, 0]]);
    const run = newRun(2);
    run.last = { k: 0, before: inside, after: collapse(inside, o.projectors[0]!).state };
    expect(taskDone('degenerate-collapse', base({ system: 'three', observable: 'degenerate', run, ranks: o.ranks }))).toBe(false);
  });
});

describe('helpers', () => {
  it('the zero three-level input becomes |1⟩', () => {
    const v = threeState([[0, 0], [0, 0], [0, 0]]);
    expect(v.re[0]).toBe(1);
    expect(cvec(3).re.length).toBe(3);
  });
});
