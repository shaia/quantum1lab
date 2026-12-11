import { describe, expect, it } from 'vitest';
import { probabilityCurrent } from '~/physics/scatter';
import {
  CurrentGate,
  DEFAULT_STATE,
  PRESETS,
  clampState,
  currentOf,
  densityAt,
  fmt,
  readouts,
  sampleWave,
  taskDone,
  xWindow,
  type State,
} from '~/sims/currentview-model';

const S = (over: Partial<State> = {}): State => clampState({ ...DEFAULT_STATE, ...over });

describe('closed-form j matches numerical probabilityCurrent from src/physics/scatter.ts', () => {
  it('agrees to better than 1e-3 on a fine grid for all four presets', () => {
    const cases: State[] = [
      S({ preset: 'plane', k: 2.3, A: 1.2, t: 1.4 }),
      S({ preset: 'plane', k: -1.7, A: 0.9, t: 2.1 }),
      S({ preset: 'standing', k: 2.1, A: 1.3, phi: 1.1, t: 0.8 }),
      S({ preset: 'counter', k: 1.9, A: 1.2, B: 0.7, t: 0.9 }),
      S({ preset: 'counter', k: 2.0, A: 1.0, B: 1.0, t: 1.7 }),
      S({ preset: 'evanescent', kappa: 0.8, C: 1.1, D: 0.6, theta: Math.PI / 3 }),
      S({ preset: 'evanescent', kappa: 1.2, C: 0.8, D: 0.5, theta: -Math.PI / 2 }),
    ];

    let worst = 0;
    for (const s of cases) {
      const wave = sampleWave(s, 4000);
      const jNum = probabilityCurrent(wave.re, wave.im, wave.dx);
      const jExact = currentOf(s);
      for (let i = 1; i < jNum.length - 1; i++) {
        worst = Math.max(worst, Math.abs(jNum[i]! - jExact));
      }
    }
    expect(worst).toBeLessThan(1e-3);
  });
});

describe('preset physics and readouts', () => {
  it('plane: j = kA², ρ = A², v_g = j/ρ = k, v_ph = k/2', () => {
    const s = S({ preset: 'plane', k: 2.5, A: 1.4, t: 1.2 });
    const r = readouts(s);
    expect(r.j).toBeCloseTo(2.5 * 1.4 * 1.4, 12);
    expect(r.rho).toBeCloseTo(1.4 * 1.4, 12);
    expect(r.vg).toBeCloseTo(r.j / r.rho, 12);
    expect(r.vph).toBeCloseTo(2.5 / 2, 12);
  });

  it('standing: j ≡ 0 for every global phase φ and time t while |ψ|² = A² cos²(kx)', () => {
    let worstJ = 0;
    let worstRho = 0;
    for (const phi of [0, 0.7, Math.PI / 2, Math.PI, 5.1]) {
      for (const t of [0, 1.3, 4.2]) {
        const s = S({ preset: 'standing', k: 2, A: 1.2, phi, t });
        worstJ = Math.max(worstJ, Math.abs(currentOf(s)));
        for (const x of [-2.3, 0, 1.1]) {
          const expected = (1.2 * Math.cos(2 * x)) ** 2;
          worstRho = Math.max(worstRho, Math.abs(densityAt(s, x) - expected));
        }
      }
    }
    expect(worstJ).toBe(0);
    expect(worstRho).toBeLessThan(1e-12);
  });

  it('counter: j(x) is flat across x (variance < 1e-12), vanishes when A = B, and splits into jinc + jref', () => {
    const s = S({ preset: 'counter', k: 2.2, A: 1.3, B: 0.7, t: 0.6 });
    const r = readouts(s);
    expect(r.j).toBeCloseTo(2.2 * (1.3 * 1.3 - 0.7 * 0.7), 12);
    expect(r.jinc + r.jref).toBeCloseTo(r.j, 12);
    expect(r.R).toBeCloseTo((0.7 / 1.3) ** 2, 12);
    expect(r.rho).toBeCloseTo((1.3 + 0.7) ** 2, 12);

    // Closed-form current is strictly uniform in x (variance 0 < 1e-12)
    const vals: number[] = [];
    for (let i = 0; i <= 100; i++) vals.push(currentOf(s));
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const variance = vals.reduce((a, v) => a + (v - mean) ** 2, 0) / vals.length;
    expect(variance).toBeLessThan(1e-12);

    // Numerical variance across x is tiny even while |ψ|² has strong fringes
    const wave = sampleWave(s, 4000);
    const jNum = probabilityCurrent(wave.re, wave.im, wave.dx);
    let maxDev = 0;
    let dMin = Infinity;
    let dMax = 0;
    for (let i = 1; i < jNum.length - 1; i++) {
      maxDev = Math.max(maxDev, Math.abs(jNum[i]! - r.j));
      dMin = Math.min(dMin, wave.density[i]!);
      dMax = Math.max(dMax, wave.density[i]!);
    }
    expect(maxDev).toBeLessThan(1e-3);
    expect(dMax - dMin).toBeGreaterThan(2.5);

    // Vanishes when A = B
    const eq = S({ preset: 'counter', k: 2.5, A: 1.1, B: 1.1 });
    expect(Math.abs(currentOf(eq))).toBeLessThan(1e-15);

    // R is null when A = 0
    expect(readouts(S({ preset: 'counter', A: 0, B: 1 })).R).toBeNull();
  });

  it('evanescent: j = 0 for D = 0 and θ = 0, ±π; peaks at θ = ±π/2 with ±2κCD; independent of x', () => {
    const base = { preset: 'evanescent' as const, kappa: 0.9, C: 1.2, D: 0.7 };
    expect(currentOf(S({ ...base, D: 0, theta: Math.PI / 2 }))).toBe(0);
    expect(Math.abs(currentOf(S({ ...base, theta: 0 })))).toBeLessThan(1e-15);
    expect(Math.abs(currentOf(S({ ...base, theta: Math.PI })))).toBeLessThan(1e-15);
    expect(Math.abs(currentOf(S({ ...base, theta: -Math.PI })))).toBeLessThan(1e-15);

    const peak = 2 * 0.9 * 1.2 * 0.7;
    const pos = S({ ...base, theta: Math.PI / 2 });
    const neg = S({ ...base, theta: -Math.PI / 2 });
    expect(currentOf(pos)).toBeCloseTo(peak, 12);
    expect(currentOf(neg)).toBeCloseTo(-peak, 12);

    // Independence of x verified numerically across [−2, 2]
    const wave = sampleWave(pos, 5000);
    const jNum = probabilityCurrent(wave.re, wave.im, wave.dx);
    let maxDev = 0;
    for (let i = 1; i < jNum.length - 1; i++) {
      maxDev = Math.max(maxDev, Math.abs(jNum[i]! - peak));
    }
    expect(maxDev).toBeLessThan(1e-3);
  });

  it('xWindow and clamping behave as specified', () => {
    for (const p of PRESETS) {
      expect(xWindow(p)).toEqual(p === 'evanescent' ? [-2, 2] : [-6, 6]);
    }
    const clamped = clampState({ ...DEFAULT_STATE, preset: 'evanescent', playing: true, k: 99, D: -5, kappa: 0.01 });
    expect(clamped.playing).toBe(false);
    expect(clamped.k).toBe(4);
    expect(clamped.D).toBe(0);
    expect(clamped.kappa).toBe(0.2);
    expect(fmt(-0.00001, 3)).toBe('0.000');
    expect(fmt(-1.25, 2)).toBe('−1.25');
  });
});

describe('tasks and CurrentGate', () => {
  it('taskDone checks each task condition accurately', () => {
    const cancelOk = S({ preset: 'counter', k: 2, A: 1, B: 1 });
    expect(taskDone('cancel-current', cancelOk, readouts(cancelOk), { phiAnchor: 0 })).toBe(true);
    const cancelSmallA = S({ preset: 'counter', k: 2, A: 0.2, B: 0.2 });
    expect(taskDone('cancel-current', cancelSmallA, readouts(cancelSmallA), { phiAnchor: 0 })).toBe(false);
    const cancelSmallK = S({ preset: 'counter', k: 0.2, A: 1, B: 1 });
    expect(taskDone('cancel-current', cancelSmallK, readouts(cancelSmallK), { phiAnchor: 0 })).toBe(false);

    const revPlane = S({ preset: 'plane', k: -1, A: 1 });
    expect(taskDone('reverse-current', revPlane, readouts(revPlane), { phiAnchor: 0 })).toBe(true);
    const revCounter = S({ preset: 'counter', k: 2, A: 0.5, B: 1.0 });
    expect(taskDone('reverse-current', revCounter, readouts(revCounter), { phiAnchor: 0 })).toBe(true);
    const revStanding = S({ preset: 'standing', k: -2, A: 1 });
    expect(taskDone('reverse-current', revStanding, readouts(revStanding), { phiAnchor: 0 })).toBe(false);

    const evOk = S({ preset: 'evanescent', kappa: 0.8, C: 1, D: 0.5, theta: Math.PI / 2 });
    expect(taskDone('evanescent-flow', evOk, readouts(evOk), { phiAnchor: 0 })).toBe(true);
    const evZero = S({ preset: 'evanescent', kappa: 0.8, C: 1, D: 0, theta: Math.PI / 2 });
    expect(taskDone('evanescent-flow', evZero, readouts(evZero), { phiAnchor: 0 })).toBe(false);

    const phOk = S({ preset: 'standing', phi: 0.6 });
    expect(taskDone('global-phase', phOk, readouts(phOk), { phiAnchor: 0 })).toBe(true);
    const phTooSmall = S({ preset: 'standing', phi: 0.4 });
    expect(taskDone('global-phase', phTooSmall, readouts(phTooSmall), { phiAnchor: 0 })).toBe(false);
  });

  it('CurrentGate allows a task only after learner changes a relevant parameter away from initial/step/reset', () => {
    const init = S({ preset: 'counter', k: 2, A: 1, B: 1 }); // already satisfies cancel-current
    const g = new CurrentGate(init);

    // Initial state never ticks
    expect(g.allows('cancel-current', init)).toBe(false);

    // Playing, changing t, or changing show never ticks
    const playing = S({ ...init, playing: true, t: 1.5, show: 'reim' });
    g.learner(init, playing);
    expect(g.allows('cancel-current', playing)).toBe(false);

    // Changing B away and back to baseline does not tick at baseline
    const mid = S({ ...init, B: 0.5 });
    g.learner(init, mid);
    expect(g.allows('cancel-current', mid)).toBe(true);
    g.learner(mid, init);
    expect(g.allows('cancel-current', init)).toBe(false);

    // Changing to a new cancelling pair (A=0.8, B=0.8) ticks
    const newCancel = S({ ...init, A: 0.8, B: 0.8 });
    g.learner(init, newCancel);
    expect(g.allows('cancel-current', newCancel)).toBe(true);
    expect(taskDone('cancel-current', newCancel, readouts(newCancel), { phiAnchor: 0 })).toBe(true);

    // A step clears touched and blocks its own state
    const stepState = S({ preset: 'evanescent', kappa: 0.8, C: 1, D: 1, theta: Math.PI / 2 });
    g.step(stepState);
    expect(g.allows('cancel-current', newCancel)).toBe(false);
    expect(g.allows('evanescent-flow', stepState)).toBe(false);

    // Learner changes theta on evanescent -> allows evanescent-flow
    const evMoved = S({ ...stepState, theta: -Math.PI / 2 });
    g.learner(stepState, evMoved);
    expect(g.allows('evanescent-flow', evMoved)).toBe(true);
    expect(g.allows('global-phase', evMoved)).toBe(false);

    // Reset clears touched and updates baseline
    const stand = S({ preset: 'standing', phi: 1.0 });
    g.reset(stand);
    expect(g.allows('evanescent-flow', evMoved)).toBe(false);
    expect(g.allows('global-phase', stand)).toBe(false);

    const standMoved = S({ ...stand, phi: 1.7 });
    g.learner(stand, standMoved);
    expect(g.allows('global-phase', standMoved)).toBe(true);
    expect(taskDone('global-phase', standMoved, readouts(standMoved), { phiAnchor: g.baseline()!.phi })).toBe(true);
  });

  it('reverse-current ticks when learner moves k, A, or B on plane or counter', () => {
    const init = S({ preset: 'plane', k: 2, A: 1 });
    const g = new CurrentGate(init);
    const negK = S({ ...init, k: -1.5 });
    g.learner(init, negK);
    expect(g.allows('reverse-current', negK)).toBe(true);
    expect(taskDone('reverse-current', negK, readouts(negK), { phiAnchor: 0 })).toBe(true);
  });
});
