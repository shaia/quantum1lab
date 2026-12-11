import { describe, expect, it } from 'vitest';
import {
  DEFAULTS,
  N,
  PacketTunnelGate,
  RANGES,
  Run,
  SAMPLE_DT,
  clampParams,
  indexOfT,
  normState,
  sampleCount,
  tCollideOf,
  tMaxOf,
  taskHolds,
  type Params,
  type State,
  type TaskFacts,
} from '~/sims/packettunnel-model';
import { RT, rectProfile } from '~/physics/scatter';

const params = (extra: Partial<Params> = {}): Params => ({ ...DEFAULTS, ...extra });

describe('PacketTunnel run', () => {
  it('uses at most 1024 grid points and tMax is a whole number of samples past tCollide across RANGES', () => {
    expect(N).toBeLessThanOrEqual(1024);
    const corners: Params[] = [
      DEFAULTS,
      params({ x0: RANGES.x0[0], a: RANGES.a[1], p0: RANGES.p0[0] }),
      params({ x0: RANGES.x0[1], a: RANGES.a[0], p0: RANGES.p0[1] }),
      params({ x0: RANGES.x0[0], a: RANGES.a[0], p0: RANGES.p0[1] }),
    ];
    for (const p of corners) {
      const tMax = tMaxOf(p);
      expect(Math.abs(tMax / SAMPLE_DT - Math.round(tMax / SAMPLE_DT))).toBeLessThan(1e-9);
      expect(sampleCount(p)).toBe(Math.round(tMax / SAMPLE_DT) + 1);
      expect(tMax).toBeGreaterThan(tCollideOf(p));
    }
  });

  it('conserves norm to 1e-10 before reaching the absorber and keeps Pleft + Pin + Pright = norm to 1e-12', () => {
    const r = new Run(params({ sigma: 0.85, x0: -6.0, p0: 1.5 }));
    const iCol = indexOfT(r.tCollide, r.tMax);
    r.runTo(r.count - 1);
    expect(r.reached).toBe(r.count - 1);

    let maxSumErr = 0;
    let maxNormErrBeforeAbsorb = 0;
    let maxMonotonicityRise = 0;
    let insideCount = 0;
    let absorbed = false;
    for (let i = 0; i < r.count; i++) {
      const s = r.sample(i);
      const sumErr = Math.abs(s.Pleft + s.Pin + s.Pright - s.norm);
      if (sumErr > maxSumErr) maxSumErr = sumErr;
      if (!absorbed) {
        const snap = r.snapshot(i);
        let edgeDens = 0;
        for (let j = 0; j < r.grid.n; j++) {
          if (Math.abs(r.grid.x[j]!) >= 13) {
            const d = snap.re[j]! ** 2 + snap.im[j]! ** 2;
            if (d > edgeDens) edgeDens = d;
          }
        }
        if (edgeDens > 1e-12) absorbed = true;
        else {
          insideCount++;
          const normErr = Math.abs(s.norm - 1);
          if (normErr > maxNormErrBeforeAbsorb) maxNormErrBeforeAbsorb = normErr;
        }
      }
      if (i > 0) {
        const rise = s.norm - r.sample(i - 1).norm;
        if (rise > maxMonotonicityRise) maxMonotonicityRise = rise;
      }
    }
    expect(insideCount).toBeGreaterThan(50);
    expect(maxSumErr).toBeLessThan(1e-12);
    expect(maxNormErrBeforeAbsorb).toBeLessThan(1e-10);
    expect(maxMonotonicityRise).toBeLessThan(1e-13);
    // At collision completion, the packet is still almost entirely inside the non-absorbing region
    expect(r.sample(iCol).norm).toBeGreaterThan(0.995);
  });

  it('default tunnelling parameters: ⟨H⟩ < V₀, P_right > 0 near T_mono, and wider σ approaches T_mono more closely', () => {
    const r1 = new Run(DEFAULTS);
    expect(r1.energy0).toBeLessThan(DEFAULTS.V0);
    expect(r1.energy0).toBeCloseTo(DEFAULTS.p0 ** 2 / 2 + 1 / (8 * DEFAULTS.sigma ** 2), 4);
    expect(r1.Tmono).toBeCloseTo(RT(rectProfile(DEFAULTS.V0, DEFAULTS.a), r1.energy0).T, 12);

    const i1 = indexOfT(r1.tCollide, r1.tMax);
    r1.runTo(i1);
    const pRight1 = r1.sample(i1).Pright;
    expect(pRight1).toBeGreaterThan(0.05);
    expect(Math.abs(pRight1 - r1.Tmono)).toBeLessThan(0.12);

    // Narrower momentum spread (wider σ = 2.0, starting further left at x0 = -7.5) stays closer to monochromatic T(⟨H⟩)
    const pNarrow = params({ sigma: 0.7, x0: -6.0 });
    const pWide = params({ sigma: 2.0, x0: -7.5 });
    const rN = new Run(pNarrow);
    const rW = new Run(pWide);
    const iN = indexOfT(rN.tCollide, rN.tMax);
    const iW = indexOfT(rW.tCollide, rW.tMax);
    rN.runTo(iN);
    rW.runTo(iW);
    const errNarrow = Math.abs(rN.sample(iN).Pright - rN.Tmono);
    const errWide = Math.abs(rW.sample(iW).Pright - rW.Tmono);
    expect(errWide).toBeLessThan(errNarrow);
  });

  it('widening the barrier from a = 0.5 to a = 2.0 dramatically suppresses P_right (exponential sensitivity)', () => {
    // Choose V0 = 4.0, p0 = 2.0, sigma = 1.5 so the above-barrier momentum tail (p > √8 ≈ 2.83) is > 2.5 Δp away
    const rThin = new Run(params({ V0: 4.0, a: 0.5, p0: 2.0, sigma: 1.5 }));
    const rThick = new Run(params({ V0: 4.0, a: 2.0, p0: 2.0, sigma: 1.5 }));
    const iThin = indexOfT(rThin.tCollide, rThin.tMax);
    const iThick = indexOfT(rThick.tCollide, rThick.tMax);
    rThin.runTo(iThin);
    rThick.runTo(iThick);
    const prThin = rThin.sample(iThin).Pright;
    const prThick = rThick.sample(iThick).Pright;
    expect(prThin).toBeGreaterThan(0.2);
    expect(prThick).toBeLessThan(0.015);
    expect(prThin / prThick).toBeGreaterThan(15);
  });

  it('zero-barrier limit (V₀ = 0): P_right → 1 after collision', () => {
    // At t = tMax the free packet has cleared x = a cleanly (centre at x ≈ +5.5, well past a = 1)
    const r = new Run(params({ V0: 0, a: 1.0, p0: 2.0, sigma: 1.2, x0: -6.0 }));
    r.runTo(r.count - 1);
    const last = r.sample(r.count - 1);
    expect(r.Tmono).toBeCloseTo(1, 12);
    expect(last.Pright / last.norm).toBeGreaterThan(0.95);
    expect(last.Pleft).toBeLessThan(0.02);
  });

  it('above-barrier incidence (⟨H⟩ > V₀) still exhibits partial quantum reflection', () => {
    const r = new Run(params({ V0: 3.0, a: 1.0, p0: 2.6, sigma: 1.2, x0: -6.0 }));
    expect(r.energy0).toBeGreaterThan(r.params.V0);
    const iCol = indexOfT(r.tCollide, r.tMax);
    r.runTo(iCol);
    expect(r.sample(iCol).Pleft).toBeGreaterThan(0.05);
    expect(r.sample(iCol).Pright).toBeGreaterThan(0.4);
  });

  it('ensure stops on its wall-clock budget and continues on the next call', () => {
    const r = new Run(DEFAULTS);
    let now = 0;
    const clock = () => (now += 1);
    const got = r.ensure(120, 3, clock);
    expect(got).toBeGreaterThan(0);
    expect(got).toBeLessThan(120);
    expect(r.ensure(120, 1e9)).toBe(120);
    expect(r.ensure(10_000, 1e9)).toBe(r.count - 1);
  });
});

describe('state clamping', () => {
  it('clamps parameters and time to their allowed ranges', () => {
    const c = clampParams({ V0: 99, a: -1, p0: 10, sigma: 0.1, x0: 5 });
    expect(c.V0).toBe(RANGES.V0[1]);
    expect(c.a).toBe(RANGES.a[0]);
    expect(c.p0).toBe(RANGES.p0[1]);
    expect(c.sigma).toBe(RANGES.sigma[0]);
    expect(c.x0).toBe(RANGES.x0[1]);
    const st: State = { ...DEFAULTS, showRe: false, t: 1e6, playing: false };
    expect(normState(st).t).toBe(tMaxOf(DEFAULTS));
  });
});

describe('tasks and PacketTunnelGate', () => {
  const base = DEFAULTS;
  const facts = (extra: Partial<TaskFacts> = {}): TaskFacts => ({
    V0: 3.0,
    a: 1.0,
    p0: 2.0,
    E: 2.09,
    t: 5.0,
    tCollide: 4.5,
    Pleft: 0.78,
    Pright: 0.21,
    base,
    ...extra,
  });

  it('taskHolds checks physics and collision time for all three tasks', () => {
    // tunnel-through
    expect(taskHolds('tunnel-through', facts())).toBe(true);
    expect(taskHolds('tunnel-through', facts({ t: 3.0 }))).toBe(false);
    expect(taskHolds('tunnel-through', facts({ E: 3.5 }))).toBe(false);
    expect(taskHolds('tunnel-through', facts({ Pright: 0.01 }))).toBe(false);

    // suppress-tunnel
    expect(taskHolds('suppress-tunnel', facts({ a: 2.5, Pright: 0.002 }))).toBe(true);
    expect(taskHolds('suppress-tunnel', facts({ V0: 6.5, Pright: 0.002 }))).toBe(true);
    expect(taskHolds('suppress-tunnel', facts({ a: 1.0, V0: 3.0, Pright: 0.002 }))).toBe(false); // did not increase a or V0
    expect(taskHolds('suppress-tunnel', facts({ a: 2.5, Pright: 0.01 }))).toBe(false);

    // above-barrier-reflect
    expect(taskHolds('above-barrier-reflect', facts({ p0: 2.6, E: 3.47, Pleft: 0.15 }))).toBe(true);
    expect(taskHolds('above-barrier-reflect', facts({ V0: 1.5, E: 2.09, Pleft: 0.15 }))).toBe(true);
    expect(taskHolds('above-barrier-reflect', facts({ p0: 2.0, V0: 3.0, E: 3.5, Pleft: 0.15 }))).toBe(false); // neither raised p0 nor lowered V0
    expect(taskHolds('above-barrier-reflect', facts({ p0: 2.6, E: 3.47, Pleft: 0.01 }))).toBe(false);
    expect(taskHolds('unknown-task', facts())).toBe(false);
  });

  it('PacketTunnelGate ticks only on a learner change of a relevant parameter, never on a step or baseline', () => {
    const gate = new PacketTunnelGate();
    gate.step(base);
    expect(gate.allows('tunnel-through', base)).toBe(false);
    expect(gate.allows('suppress-tunnel', base)).toBe(false);
    expect(gate.allows('above-barrier-reflect', base)).toBe(false);

    // Changing sigma or x0 alone does not unlock any task
    const movedSigma = { ...base, sigma: 1.8 };
    gate.learner(base, movedSigma);
    expect(gate.allows('tunnel-through', movedSigma)).toBe(false);
    expect(gate.allows('suppress-tunnel', movedSigma)).toBe(false);
    expect(gate.allows('above-barrier-reflect', movedSigma)).toBe(false);

    // Changing a unlocks tunnel-through and suppress-tunnel, NOT above-barrier-reflect
    const widerA = { ...base, a: 2.2 };
    gate.learner(base, widerA);
    expect(gate.allows('tunnel-through', widerA)).toBe(true);
    expect(gate.allows('suppress-tunnel', widerA)).toBe(true);
    expect(gate.allows('above-barrier-reflect', widerA)).toBe(false);

    // Returning to baseline value does not count
    expect(gate.allows('tunnel-through', base)).toBe(false);
    expect(gate.allows('suppress-tunnel', base)).toBe(false);

    // A step clears learner history and locks its own state
    gate.step(widerA);
    expect(gate.allows('tunnel-through', widerA)).toBe(false);
    expect(gate.allows('suppress-tunnel', widerA)).toBe(false);

    // Raising p0 unlocks tunnel-through and above-barrier-reflect, NOT suppress-tunnel
    const higherP = { ...widerA, p0: 2.8 };
    gate.learner(widerA, higherP);
    expect(gate.allows('tunnel-through', higherP)).toBe(true);
    expect(gate.allows('above-barrier-reflect', higherP)).toBe(true);
    expect(gate.allows('suppress-tunnel', higherP)).toBe(false);

    // Reset clears everything
    gate.reset();
    expect(gate.allows('tunnel-through', higherP)).toBe(false);
    expect(gate.allows('above-barrier-reflect', higherP)).toBe(false);
  });
});
