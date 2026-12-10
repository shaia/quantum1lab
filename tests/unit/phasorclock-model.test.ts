import { describe, expect, it } from 'vitest';
import {
  amplitudesAt,
  angleDiff,
  effectiveEnergies,
  expectAt,
  expectSpread,
  factsOf,
  normAt,
  normalizeEnergies,
  normalised,
  periodOf,
  probabilities,
  relPhaseAt,
  screenAngle,
  taskHolds,
  type ClockParams,
} from '~/sims/phasorclock-model';

const eq: ClockParams = { levels: 2, E: [1, 3, 5], c: [[1, 0], [1, 0], [0, 0]], globalShift: 0 };
const ts = [0, 0.3, 1.1, 2.7, 9.4];

describe('PhasorClock model: evolution in the energy basis', () => {
  it('|c_k|² stays constant while the phasors turn', () => {
    const p: ClockParams = { levels: 3, E: [0.7, 2.1, 4.4], c: [[0.6, 0.2], [-0.3, 0.5], [0.4, -0.1]], globalShift: 0.9 };
    const p0 = probabilities(p);
    expect(p0.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    for (const t of ts) {
      const v = amplitudesAt(p, t);
      for (let k = 0; k < 3; k++) expect(v.re[k]! ** 2 + v.im[k]! ** 2).toBeCloseTo(p0[k]!, 12);
      expect(normAt(p, t)).toBeCloseTo(1, 12);
    }
  });

  it('the figure normalises the coefficients it is given', () => {
    const c = normalised([[3, 0], [0, 4], [9, 9]], 2);
    expect(c[0]![0]).toBeCloseTo(0.6, 12);
    expect(c[1]![1]).toBeCloseTo(0.8, 12);
    expect(c[2]).toEqual([0, 0]);
    expect(normalised([[0, 0], [0, 0], [0, 0]], 2)[0]).toEqual([1, 0]);
  });

  it('⟨A⟩ for the off-diagonal observable oscillates with period 2πħ/(E₂−E₁)', () => {
    const T = periodOf(eq.E);
    expect(T).toBeCloseTo(Math.PI, 12);
    for (const t of ts) {
      expect(expectAt(eq, 'offdiag', t + T)).toBeCloseTo(expectAt(eq, 'offdiag', t), 12);
      // 2|c₁||c₂| cos(φ₂−φ₁−(E₂−E₁)t) with |c₁| = |c₂| = 1/√2
      expect(expectAt(eq, 'offdiag', t)).toBeCloseTo(Math.cos(-(3 - 1) * t), 12);
    }
  });

  it('⟨A⟩ is not periodic at half the period (the period is the smallest)', () => {
    const T = periodOf(eq.E);
    // cos(2·T/2) = cos(π) = −1 against cos 0 = 1
    expect(Math.abs(expectAt(eq, 'offdiag', T / 2) - expectAt(eq, 'offdiag', 0))).toBeGreaterThan(1.9);
  });

  it('the y-type observable gives the sine, with the same period', () => {
    const T = periodOf(eq.E);
    expect(expectAt(eq, 'offdiag-y', 0)).toBeCloseTo(0, 12);
    for (const t of ts) expect(expectAt(eq, 'offdiag-y', t + T)).toBeCloseTo(expectAt(eq, 'offdiag-y', t), 12);
    expect(expectSpread(eq, 'offdiag-y')).toBeCloseTo(2, 2);
  });

  it('a diagonal observable stays constant', () => {
    const p: ClockParams = { levels: 3, E: [0.7, 2.1, 4.4], c: [[0.6, 0.2], [-0.3, 0.5], [0.4, -0.1]], globalShift: 0 };
    const e0 = expectAt(p, 'diag', 0);
    for (const t of ts) expect(expectAt(p, 'diag', t)).toBeCloseTo(e0, 12);
    expect(expectSpread(p, 'diag')).toBeLessThan(1e-12);
  });

  it('a global energy shift changes no ⟨A⟩(t), though every phasor turns faster', () => {
    const shifted = { ...eq, globalShift: 3.7 };
    expect(effectiveEnergies(shifted)).toEqual([4.7, 6.7, 8.7]);
    for (const id of ['diag', 'offdiag', 'offdiag-y'] as const)
      for (const t of ts) expect(expectAt(shifted, id, t)).toBeCloseTo(expectAt(eq, id, t), 10);
    // the phasor of level 1 is turned by the shift
    const a = amplitudesAt(shifted, 1);
    const b = amplitudesAt(eq, 1);
    expect(Math.hypot(a.re[0]! - b.re[0]!, a.im[0]! - b.im[0]!)).toBeGreaterThan(0.1);
    // the relative phase and the period do not depend on it
    expect(relPhaseAt(shifted, 0.8)).toBeCloseTo(relPhaseAt(eq, 0.8), 12);
    expect(periodOf(shifted.E)).toBe(periodOf(eq.E));
  });

  it('a single-level state is stationary: ⟨A⟩ is flat even for the oscillating observable', () => {
    for (const k of [0, 1, 2]) {
      const c = [[0, 0], [0, 0], [0, 0]] as [number, number][];
      c[k] = [0.6, 0.8];
      const p: ClockParams = { levels: 3, E: [1, 3, 5], c, globalShift: 0 };
      expect(expectSpread(p, 'offdiag')).toBeLessThan(1e-12);
      expect(expectSpread(p, 'offdiag-y')).toBeLessThan(1e-12);
      const e = expectAt(p, 'offdiag', 0);
      for (const t of ts) expect(expectAt(p, 'offdiag', t)).toBeCloseTo(e, 12);
    }
  });

  it('the relative phase of c₂/c₁ is φ₂−φ₁−(E₂−E₁)t, wrapped', () => {
    const p: ClockParams = { levels: 2, E: [1, 3, 5], c: [[1, 0], [0, 1]], globalShift: 0 };
    expect(relPhaseAt(p, 0)).toBeCloseTo(Math.PI / 2, 12);
    expect(relPhaseAt(p, 0.5)).toBeCloseTo(Math.PI / 2 - 1, 12);
    expect(relPhaseAt(p, Math.PI)).toBeCloseTo(Math.PI / 2, 12);
  });
});

describe('PhasorClock model: the drawn rotation is clockwise for E > 0', () => {
  it('the screen angle of c e^{−iEt} increases with t (clockwise, y down) for E > 0 and decreases for E < 0', () => {
    for (const [E, dir] of [[2, 1], [0.3, 1], [-1.5, -1]] as const) {
      const p: ClockParams = { levels: 2, E: [E, E + 1, E + 2], c: [[1, 0], [0, 0]], globalShift: 0 };
      const dt = 0.05;
      for (const t of [0, 0.2, 1]) {
        const a = amplitudesAt(p, t);
        const b = amplitudesAt(p, t + dt);
        const d = angleDiff(screenAngle(b.re[0]!, b.im[0]!), screenAngle(a.re[0]!, a.im[0]!));
        expect(Math.sign(d)).toBe(dir);
        expect(d).toBeCloseTo(dir * Math.min(Math.abs(E), 100) * dt, 9);
      }
    }
  });

  it('a quarter turn: c = 1 at t = 0 sits at screen angle 0, then at +π/2 (pointing down) after t = π/2E', () => {
    const p: ClockParams = { levels: 2, E: [2, 3, 5], c: [[1, 0], [0, 0]], globalShift: 0 };
    const v = amplitudesAt(p, Math.PI / 4);
    expect(v.re[0]!).toBeCloseTo(0, 12);
    expect(v.im[0]!).toBeCloseTo(-1, 12); // Im < 0: below the real axis, which is clockwise from the right
    expect(screenAngle(v.re[0]!, v.im[0]!)).toBeCloseTo(Math.PI / 2, 12);
  });
});

describe('PhasorClock model: energies and tasks', () => {
  it('energies stay ascending with a gap, inside the slider range', () => {
    const E = normalizeEnergies([3, 1, 0]);
    expect(E[1]! - E[0]!).toBeGreaterThanOrEqual(0.25 - 1e-12);
    expect(E[2]! - E[1]!).toBeGreaterThanOrEqual(0.25 - 1e-12);
    expect(normalizeEnergies([])).toEqual([1, 3, 5]);
    expect(Math.max(...normalizeEnergies([99, 99, 99]))).toBeLessThanOrEqual(8);
  });

  it('stationary holds for a single level and fails for a superposition', () => {
    const single: ClockParams = { ...eq, c: [[1, 0], [0, 0], [0, 0]] };
    expect(taskHolds('stationary', factsOf(single, 'offdiag', 0))).toBe(true);
    expect(taskHolds('stationary', factsOf(eq, 'offdiag', 0))).toBe(false);
    expect(taskHolds('stationary', factsOf(single, 'diag', 0))).toBe(false);
  });

  it('beat-period holds only near t = period, with a real beat, for an off-diagonal observable', () => {
    const T = periodOf(eq.E);
    expect(taskHolds('beat-period', factsOf(eq, 'offdiag', T))).toBe(true);
    expect(taskHolds('beat-period', factsOf(eq, 'offdiag', T * 1.01))).toBe(true);
    expect(taskHolds('beat-period', factsOf(eq, 'offdiag', T * 1.05))).toBe(false);
    expect(taskHolds('beat-period', factsOf({ ...eq, c: [[1, 0], [0, 0], [0, 0]] }, 'offdiag', T))).toBe(false);
    expect(taskHolds('beat-period', factsOf(eq, 'diag', T))).toBe(false);
  });

  it('shift-invariant holds after a shift of at least 1 at t ≥ 0.5, never at zero shift', () => {
    expect(taskHolds('shift-invariant', factsOf({ ...eq, globalShift: 2 }, 'offdiag', 1))).toBe(true);
    expect(taskHolds('shift-invariant', factsOf({ ...eq, globalShift: 2 }, 'offdiag', 0.1))).toBe(false);
    expect(taskHolds('shift-invariant', factsOf(eq, 'offdiag', 1))).toBe(false);
    expect(taskHolds('unknown', factsOf(eq, 'offdiag', 1))).toBe(false);
  });
});
