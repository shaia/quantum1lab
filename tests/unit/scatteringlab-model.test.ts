import { describe, expect, it } from 'vitest';
import {
  LOG_T_MIN,
  PRESETS,
  PRESET_IDS,
  applyStep,
  curves,
  defaultState,
  eRef,
  forbidden,
  inside,
  isResonance,
  measure,
  normState,
  prob,
  stateFromProps,
  taskAboveReflect,
  taskDeltaHalf,
  taskResonance,
  taskTunnelSmall,
  wave,
  wkbT,
  xWindow,
  type LabState,
} from '~/sims/scatteringlab-model';

const withState = (preset: LabState['preset'], over: Partial<LabState>): LabState => normState({ ...defaultState(preset), ...over });

/** worst |R + T − 1| over the preset's whole energy range, plain code (one assert per case) */
function worstRT(s: LabState): number {
  const c = curves(s, 400);
  let worst = 0;
  for (let i = 0; i < c.e.length; i++) worst = Math.max(worst, Math.abs(c.R[i]! + c.T[i]! - 1));
  return worst;
}

describe('R + T = 1 over the whole energy range', () => {
  it('every preset at its defaults', () => {
    const worst = Math.max(...PRESET_IDS.map((id) => worstRT(defaultState(id))));
    expect(worst).toBeLessThan(1e-9);
  });

  it('every preset at the corners of its parameter ranges', () => {
    let worst = 0;
    for (const id of PRESET_IDS) {
      for (const V0 of [0.5, 8]) {
        for (const a of [0.1, 4]) {
          for (const alpha of [0.5, 6]) {
            for (const d of [0.5, 6]) worst = Math.max(worst, worstRT(withState(id, { V0, a, alpha, d })));
          }
        }
      }
    }
    expect(worst).toBeLessThan(1e-9);
  });

  it('the read-out of the state itself shows 1.000', () => {
    for (const id of PRESET_IDS) expect(measure(defaultState(id)).RT.toFixed(3)).toBe('1.000');
  });
});

describe('closed forms', () => {
  it('step below the step: R = 1, T = 0; above it: R = ((k₁ − k₂)/(k₁ + k₂))²', () => {
    const below = measure(withState('step', { E: 0.5 }));
    expect(below.R).toBe(1);
    expect(below.T).toBe(0);
    const e = 1.1;
    const above = measure(withState('step', { E: e }));
    const k1 = Math.sqrt(e);
    const k2 = Math.sqrt(e - 1);
    expect(above.R).toBeCloseTo(((k1 - k2) / (k1 + k2)) ** 2, 12);
  });

  it('barrier: T = 1/(1 + V₀² sinh²(κa) / (4E(V₀ − E)))', () => {
    const s = withState('barrier', { V0: 2, a: 1, E: 0.5 });
    const E = 1;
    const kappa = Math.sqrt(2 * (2 - E));
    expect(measure(s).T).toBeCloseTo(1 / (1 + (4 * Math.sinh(kappa) ** 2) / (4 * E * (2 - E))), 12);
    expect(inside(s)!.kind).toBe('kappa');
    expect(inside(s)!.value).toBeCloseTo(kappa, 12);
  });

  it('delta: T = 1/(1 + 1/e) with E in units of α²/2, so T = 1/2 at E = 1', () => {
    for (const alpha of [0.5, 1.5, 4]) {
      const s = withState('delta', { alpha, E: 1 });
      expect(measure(s).T).toBeCloseTo(0.5, 12);
      expect(eRef(s)).toBeCloseTo((alpha * alpha) / 2, 12);
    }
  });

  it('well: q = √(2(E + V₀)), and T = 1 at q·a = π (Ramsauer)', () => {
    const V0 = 2;
    const a = 1.2;
    const E = (Math.PI / a) ** 2 / 2 - V0;
    const s = withState('well', { V0, a, E: E / V0 });
    expect(measure(s).T).toBeCloseTo(1, 3);
    expect(inside(s)!.value).toBeCloseTo(Math.PI / a, 3);
  });
});

describe('the log-T axis', () => {
  it('T stays finite and positive below 10⁻¹², with R + T = 1', () => {
    const s = withState('barrier', { V0: 8, a: 4, E: 0.01 });
    const m = measure(s);
    expect(Number.isFinite(m.T)).toBe(true);
    expect(m.T).toBeGreaterThan(0);
    expect(m.T).toBeLessThan(LOG_T_MIN);
    expect(Math.abs(m.RT - 1)).toBeLessThan(1e-12);
  });

  it('T is positive over the whole range for a thick barrier and for two thick barriers', () => {
    for (const s of [withState('barrier', { V0: 8, a: 4 }), withState('double-barrier', { V0: 8, a: 4, d: 6 })]) {
      const c = curves(s, 300);
      let min = Infinity;
      let finite = true;
      for (let i = 0; i < c.T.length; i++) {
        min = Math.min(min, c.T[i]!);
        finite &&= Number.isFinite(c.T[i]!);
      }
      expect(finite).toBe(true);
      expect(min).toBeGreaterThanOrEqual(0);
    }
  });

  it('prob() writes small T in scientific notation', () => {
    expect(prob(0.2174)).toBe('0.217');
    expect(prob(4.69e-4)).toBe('4.69·10⁻⁴');
    expect(prob(1e-12)).toBe('1.00·10⁻¹²');
  });
});

describe('WKB', () => {
  it('equals e^(−2κa) for one barrier and the square of it for two', () => {
    const s = withState('barrier', { V0: 2, a: 1.5, E: 0.5 });
    const kappa = Math.sqrt(2 * (2 - 1));
    expect(wkbT(s)).toBeCloseTo(Math.exp(-2 * kappa * 1.5), 10);
    const dbl = withState('double-barrier', { V0: 2, a: 1.5, E: 0.5, d: 2 });
    expect(wkbT(dbl)).toBeCloseTo(Math.exp(-4 * kappa * 1.5), 10);
  });

  it('is within a factor 1 + 1/e^(κa) scale of the exact T for a thick barrier, and undefined at and above the top', () => {
    const s = withState('barrier', { V0: 2, a: 3, E: 0.5 });
    const ratio = measure(s).T / wkbT(s);
    expect(ratio).toBeGreaterThan(0.5);
    expect(ratio).toBeLessThan(10);
    expect(Number.isNaN(wkbT({ ...s, E: 1.2 }))).toBe(true);
    expect(Number.isNaN(wkbT(withState('well', {})))).toBe(true);
  });
});

describe('forbidden regions and the wave', () => {
  it('a barrier below its top has one forbidden rectangle, a well none, the step one to the right', () => {
    expect(forbidden(withState('barrier', { E: 0.5 }))).toEqual([{ x0: 0, x1: 1, y0: 0.5, y1: 1 }]);
    expect(forbidden(withState('barrier', { E: 1.5 }))).toEqual([]);
    expect(forbidden(withState('well', {}))).toEqual([]);
    const st = forbidden(withState('step', { E: 0.5 }));
    expect(st).toHaveLength(1);
    expect(st[0]!.x0).toBe(0);
  });

  it('the wave has at most 1024 points and |ψ|² tends to T·k_L/k_R on the right', () => {
    const s = withState('barrier', { V0: 2, a: 1, E: 1.5 });
    const w = wave(s);
    expect(w.x.length).toBeLessThanOrEqual(1024);
    const m = measure(s);
    const [, x1] = xWindow(s);
    expect(w.x[w.x.length - 1]).toBeCloseTo(x1, 9);
    expect(w.dens[w.dens.length - 1]).toBeCloseTo((m.T * m.k) / m.kR, 9);
  });
});

describe('tasks', () => {
  it('none is true in the default state of its preset', () => {
    const t = (id: LabState['preset']) => {
      const s = defaultState(id);
      const m = measure(s);
      return [taskAboveReflect(s, m), taskTunnelSmall(s, m), taskDeltaHalf(s, m), taskResonance(s, m)];
    };
    for (const id of PRESET_IDS) expect(t(id)).toEqual([false, false, false, false]);
  });

  it('above-reflect needs E above V₀ and R > 0.1: true at E = 1.1, false at E = 2 and below the step', () => {
    for (const [e, want] of [[1.1, true], [1.3, true], [2, false], [0.9, false]] as const) {
      const s = withState('step', { E: e });
      expect(taskAboveReflect(s, measure(s))).toBe(want);
    }
  });

  it('tunnel-small: a wide barrier gives T < 10⁻³, the default does not', () => {
    const wide = withState('barrier', { a: 3.2 });
    expect(taskTunnelSmall(wide, measure(wide))).toBe(true);
    const thin = withState('barrier', { a: 1 });
    expect(taskTunnelSmall(thin, measure(thin))).toBe(false);
  });

  it('delta-half: true for E within a few percent of 1, false at E = 0.5', () => {
    for (const [e, want] of [[1, true], [1.03, true], [0.97, true], [1.2, false], [0.5, false]] as const) {
      const s = withState('delta', { E: e });
      expect(taskDeltaHalf(s, measure(s))).toBe(want);
    }
  });

  it('resonance: the Ramsauer peak of the well counts, the high-energy tail does not', () => {
    const V0 = 2;
    const a = 1.2;
    const peak = withState('well', { V0, a, E: ((Math.PI / a) ** 2 / 2 - V0) / V0 });
    expect(taskResonance(peak, measure(peak))).toBe(true);
    expect(isResonance(peak)).toBe(true);
    const tail = withState('well', { V0, a, E: 3 });
    expect(taskResonance(tail, measure(tail))).toBe(false);
  });

  it('resonance: the double barrier has a T = 1 peak below its top', () => {
    let best = { e: 0, T: 0 };
    const s = defaultState('double-barrier');
    for (let e = 0.05; e < 0.6; e += 0.0005) {
      const T = measure(s, e).T;
      if (T > best.T) best = { e, T };
    }
    expect(best.T).toBeGreaterThan(0.9999);
    const at = withState('double-barrier', { E: best.e });
    expect(taskResonance(at, measure(at))).toBe(true);
  });
});

describe('state handling', () => {
  it('stateFromProps overrides the defaults and clamps', () => {
    const s = stateFromProps({ preset: 'barrier', a: 99, E: 0.25, logT: true, wkb: true });
    expect(s.a).toBe(4);
    expect(s.E).toBe(0.25);
    expect(s.logT).toBe(true);
    expect(s.wkb).toBe(true);
    expect(s.V0).toBe(PRESETS.barrier.defaults.V0);
  });

  it('wkb is dropped for presets without a barrier', () => {
    expect(stateFromProps({ preset: 'delta', wkb: true }).wkb).toBe(false);
  });

  it('a step to another preset takes that preset’s defaults first, then its own keys', () => {
    const s = stateFromProps({ preset: 'barrier', a: 3, E: 0.9 });
    const next = applyStep(s, { preset: 'delta', E: 1 });
    expect(next.preset).toBe('delta');
    expect(next.alpha).toBe(PRESETS.delta.defaults.alpha);
    expect(next.E).toBe(1);
    expect(applyStep(s, { show: 'density', logT: true }).show).toBe('density');
  });

  it('the energy is clamped to the preset’s range', () => {
    expect(normState({ ...defaultState('delta'), E: 99 }).E).toBe(PRESETS.delta.eMax);
    expect(normState({ ...defaultState('step'), E: 0 }).E).toBe(0.01);
  });
});
