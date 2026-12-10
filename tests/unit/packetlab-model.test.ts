import { describe, expect, it } from 'vitest';
import {
  DEFAULTS,
  N,
  PacketGate,
  RANGES,
  Run,
  SAMPLE_DT,
  classicalTrajectory,
  clampParams,
  indexOfT,
  normState,
  periodOf,
  potentialFor,
  sampleCount,
  tMaxOf,
  tauOf,
  taskHolds,
  widthAt,
  type Params,
  type PotentialId,
  type State,
  type TaskFacts,
} from '~/sims/packetlab-model';

const params = (potential: PotentialId, extra: Partial<Params> = {}): Params => ({ ...DEFAULTS[potential], ...extra });

describe('the run', () => {
  it('uses at most 1024 grid points and the time axis is a whole number of samples', () => {
    expect(N).toBeLessThanOrEqual(1024);
    for (const id of Object.keys(DEFAULTS) as PotentialId[]) {
      const p = params(id);
      const t = tMaxOf(p);
      expect(Math.abs(t / SAMPLE_DT - Math.round(t / SAMPLE_DT))).toBeLessThan(1e-9);
      expect(sampleCount(p)).toBe(Math.round(t / SAMPLE_DT) + 1);
    }
  });

  it('keeps the norm at 1 to 1e-10 while the packet is inside the window (⟨x⟩ ± 6Δx within |x| < 13), and never raises it', () => {
    for (const id of Object.keys(DEFAULTS) as PotentialId[]) {
      const r = new Run(params(id));
      r.runTo(r.count);
      expect(r.reached).toBe(r.count - 1);
      let inside = 0;
      for (let i = 0; i < r.count; i++) {
        const s = r.sample(i);
        if (Math.abs(s.x) + 6 * s.dx < 13) {
          inside++;
          expect(Math.abs(s.norm - 1), `${id} sample ${i}`).toBeLessThan(1e-10);
        }
        if (i > 0) expect(s.norm, `${id} sample ${i}`).toBeLessThanOrEqual(r.sample(i - 1).norm + 1e-13);
      }
      expect(inside, id).toBeGreaterThan(r.count / 3);
    }
  });

  it('starts at the requested ⟨x⟩, ⟨p⟩ and Δx = σ, Δp = 1/2σ', () => {
    const p = params('free', { x0: 1.3, p0: -2.2, sigma: 0.9 });
    const s = new Run(p).sample(0);
    expect(s.x).toBeCloseTo(1.3, 10);
    expect(s.p).toBeCloseTo(-2.2, 10);
    expect(s.dx).toBeCloseTo(0.9, 8);
    expect(s.dp).toBeCloseTo(1 / 1.8, 8);
  });

  it('free packet: Δx(t) = σ√(1 + (t/τ)²) to 1e-3, ⟨p⟩ and Δp constant, ⟨x⟩ = x₀ + p₀t', () => {
    for (const sigma of [0.4, 0.8, 1.2]) {
      const p = params('free', { sigma, x0: 0, p0: 0.5 });
      const r = new Run(p);
      // up to the time the packet is still well inside the window
      const last = indexOfT(Math.min(r.tMax, 2 * tauOf(sigma)), r.tMax);
      r.runTo(last);
      for (let i = 0; i <= last; i += 5) {
        const s = r.sample(i);
        expect(Math.abs(s.dx - widthAt(sigma, s.t)), `σ=${sigma} t=${s.t}`).toBeLessThan(1e-3);
        expect(s.dx).toBeCloseTo(sigma * Math.sqrt(1 + (s.t / tauOf(sigma)) ** 2), 3);
        expect(s.p).toBeCloseTo(p.p0, 4);
        expect(s.dp).toBeCloseTo(1 / (2 * sigma), 4);
        expect(Math.abs(s.x - (p.x0 + p.p0 * s.t))).toBeLessThan(1e-3);
      }
      // the width doubles at t = √3 τ
      const i = indexOfT(Math.sqrt(3) * tauOf(sigma), r.tMax);
      expect(r.sample(i).dx / sigma).toBeCloseTo(2, 1);
    }
  });

  it('the free time axis reaches past 2τ and √3τ for every σ in the range', () => {
    for (const sigma of [RANGES.sigma[0], 0.7, RANGES.sigma[1]]) {
      const p = params('free', { sigma });
      expect(tMaxOf(p)).toBeGreaterThan(2 * tauOf(sigma) - 1e-9);
      // a multiple of the sample step lies within ±2% of √3τ
      const t2 = Math.sqrt(3) * tauOf(sigma);
      const k = Math.round(t2 / SAMPLE_DT);
      expect(Math.abs(k * SAMPLE_DT - t2)).toBeLessThanOrEqual(0.02 * t2 + 1e-12);
    }
  });

  it('harmonic: ⟨x⟩ follows x_cl to 1e-3 over a period, for several starts and frequencies', () => {
    for (const extra of [{}, { x0: -3, p0: 1.5 }, { omega: 2, sigma: 0.4 }, { omega: 0.5, sigma: 1.4, x0: 4 }]) {
      const p = params('harmonic', extra);
      const r = new Run(p);
      r.runTo(indexOfT(periodOf(p), r.tMax));
      const last = indexOfT(periodOf(p), r.tMax);
      expect(r.maxGap(last), JSON.stringify(extra)).toBeLessThan(1e-3);
    }
    // the closed form: x_cl = x₀ cos ωt + (p₀/ω) sin ωt
    const p = params('harmonic', { x0: 2, p0: 1, omega: 1.3 });
    const c = classicalTrajectory(p, 100);
    for (let i = 0; i < 100; i += 9) {
      const t = i * SAMPLE_DT;
      expect(c.x[i]).toBeCloseTo(2 * Math.cos(1.3 * t) + (1 / 1.3) * Math.sin(1.3 * t), 9);
    }
  });

  it('force: ⟨p⟩ = p₀ + Ft and ⟨x⟩ = x₀ + p₀t + Ft²/2 follow exactly', () => {
    const p = params('force', { F: 1.2, p0: 0.5, x0: -1 });
    const r = new Run(p);
    r.runTo(indexOfT(3, r.tMax));
    for (const t of [0.5, 1, 2]) {
      const s = r.sample(indexOfT(t, r.tMax));
      expect(s.p).toBeCloseTo(0.5 + 1.2 * t, 6);
      expect(s.x).toBeCloseTo(-1 + 0.5 * t + 0.6 * t * t, 6);
    }
    expect(tMaxOf(p)).toBeGreaterThan(2);
  });

  it('quartic: the gap |⟨x⟩ − x_cl| grows with σ, and the double well does too', () => {
    for (const id of ['quartic', 'double-well'] as const) {
      const gaps = [0.4, 0.8, 1.2, 1.5].map((sigma) => {
        const p = params(id, { sigma });
        const r = new Run(p);
        r.runTo(r.count);
        return r.maxGap(r.count - 1);
      });
      for (let k = 1; k < gaps.length; k++) expect(gaps[k]!, `${id}: ${gaps}`).toBeGreaterThan(gaps[k - 1]!);
      expect(gaps[gaps.length - 1]!).toBeGreaterThan(0.2);
    }
  });

  it('ensure stops on its time budget and continues on the next call', () => {
    const r = new Run(params('harmonic'));
    let now = 0;
    const clock = () => (now += 1);
    const got = r.ensure(200, 3, clock);
    expect(got).toBeGreaterThan(0);
    expect(got).toBeLessThan(200);
    expect(r.ensure(200, 1e9)).toBe(200);
    expect(r.ensure(10_000, 1e9)).toBe(r.count - 1);
  });

  it('the absorbing edges take norm only when the packet reaches them, and nothing wraps', () => {
    const r = new Run(params('free', { x0: 5, p0: 4, sigma: 0.5 }));
    r.runTo(r.count);
    expect(r.sample(r.count - 1).norm).toBeLessThan(0.5);
    expect(r.sample(0).norm).toBeCloseTo(1, 10);
  });
});

describe('state', () => {
  const base = (extra: Partial<State> = {}): State => ({ ...DEFAULTS.free, mode: 'free', bottom: 'x', showRe: false, t: 0, playing: false, ...extra });

  it('free mode is the free potential; the other mode never is', () => {
    expect(potentialFor('free', 'quartic')).toBe('free');
    expect(potentialFor('ehrenfest', 'free')).toBe('harmonic');
    expect(potentialFor('ehrenfest', 'force')).toBe('force');
    expect(normState(base({ potential: 'quartic' })).potential).toBe('free');
  });

  it('clamps every parameter and t to the axis', () => {
    const c = clampParams({ ...DEFAULTS.harmonic, sigma: 9, x0: -99, p0: 99, F: 7, omega: 0, lambda: 5 });
    expect(c.sigma).toBe(RANGES.sigma[1]);
    expect(c.x0).toBe(RANGES.x0[0]);
    expect(c.p0).toBe(RANGES.p0[1]);
    expect(c.omega).toBe(RANGES.omega[0]);
    expect(normState(base({ t: 1e6 })).t).toBe(tMaxOf(DEFAULTS.free));
  });
});

describe('tasks', () => {
  const facts = (extra: Partial<TaskFacts> = {}): TaskFacts => ({ potential: 'free', sigma: 1, baseSigma: 0.8, F: 1, omega: 1, t: 0, playing: false, maxGap: 0, ...extra });

  it('spread-double: free, stopped, t within 2% of √3τ', () => {
    const t2 = Math.sqrt(3) * tauOf(1);
    expect(taskHolds('spread-double', facts({ t: t2 }))).toBe(true);
    expect(taskHolds('spread-double', facts({ t: t2 * 1.03 }))).toBe(false);
    expect(taskHolds('spread-double', facts({ t: t2, playing: true }))).toBe(false);
    expect(taskHolds('spread-double', facts({ t: t2, potential: 'harmonic' }))).toBe(false);
  });

  it('narrow-fast: a σ below the baseline and t past 2τ of the new σ', () => {
    expect(taskHolds('narrow-fast', facts({ sigma: 0.5, t: 2 * tauOf(0.5) + 0.02 }))).toBe(true);
    expect(taskHolds('narrow-fast', facts({ sigma: 0.5, t: 0.5 }))).toBe(false);
    expect(taskHolds('narrow-fast', facts({ sigma: 1, t: 10 }))).toBe(false);
  });

  it('ehrenfest-exact, ehrenfest-fails and force-drift read the history and the potential', () => {
    expect(taskHolds('ehrenfest-exact', facts({ potential: 'harmonic', t: 2 * Math.PI, maxGap: 5e-4 }))).toBe(true);
    expect(taskHolds('ehrenfest-exact', facts({ potential: 'harmonic', t: 2, maxGap: 5e-4 }))).toBe(false);
    expect(taskHolds('ehrenfest-exact', facts({ potential: 'quartic', t: 7, maxGap: 5e-4 }))).toBe(false);
    expect(taskHolds('ehrenfest-fails', facts({ potential: 'quartic', sigma: 1, maxGap: 0.3 }))).toBe(true);
    expect(taskHolds('ehrenfest-fails', facts({ potential: 'quartic', sigma: 0.6, maxGap: 0.3 }))).toBe(false);
    expect(taskHolds('ehrenfest-fails', facts({ potential: 'harmonic', sigma: 1, maxGap: 0.3 }))).toBe(false);
    expect(taskHolds('force-drift', facts({ potential: 'force', F: 1, t: 2.02 }))).toBe(true);
    expect(taskHolds('force-drift', facts({ potential: 'force', F: 0, t: 5 }))).toBe(false);
    expect(taskHolds('force-drift', facts({ potential: 'force', F: 1, t: 1.5 }))).toBe(false);
    expect(taskHolds('nonsense', facts())).toBe(false);
  });

  it('the gate: nothing ticks before the learner changes a parameter of the task; a step clears it', () => {
    const gate = new PacketGate();
    const a = params('free');
    gate.step(a);
    expect(gate.allows('spread-double', a)).toBe(false);
    const b = { ...a, sigma: 0.6 };
    gate.learner(a, b);
    expect(gate.allows('spread-double', b)).toBe(true);
    expect(gate.allows('narrow-fast', b)).toBe(true);
    expect(gate.allows('force-drift', b)).toBe(false);
    expect(gate.allows('ehrenfest-exact', b)).toBe(false);
    // back to the value the baseline had: does not count
    expect(gate.allows('spread-double', a)).toBe(false);
    // a step sets σ = 0.6: the learner's earlier change no longer counts, and the step's own value does not tick
    gate.step(b);
    expect(gate.allows('spread-double', b)).toBe(false);
    gate.learner(b, { ...b, x0: 1 });
    expect(gate.allows('ehrenfest-exact', { ...b, x0: 1 })).toBe(true);
    expect(gate.allows('spread-double', { ...b, x0: 1 })).toBe(false);
    gate.reset();
    expect(gate.allows('ehrenfest-exact', { ...b, x0: 1 })).toBe(false);
  });
});
