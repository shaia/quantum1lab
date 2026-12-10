import { describe, expect, it } from 'vitest';
import {
  FKINDS,
  PRESETS,
  TaskGate,
  clampInterval,
  densityRaw,
  integrate,
  moments,
  psiRaw,
  rawProb,
  readouts,
  taskDone,
  type Params,
  type Preset,
  type State,
} from '~/sims/wavefunctionview-model';

const P = (preset: Preset, sigma = 1, x0 = 0, k0 = 2, sep = 4): Params => ({ preset, sigma, x0, k0, sep });
const S = (p: Params, over: Partial<State> = {}): State => ({ ...p, a: -1, b: 1, show: 'both', normalise: true, f: 'x2', ...over });
const rel = (x: number, y: number) => Math.abs(x - y) / Math.abs(y);

describe('norm, mean and Δx against the closed forms', () => {
  it('gaussian: N = σ√2π, ⟨x⟩ = x₀, Δx = σ', () => {
    for (const sigma of [0.3, 1, 2]) {
      const m = moments(P('gaussian', sigma, 1.3));
      expect(rel(m.N, sigma * Math.sqrt(2 * Math.PI))).toBeLessThan(1e-10);
      expect(Math.abs(m.mean - 1.3)).toBeLessThan(1e-10);
      expect(rel(m.dx, sigma)).toBeLessThan(1e-10);
      expect(rel(m.f.x2, sigma * sigma + 1.3 * 1.3)).toBeLessThan(1e-10);
    }
  });
  it('box: N = 2σ√3, Δx = σ', () => {
    for (const sigma of [0.3, 0.77, 2]) {
      const m = moments(P('box', sigma, -0.4));
      expect(rel(m.N, 2 * sigma * Math.sqrt(3))).toBeLessThan(1e-10);
      expect(rel(m.dx, sigma)).toBeLessThan(1e-10);
    }
  });
  it('exp-abs: N = σ√2, Δx = σ', () => {
    for (const sigma of [0.3, 1, 2]) {
      const m = moments(P('exp-abs', sigma));
      expect(rel(m.N, sigma * Math.SQRT2)).toBeLessThan(1e-9);
      expect(rel(m.dx, sigma)).toBeLessThan(1e-9);
    }
  });
  it('two-bumps: N and Δx include the interference term', () => {
    for (const [sigma, sep] of [[0.5, 3], [1, 4], [1.5, 0.5]] as const) {
      const m = moments(P('two-bumps', sigma, 0, 2, sep));
      const e = Math.exp(-(sep * sep) / (8 * sigma * sigma));
      const n = sigma * Math.sqrt(2 * Math.PI) * (2 + 2 * e);
      const var2 = (sigma * Math.sqrt(2 * Math.PI) * (2 * (sigma * sigma + (sep / 2) ** 2) + 2 * e * sigma * sigma)) / n;
      expect(rel(m.N, n)).toBeLessThan(1e-10);
      expect(Math.abs(m.mean)).toBeLessThan(1e-10);
      expect(rel(m.dx, Math.sqrt(var2))).toBeLessThan(1e-9);
    }
  });
});

describe('the phase twist leaves |ψ|² alone', () => {
  it('|ψ|² and every read-out are independent of k₀, while Re ψ and Im ψ change', () => {
    const base = P('phase-twist', 0.8, 0.5, 0);
    const mb = moments(base);
    let worst = 0;
    let moved = 0;
    for (const k0 of [-5, -1, 0.7, 3, 6]) {
      const p = { ...base, k0 };
      for (let x = -6; x <= 6; x += 0.37) worst = Math.max(worst, Math.abs(densityRaw(p, x) - densityRaw(base, x)));
      moved = Math.max(moved, Math.abs(psiRaw(p, 1.1)[1]));
      const m = moments(p);
      expect(rel(m.N, mb.N)).toBeLessThan(1e-12);
      expect(rel(m.dx, mb.dx)).toBeLessThan(1e-10);
      expect(rawProb(p, -1, 2)).toBeCloseTo(rawProb(base, -1, 2), 12);
    }
    expect(worst).toBeLessThan(1e-14);
    expect(moved).toBeGreaterThan(0.1);
  });
  it('equals the plain gaussian', () => {
    const g = moments(P('gaussian', 0.8, 0.5));
    const t = moments(P('phase-twist', 0.8, 0.5, 4));
    expect(rel(t.N, g.N)).toBeLessThan(1e-12);
  });
});

describe('probability and normalisation', () => {
  it('the normalised state has norm 1 and the probabilities of [−∞, ∞] add to 1', () => {
    for (const preset of PRESETS) {
      const p = P(preset, 0.9, 0.3);
      const m = moments(p);
      const r = readouts(S(p, { a: -8, b: 8 }), m);
      expect(r.norm).toBe(1);
      expect(r.prob).toBeLessThanOrEqual(1 + 1e-12);
      expect(r.prob).toBeGreaterThan(0.97);
    }
  });
  it('the unnormalised state reports N and the constant 1/√N, and a probability that scales by N', () => {
    const p = P('gaussian', 1);
    const m = moments(p);
    const un = readouts(S(p, { normalise: false }), m);
    const no = readouts(S(p), m);
    expect(rel(un.norm, Math.sqrt(2 * Math.PI))).toBeLessThan(1e-10);
    expect(rel(un.nconst, 1 / Math.sqrt(un.norm))).toBeLessThan(1e-12);
    expect(rel(un.prob, no.prob * un.norm)).toBeLessThan(1e-12);
    expect(un.probNormalised).toBeCloseTo(no.prob, 12);
  });
  it('the gaussian probability of ±σ is erf(1/√2) ≈ 0.6827', () => {
    const p = P('gaussian', 1);
    const r = readouts(S(p, { a: -1, b: 1 }), moments(p));
    expect(Math.abs(r.prob - 0.6826894921370859)).toBeLessThan(1e-10);
  });
  it('a symmetric two-bumps state has probability ½ on each side of x₀', () => {
    const p = P('two-bumps', 0.7, 0, 2, 4);
    const r = readouts(S(p, { a: 0, b: 8 }), moments(p));
    expect(Math.abs(r.prob - 0.5)).toBeLessThan(1e-6);
  });
  it('the quadrature integrates a jump exactly when it is a break point', () => {
    expect(integrate((x) => (x < 0.123 ? 1 : 0), -1, 1, [0.123])).toBeCloseTo(1.123, 12);
  });
  it('⟨x²⟩ and the other f read-outs exist for every f', () => {
    const m = moments(P('exp-abs', 1));
    for (const k of FKINDS) expect(Number.isFinite(m.f[k])).toBe(true);
    expect(rel(m.f.x2, 1)).toBeLessThan(1e-9);
  });
});

describe('interval clamping', () => {
  it('keeps a < b by the least gap and inside the window', () => {
    const [a, b] = clampInterval(3, 2, 'a');
    expect(b - a).toBeGreaterThanOrEqual(0.05 - 1e-12);
    expect(a).toBe(3);
    const [c, d] = clampInterval(-20, 20);
    expect([c, d]).toEqual([-8, 8]);
    const [e, f] = clampInterval(7.99, 8.5, 'b');
    expect(f).toBe(8);
    expect(f - e).toBeGreaterThanOrEqual(0.05 - 1e-12);
  });
});

describe('tasks', () => {
  const ctx = (_s: State, prev: State, k0Anchor = 2) => ({ k0Anchor, prev });
  it('half: two-bumps, normalised, probability 0.5 ± 0.01', () => {
    const p = P('two-bumps', 0.7);
    const m = moments(p);
    const yes = S(p, { a: 0, b: 8 });
    expect(taskDone('half', yes, readouts(yes, m), ctx(yes, yes))).toBe(true);
    const no = S(p, { a: -1, b: 1 });
    expect(taskDone('half', no, readouts(no, m), ctx(no, no))).toBe(false);
    const un = S(p, { a: 0, b: 8, normalise: false });
    expect(taskDone('half', un, readouts(un, m), ctx(un, un))).toBe(false);
  });
  it('same-density: phase twist and k₀ moved by at least 1 from the anchor', () => {
    const p = P('phase-twist', 1, 0, 3.5);
    const m = moments(p);
    const s = S(p);
    expect(taskDone('same-density', s, readouts(s, m), ctx(s, s, 2.5))).toBe(true);
    expect(taskDone('same-density', s, readouts(s, m), ctx(s, s, 3))).toBe(false);
    const g = S(P('gaussian', 1, 0, 6));
    expect(taskDone('same-density', g, readouts(g, m), ctx(g, g, 0))).toBe(false);
  });
  it('normalise: only the move from unnormalised to normalised', () => {
    const p = P('gaussian');
    const m = moments(p);
    const off = S(p, { normalise: false });
    const on = S(p);
    expect(taskDone('normalise', on, readouts(on, m), ctx(on, off))).toBe(true);
    expect(taskDone('normalise', off, readouts(off, m), ctx(off, on))).toBe(false);
    expect(taskDone('normalise', on, readouts(on, m), ctx(on, on))).toBe(false);
  });
});

describe('TaskGate', () => {
  const p = P('two-bumps', 0.7);
  const at = (a: number, b: number) => S(p, { a, b });
  it('needs the learner to touch the group', () => {
    const g = new TaskGate();
    expect(g.allows('half', at(0, 8))).toBe(false);
    g.learner(at(-1, 1), at(0, 8));
    expect(g.allows('half', at(0, 8))).toBe(true);
    expect(g.allows('normalise', at(0, 8))).toBe(false);
  });
  it('a step clears it and blocks the state the step set', () => {
    const g = new TaskGate();
    g.learner(at(-1, 1), at(0, 8));
    g.step(at(0, 8));
    expect(g.allows('half', at(0, 8))).toBe(false);
    g.learner(at(0, 8), at(0.5, 8));
    expect(g.allows('half', at(0.5, 8))).toBe(true);
    expect(g.allows('half', at(0, 8))).toBe(false);
    g.reset();
    expect(g.allows('half', at(0.5, 8))).toBe(false);
  });
});
