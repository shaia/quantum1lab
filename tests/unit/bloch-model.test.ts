import { describe, expect, it } from 'vitest';
import { blochVector, densityMatrix, sigmaX, spinState, uncertainty } from '~/physics/linalg';
import {
  DEFAULT_VIEW,
  dirOf,
  drawnSense,
  evolvedBloch,
  initialFromCurrent,
  orbit,
  pixelArea,
  project,
  readouts,
  TaskGate,
  taskDone,
  toPixels,
  unproject,
  type Physics,
  type Vec3,
} from '~/sims/bloch-model';

const base: Physics = { mode: 'state', theta: 1, phi: 0.7, r: 1, fieldTheta: 0, omega: 1, t: 0 };
const close = (a: Vec3, b: Vec3, tol = 1e-12) => a.forEach((x, i) => expect(Math.abs(x - b[i]!)).toBeLessThan(tol));

describe('Bloch vector and read-outs against the engine', () => {
  it('the vector of cos(θ/2)|+⟩ + e^{iφ}sin(θ/2)|−⟩ is (sinθcosφ, sinθsinφ, cosθ)', () => {
    close(readouts(base, null).v, dirOf(1, 0.7));
  });
  it('P(+n̂) = (1 + n̂·r)/2 along the axis and along z without one', () => {
    const along = readouts(base, { theta: 1, phi: 0.7 });
    expect(along.Pplus).toBeCloseTo(1, 12);
    expect(along.Pminus).toBeCloseTo(0, 12);
    expect(readouts(base, null).Pplus).toBeCloseTo((1 + Math.cos(1)) / 2, 12);
  });
  it('the purity of a mixed state is (1 + r²)/2', () => {
    expect(readouts({ ...base, mode: 'mixed', r: 0.6 }, null).purity).toBeCloseTo(0.68, 12);
    expect(readouts({ ...base, mode: 'mixed', r: 0 }, null).purity).toBeCloseTo(0.5, 12);
  });
});

describe('Robertson: ΔSx·ΔSy never below ½|⟨[Sx,Sy]⟩| = |⟨Sz⟩| (units (ħ/2)²)', () => {
  it('matches the engine uncertainty of a pure state and is never below the bound', () => {
    let worst = Infinity;
    let worstEngine = 0;
    for (let i = 0; i <= 36; i++) {
      for (let j = 0; j < 72; j++) {
        const theta = (Math.PI * i) / 36;
        const phi = (2 * Math.PI * j) / 72;
        const ro = readouts({ ...base, theta, phi }, null);
        worst = Math.min(worst, ro.uncert - ro.bound);
        const psi = spinState(theta, phi);
        // the engine's ΔSx in units ħ/2 is Δσx
        const eng = uncertainty(sigmaX(), psi) * uncertaintyY(psi);
        worstEngine = Math.max(worstEngine, Math.abs(eng - ro.uncert) * (ro.uncert > 0.02 ? 1 : 0));
      }
    }
    expect(worst).toBeGreaterThanOrEqual(0);
    expect(worstEngine).toBeLessThan(1e-9);
  });
  it('mixed states never fall below the bound either, and equality holds on a coordinate plane', () => {
    let worst = Infinity;
    for (let k = 0; k <= 10; k++) {
      for (let i = 0; i <= 20; i++) {
        for (let j = 0; j < 24; j++) {
          const ro = readouts({ ...base, mode: 'mixed', r: k / 10, theta: (Math.PI * i) / 20, phi: (2 * Math.PI * j) / 24 }, null);
          worst = Math.min(worst, ro.uncert - ro.bound);
        }
      }
    }
    expect(worst).toBeGreaterThanOrEqual(0);
    const eq = readouts({ ...base, theta: 1, phi: 0 }, null);
    expect(eq.uncert).toBeCloseTo(eq.bound, 12);
  });
});

function uncertaintyY(psi: ReturnType<typeof spinState>): number {
  // Δσy from the engine's expectation values: sqrt(1 − ⟨σy⟩²)
  const y = blochVector(densityMatrix(psi))[1];
  return Math.sqrt(1 - y * y);
}

describe('precession: e^{−iHt/ħ}, H = ω n̂_B·Ŝ', () => {
  it('about +z with ω > 0 the vector goes x → y (counter-clockwise seen from +z)', () => {
    const v = evolvedBloch(Math.PI / 2, 0, 0, 1, 0.1);
    expect(v[0]).toBeCloseTo(Math.cos(0.1), 12);
    expect(v[1]).toBeCloseTo(Math.sin(0.1), 12);
    expect(v[2]).toBeCloseTo(0, 12);
  });
  it('is a right-handed rotation by ωt about the field direction (Rodrigues)', () => {
    const theta = 0.9;
    const phi = 2.1;
    const fieldTheta = 0.8;
    const omega = 1.7;
    const t = 1.3;
    const n = dirOf(fieldTheta, 0);
    const v0 = dirOf(theta, phi);
    const ang = omega * t;
    const c = Math.cos(ang);
    const s = Math.sin(ang);
    const nxv: Vec3 = [n[1] * v0[2] - n[2] * v0[1], n[2] * v0[0] - n[0] * v0[2], n[0] * v0[1] - n[1] * v0[0]];
    const nv = n[0] * v0[0] + n[1] * v0[1] + n[2] * v0[2];
    const rod: Vec3 = [0, 1, 2].map((i) => v0[i]! * c + nxv[i]! * s + n[i]! * nv * (1 - c)) as Vec3;
    close(evolvedBloch(theta, phi, fieldTheta, omega, t), rod, 1e-10);
  });
  it('the orbit closes after one period 2π/ω and keeps the angle to the field', () => {
    const m: Physics = { ...base, mode: 'precess', theta: 0.5, phi: 0, fieldTheta: 0.9, omega: 2 };
    const o = orbit(m, 48);
    close(o[0]!, o[48]!, 1e-10);
    const nb = dirOf(0.9, 0);
    const c0 = o[0]![0] * nb[0] + o[0]![1] * nb[1] + o[0]![2] * nb[2];
    for (const p of o) expect(p[0] * nb[0] + p[1] * nb[1] + p[2] * nb[2]).toBeCloseTo(c0, 10);
  });
  it('dragging the tip while precessing keeps the tip where it was dropped', () => {
    const m: Physics = { ...base, mode: 'precess', theta: 0.5, phi: 0.3, fieldTheta: 0.9, omega: 1.4, t: 2.2 };
    const target = dirOf(1.1, 4.0);
    const init = initialFromCurrent(m, target);
    close(evolvedBloch(init.theta, init.phi, m.fieldTheta, m.omega, m.t), target, 1e-10);
  });
});

describe('the drawn sense of rotation matches the engine', () => {
  // a view from above (el > 0) sees +z toward the viewer: x → y is counter-clockwise on the screen
  const m: Physics = { ...base, mode: 'precess', theta: Math.PI / 2, phi: 0, fieldTheta: 0, omega: 1 };

  it('the engine step goes x → y, and the projected points of the engine orbit turn counter-clockwise (ω > 0)', () => {
    const v = evolvedBloch(m.theta, m.phi, 0, 1, 0.05);
    expect(v[1]).toBeGreaterThan(0);
    expect(drawnSense(m, DEFAULT_VIEW)).toBe('ccw');
    expect(drawnSense(m, { az: 1.1, el: 0.9 })).toBe('ccw');
    expect(drawnSense(m, { az: -2, el: 0.2 })).toBe('ccw');
  });
  it('from above in plan view x points right, y up on the screen, so x → y is a quarter turn counter-clockwise', () => {
    const view = { az: 0, el: Math.PI / 2 - 1e-9 };
    const x = project(view, [1, 0, 0]);
    const y = project(view, [0, 1, 0]);
    // viewer on +z with az = 0: screen right = +y, screen up = −x, so look at the angle swept going x → y instead
    const ang = (p: { x: number; y: number }) => Math.atan2(p.y, p.x);
    let d = ang(y) - ang(x);
    d = Math.atan2(Math.sin(d), Math.cos(d));
    expect(d).toBeGreaterThan(0);
    expect(d).toBeCloseTo(Math.PI / 2, 6);
  });
  it('seen from below (el < 0) the same motion is clockwise; ω < 0 is not offered but the area flips with the view', () => {
    expect(drawnSense(m, { az: 0.3, el: -0.5 })).toBe('cw');
  });
  it('a tilted field turns the tip counter-clockwise seen from the tip of the field, as the right-hand rule says', () => {
    const t: Physics = { ...m, fieldTheta: Math.PI / 2, theta: 0, phi: 0 };
    // seen from +x (az = 0, el = 0) the orbit about x of a spin starting at +z goes z → −y: viewed from +x with the
    // screen's right = +y and up = +z that is counter-clockwise (z up, then toward −y = left)
    expect(drawnSense(t, { az: 0, el: 0.001 })).toBe('ccw');
  });
  it('the pixel area helper has the sign convention of canvas y (down)', () => {
    const ccw = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 1, y: -1 },
      { x: 0, y: -1 },
    ];
    expect(pixelArea(ccw)).toBeLessThan(0);
  });
});

describe('projection', () => {
  it('is orthographic and orthonormal: unproject undoes toPixels on the near side', () => {
    const view = { az: 0.4, el: 0.6 };
    const p = dirOf(1.1, 2.2);
    const s = project(view, p);
    close(unproject(view, s.x, s.y, s.depth >= 0), p, 1e-12);
    const px = toPixels(view, p, 100, 80, 50);
    expect(px.x).toBeCloseTo(100 + 50 * s.x, 12);
    expect(px.y).toBeCloseTo(80 - 50 * s.y, 12);
  });
  it('a point outside the disc goes to the rim', () => {
    const q = unproject(DEFAULT_VIEW, 3, 4, true);
    const s = project(DEFAULT_VIEW, q);
    expect(Math.hypot(s.x, s.y)).toBeCloseTo(1, 12);
    expect(Math.abs(s.depth)).toBeLessThan(1e-12);
  });
});

describe('tasks', () => {
  const T = (m: Partial<Physics>, axis = null as null) => {
    const mm = { ...base, ...m };
    return (id: string) => taskDone(id, mm, readouts(mm, axis));
  };
  it('equator: P(+z) = 0.5 ± 0.01', () => {
    expect(T({ theta: Math.PI / 2 })('equator')).toBe(true);
    expect(T({ theta: Math.PI / 2 + 0.03 })('equator')).toBe(false);
  });
  it('along-x: within 2°', () => {
    expect(T({ theta: Math.PI / 2, phi: 0.03 })('along-x')).toBe(true);
    expect(T({ theta: Math.PI / 2, phi: 0.05 })('along-x')).toBe(false);
  });
  it('robertson-equal: equality on the xz-plane with ⟨Sz⟩ ≠ 0, not at the equator', () => {
    expect(T({ theta: 1, phi: 0 })('robertson-equal')).toBe(true);
    expect(T({ theta: 1, phi: 0.6 })('robertson-equal')).toBe(false);
    expect(T({ theta: Math.PI / 2, phi: 0 })('robertson-equal')).toBe(false);
    // near a pole the equality is trivial and does not count
    expect(T({ theta: (10 * Math.PI) / 180, phi: (20 * Math.PI) / 180 })('robertson-equal')).toBe(false);
    expect(T({ theta: (170 * Math.PI) / 180, phi: (300 * Math.PI) / 180 })('robertson-equal')).toBe(false);
    // the points the e2e spec visits before the equality
    for (const [th, ph] of [[90, 45], [120, 200], [57, 130]]) {
      expect(T({ theta: (th * Math.PI) / 180, phi: (ph * Math.PI) / 180 })('robertson-equal')).toBe(false);
    }
  });
  it('full-flip: a tilted field and P(−z) > 0.99', () => {
    const flipped = T({ mode: 'precess', theta: 0, fieldTheta: Math.PI / 2, t: Math.PI });
    expect(flipped('full-flip')).toBe(true);
    expect(T({ mode: 'precess', theta: 0, fieldTheta: 0, t: Math.PI })('full-flip')).toBe(false);
    expect(T({ mode: 'precess', theta: 0, fieldTheta: Math.PI / 2, t: 1 })('full-flip')).toBe(false);
  });
  it('maximally-mixed: r < 0.02', () => {
    expect(T({ mode: 'mixed', r: 0.01 })('maximally-mixed')).toBe(true);
    expect(T({ mode: 'mixed', r: 0.05 })('maximally-mixed')).toBe(false);
  });
});

describe('task gate: a step, play, or time never ticks a task', () => {
  const ticks = (gate: TaskGate, id: string, m: Physics) => gate.allows(id, m) && taskDone(id, m, readouts(m, null));

  it('a step sets |+x⟩, the learner presses play: along-x does not tick, even though the vector is on +x', () => {
    const gate = new TaskGate();
    const stepped: Physics = { ...base, mode: 'precess', theta: Math.PI / 2, phi: 0, fieldTheta: 0, omega: 1, t: 0 };
    gate.step(stepped);
    // play changes no parameter: the gate sees none and time advancing leaves the angles as they are
    for (const t of [0, 0.02, 0.5]) expect(ticks(gate, 'along-x', { ...stepped, t })).toBe(false);
    expect(taskDone('along-x', stepped, readouts(stepped, null))).toBe(true);
  });

  it('a step sets θ_B = 90°, play alone gives no flip tick; after the learner changes θ_B the flip ticks', () => {
    const gate = new TaskGate();
    const stepped: Physics = { ...base, mode: 'precess', theta: 0, phi: 0, fieldTheta: Math.PI / 2, omega: 1, t: 0 };
    gate.step(stepped);
    const flipped = { ...stepped, t: Math.PI };
    expect(taskDone('full-flip', flipped, readouts(flipped, null))).toBe(true);
    expect(ticks(gate, 'full-flip', flipped)).toBe(false);
    const learner: Physics = { ...stepped, fieldTheta: (88 * Math.PI) / 180 };
    gate.learner(stepped, learner);
    expect(ticks(gate, 'full-flip', { ...learner, t: 1 })).toBe(false);
    expect(ticks(gate, 'full-flip', { ...learner, t: Math.PI })).toBe(true);
  });

  it('a change of an unrelated parameter does not arm a task, and moving back to the step value does not tick', () => {
    const gate = new TaskGate();
    const stepped: Physics = { ...base, mode: 'precess', theta: 0, phi: 0, fieldTheta: Math.PI / 2, omega: 1, t: 0 };
    gate.step(stepped);
    const moved = { ...stepped, phi: 1 };
    gate.learner(stepped, moved);
    expect(ticks(gate, 'full-flip', { ...moved, t: Math.PI })).toBe(false);
    const away = { ...stepped, omega: 2 };
    gate.learner(moved, away);
    gate.learner(away, stepped);
    expect(ticks(gate, 'full-flip', { ...stepped, t: Math.PI })).toBe(false);
  });
});
