import { describe, expect, it } from 'vitest';
import * as C from '~/physics/complex';
import {
  PRESETS,
  anglesOfKet,
  applyTo,
  commNorm,
  commonEigenbasis,
  conjugate,
  degenerateEntries,
  det2,
  eigenInfo,
  fEntrywise,
  fSpectral,
  flowLayout,
  hermParamsOf,
  hermitianFrom,
  inner,
  ketOf,
  norm2,
  presetEntries,
  properties,
  readouts,
  rotationU,
  spectralTerms,
  taskDone,
  tr2,
  distance,
  type Entries,
  type PresetId,
  type State,
} from '~/sims/matrix2-model';

const c = (re: number, im = 0) => ({ re, im });
const near = (a: C.Complex, b: C.Complex, tol = 1e-12) => expect(C.abs(C.sub(a, b))).toBeLessThan(tol);
const nearE = (a: Entries, b: Entries, tol = 1e-12) => expect(distance(a, b)).toBeLessThan(tol);

/** [herm, unit, proj] */
const BADGES: Record<PresetId, [boolean, boolean, boolean]> = {
  'pauli-x': [true, true, false],
  'pauli-y': [true, true, false],
  'pauli-z': [true, true, false],
  hadamard: [true, true, false],
  rotation: [false, true, false],
  projector: [true, false, true],
  degenerate: [true, false, false],
  'non-normal': [false, false, false],
  'custom-hermitian': [true, false, false],
};

describe('badges: Hermitian, unitary, projector', () => {
  it.each(PRESETS)('%s', (id) => {
    const p = properties(presetEntries(id));
    expect([p.herm, p.unit, p.proj]).toEqual(BADGES[id]);
  });
  it('a failing property names its check, a holding one names none', () => {
    const p = properties(presetEntries('non-normal'));
    expect(p.hermFail).toBe('A₁₂ ≠ A₂₁*');
    expect(p.unitFail).toBe('A†A ≠ 1');
    expect(p.projFail).toBe('A ≠ A†');
    expect(properties(presetEntries('pauli-x')).hermFail).toBeNull();
    expect(properties(presetEntries('degenerate')).projFail).toBe('A² ≠ A');
    expect(properties([c(1, 0.5), c(0), c(0), c(1)]).hermFail).toBe('Im A₁₁ ≠ 0');
  });
  it('the degenerate preset at s = 0 is 2·1: Hermitian, not unitary, not a projector', () => {
    const p = properties(degenerateEntries(0));
    expect([p.herm, p.unit, p.proj]).toEqual([true, false, false]);
  });
});

describe('Hermitian presets: real eigenvalues, orthogonal eigenvectors', () => {
  const herm = PRESETS.filter((id) => BADGES[id][0]);
  it.each(herm)('%s', (id) => {
    const e = presetEntries(id);
    const info = eigenInfo(e);
    expect(info.hermitian).toBe(true);
    expect(info.real).toBe(true);
    expect(info.overlap).toBeLessThan(1e-12);
    for (const k of [0, 1]) {
      // A v = λ v
      const av = applyTo(e, info.vectors[k]!);
      const lv: [C.Complex, C.Complex] = [C.mul(info.values[k]!, info.vectors[k]![0]), C.mul(info.values[k]!, info.vectors[k]![1])];
      near(av[0], lv[0]);
      near(av[1], lv[1]);
      expect(norm2(info.vectors[k]!)).toBeCloseTo(1, 12);
    }
    // tr = sum, det = product
    near(info.values[0], info.values[0]);
    near(C.add(info.values[0], info.values[1]), tr2(e));
    near(C.mul(info.values[0], info.values[1]), det2(e));
  });
  it('the known spectra', () => {
    expect(eigenInfo(presetEntries('pauli-y')).values.map((z) => z.re)).toEqual([-1, 1].map((x) => expect.closeTo(x, 12)));
    expect(eigenInfo(presetEntries('projector')).values.map((z) => z.re)).toEqual([expect.closeTo(0, 12), expect.closeTo(1, 12)]);
    expect(eigenInfo(presetEntries('degenerate')).values.map((z) => z.re)).toEqual([expect.closeTo(2, 12), expect.closeTo(3, 12)]);
  });
  it('s = 0: the two eigenvalues coincide and every ket is an eigenvector', () => {
    const e = degenerateEntries(0);
    const info = eigenInfo(e);
    expect(info.degenerate).toBe(true);
    for (const [th, ph] of [[0.3, 1.1], [2.2, 4], [1.4, 0.2]]) {
      const k = ketOf(th!, ph!);
      const ak = applyTo(e, k);
      near(ak[0], C.scale(k[0], 2));
      near(ak[1], C.scale(k[1], 2));
    }
  });
});

describe('rotation preset: complex eigenvalues e^{±iπ/3}', () => {
  const info = eigenInfo(presetEntries('rotation'));
  it('eigenvalues are cos θ ± i sin θ, not real', () => {
    expect(info.hermitian).toBe(false);
    expect(info.real).toBe(false);
    const w = [info.values[0], info.values[1]].sort((a, b) => a.im - b.im);
    near(w[0]!, c(Math.cos(Math.PI / 3), -Math.sin(Math.PI / 3)));
    near(w[1]!, c(Math.cos(Math.PI / 3), Math.sin(Math.PI / 3)));
    expect(C.abs(info.values[0])).toBeCloseTo(1, 12);
  });
  it('A v = λ v for both, and a real rotation is normal: its eigenvectors are orthogonal', () => {
    const e = presetEntries('rotation');
    for (const k of [0, 1]) {
      const av = applyTo(e, info.vectors[k]!);
      near(av[0], C.mul(info.values[k]!, info.vectors[k]![0]));
      near(av[1], C.mul(info.values[k]!, info.vectors[k]![1]));
    }
    expect(info.overlap).toBeLessThan(1e-12);
    near(C.add(info.values[0], info.values[1]), tr2(e));
    near(C.mul(info.values[0], info.values[1]), det2(e));
  });
});

describe('non-normal preset: eigenvectors are not orthogonal', () => {
  const e = presetEntries('non-normal');
  const info = eigenInfo(e);
  it('real eigenvalues 1 and 2, overlap 1/√2', () => {
    expect(info.real).toBe(true);
    expect(info.values[0].re).toBeCloseTo(1, 12);
    expect(info.values[1].re).toBeCloseTo(2, 12);
    expect(info.overlap).toBeCloseTo(Math.SQRT1_2, 12);
    for (const k of [0, 1]) {
      const av = applyTo(e, info.vectors[k]!);
      near(av[0], C.mul(info.values[k]!, info.vectors[k]![0]));
      near(av[1], C.mul(info.values[k]!, info.vectors[k]![1]));
    }
  });
  it('the biorthogonal projectors still resolve A, but are not Hermitian', () => {
    const terms = spectralTerms(e)!;
    expect(terms).toHaveLength(2);
    const sum: Entries = [0, 1, 2, 3].map((k) => C.add(C.mul(terms[0]!.value, terms[0]!.P[k]!), C.mul(terms[1]!.value, terms[1]!.P[k]!))) as Entries;
    nearE(sum, e);
    expect(properties(terms[0]!.P).herm).toBe(false);
  });
  it('a Jordan block has one eigenvector and no spectral decomposition', () => {
    const jordan: Entries = [c(2), c(1), c(0), c(2)];
    const j = eigenInfo(jordan);
    expect(j.defective).toBe(true);
    expect(j.overlap).toBeCloseTo(1, 12);
    expect(spectralTerms(jordan, j)).toBeNull();
  });
});

describe('f(A) from the spectral decomposition, not entry by entry', () => {
  const sx = presetEntries('pauli-x');
  it('for Hermitian A the projectors are |v⟩⟨v| and resolve the identity and A', () => {
    const e = presetEntries('hadamard');
    const terms = spectralTerms(e)!;
    const sumP: Entries = [0, 1, 2, 3].map((k) => C.add(terms[0]!.P[k]!, terms[1]!.P[k]!)) as Entries;
    nearE(sumP, [c(1), c(0), c(0), c(1)]);
    const info = eigenInfo(e);
    // P₂ = |v₂⟩⟨v₂| (ascending order: terms[1] belongs to the larger eigenvalue)
    const v = info.vectors[1];
    const outer: Entries = [C.mul(v[0], C.conj(v[0])), C.mul(v[0], C.conj(v[1])), C.mul(v[1], C.conj(v[0])), C.mul(v[1], C.conj(v[1]))];
    nearE(terms[1]!.P, outer);
  });
  it('e^{iθσx} = cos θ + i sin θ σx', () => {
    for (const th of [0.3, 1, 2.5]) {
      const f = fSpectral(sx, 'exp', th)!;
      const expected: Entries = [c(Math.cos(th)), c(0, Math.sin(th)), c(0, Math.sin(th)), c(Math.cos(th))];
      nearE(f, expected);
    }
  });
  it('the entry-wise exp of σx is a different matrix: e⁰ = 1 on the diagonal, e^{iθ} off it', () => {
    const th = 1;
    const spec = fSpectral(sx, 'exp', th)!;
    const ent = fEntrywise(sx, 'exp', th);
    near(ent[0], c(1));
    near(ent[1], c(Math.cos(th), Math.sin(th)));
    expect(distance(spec, ent)).toBeGreaterThan(0.5);
    // the entry-wise matrix is not even unitary; the spectral one is
    expect(properties(spec).unit).toBe(true);
    expect(properties(ent).unit).toBe(false);
  });
  it('A² from the spectrum is the matrix product; entry-wise squaring is not', () => {
    for (const id of ['hadamard', 'pauli-y', 'projector', 'custom-hermitian'] as PresetId[]) {
      const e = presetEntries(id);
      const spec = fSpectral(e, 'square', 0)!;
      const prod = applyTo;
      expect(prod).toBeDefined();
      const m: Entries = [
        C.add(C.mul(e[0], e[0]), C.mul(e[1], e[2])),
        C.add(C.mul(e[0], e[1]), C.mul(e[1], e[3])),
        C.add(C.mul(e[2], e[0]), C.mul(e[3], e[2])),
        C.add(C.mul(e[2], e[1]), C.mul(e[3], e[3])),
      ];
      nearE(spec, m, 1e-12);
    }
    expect(distance(fSpectral(presetEntries('hadamard'), 'square', 0)!, fEntrywise(presetEntries('hadamard'), 'square', 0))).toBeGreaterThan(0.5);
  });
  it('√A: (√A)² = A for a non-negative A, and undefined for a negative eigenvalue', () => {
    const p = presetEntries('degenerate');
    const r = fSpectral(p, 'sqrt', 0)!;
    const rr: Entries = [
      C.add(C.mul(r[0], r[0]), C.mul(r[1], r[2])),
      C.add(C.mul(r[0], r[1]), C.mul(r[1], r[3])),
      C.add(C.mul(r[2], r[0]), C.mul(r[3], r[2])),
      C.add(C.mul(r[2], r[1]), C.mul(r[3], r[3])),
    ];
    nearE(rr, p, 1e-12);
    expect(fSpectral(presetEntries('pauli-x'), 'sqrt', 0)).toBeNull();
  });
  it('f(A) of a non-Hermitian matrix is not offered', () => {
    expect(fSpectral(presetEntries('rotation'), 'exp', 1)).toBeNull();
  });
  it('for a diagonal A, squaring entry by entry agrees with f(A) but exp does not (e⁰ = 1 off the diagonal)', () => {
    const d = presetEntries('pauli-z');
    nearE(fSpectral(d, 'square', 0)!, fEntrywise(d, 'square', 0));
    expect(distance(fSpectral(d, 'exp', 0.7)!, fEntrywise(d, 'exp', 0.7))).toBeGreaterThan(1);
  });
});

describe('commutation and the common eigenbasis', () => {
  const sx = presetEntries('pauli-x');
  it('‖[σx, σz]‖ = 2√2, and no common eigenbasis', () => {
    expect(commNorm(sx, presetEntries('pauli-z'))).toBeCloseTo(2 * Math.SQRT2, 12);
    expect(commonEigenbasis(sx, presetEntries('pauli-z'))).toBeNull();
  });
  it('B = a + b·n̂ along the axis of A: ‖[A,B]‖ = 0 and the eigenvectors of A are eigenvectors of B', () => {
    const A = presetEntries('hadamard');
    const n = Math.SQRT1_2;
    const B = hermitianFrom({ a: 0.7, bx: 2 * n, by: 0, bz: 2 * n });
    expect(commNorm(A, B)).toBeLessThan(1e-12);
    const cb = commonEigenbasis(A, B)!;
    expect(cb).not.toBeNull();
    for (const k of [0, 1]) {
      const bv = applyTo(B, cb.vectors[k]!);
      near(bv[0], C.scale(cb.vectors[k]![0], cb.b[k]!), 1e-12);
      near(bv[1], C.scale(cb.vectors[k]![1], cb.b[k]!), 1e-12);
      const av = applyTo(A, cb.vectors[k]!);
      near(av[0], C.scale(cb.vectors[k]![0], cb.a[k]!), 1e-12);
    }
    // B has eigenvalues 0.7 ± 2 and the pair (a_k, b_k) is matched
    expect(Math.abs(cb.b[0]! - cb.b[1]!)).toBeCloseTo(4, 12);
  });
  it('A a multiple of 1: the common basis is the eigenbasis of B', () => {
    const cb = commonEigenbasis(degenerateEntries(0), presetEntries('pauli-y'))!;
    expect(cb).not.toBeNull();
    expect(cb.a[0]).toBeCloseTo(2, 12);
    expect(Math.abs(cb.b[0]! - cb.b[1]!)).toBeCloseTo(2, 12);
  });
  it('a function of A commutes with A (A² and A)', () => {
    const A = presetEntries('custom-hermitian');
    const A2 = fSpectral(A, 'square', 0)!;
    expect(commNorm(A, A2)).toBeLessThan(1e-12);
  });
});

describe('tr and det are invariant under A ↦ U†AU', () => {
  const samples: Entries[] = [
    presetEntries('custom-hermitian'),
    presetEntries('rotation'),
    presetEntries('non-normal'),
    [c(0.3, 0.2), c(-1, 0.4), c(0.9, -0.7), c(2, -1)],
  ];
  it('for a range of (χ, γ), also for non-Hermitian A', () => {
    for (const a of samples) {
      for (const [chi, gamma] of [[0, 0], [0.7, 0], [1.9, 2.3], [Math.PI, 5.1], [2.4, 0.4]]) {
        const u = rotationU(chi!, gamma!);
        expect(properties(u).unit).toBe(true);
        const ap = conjugate(a, u);
        near(tr2(ap), tr2(a), 1e-12);
        near(det2(ap), det2(a), 1e-12);
      }
    }
  });
  it('the eigenvalues are invariant too, and a Hermitian matrix stays Hermitian', () => {
    const a = presetEntries('custom-hermitian');
    const ap = conjugate(a, rotationU(1.3, 0.8));
    expect(properties(ap).herm).toBe(true);
    const e0 = eigenInfo(a).values;
    const e1 = eigenInfo(ap).values;
    expect(e1[0].re).toBeCloseTo(e0[0].re, 12);
    expect(e1[1].re).toBeCloseTo(e0[1].re, 12);
  });
  it('a basis change can diagonalise: R_z(γ)R_y(χ) takes σx to the diagonal at the right angle', () => {
    const ap = conjugate(presetEntries('pauli-x'), rotationU(Math.PI / 2, 0));
    near(ap[1], c(0), 1e-12);
    near(ap[2], c(0), 1e-12);
    expect(Math.abs(ap[0].re)).toBeCloseTo(1, 12);
  });
});

describe('Hermitian parametrisation and kets', () => {
  it('a·1 + b·σ round-trips', () => {
    const h = { a: 0.4, bx: -0.3, by: 0.8, bz: 0.25 };
    const back = hermParamsOf(hermitianFrom(h))!;
    expect(back.a).toBeCloseTo(h.a, 12);
    expect(back.bx).toBeCloseTo(h.bx, 12);
    expect(back.by).toBeCloseTo(h.by, 12);
    expect(back.bz).toBeCloseTo(h.bz, 12);
    expect(hermParamsOf(presetEntries('rotation'))).toBeNull();
  });
  it('eigenvalues of a·1 + b·σ are a ± |b|', () => {
    const v = eigenInfo(hermitianFrom({ a: 2, bx: 1, by: 0, bz: 0 })).values;
    expect(v[0].re).toBeCloseTo(1, 12);
    expect(v[1].re).toBeCloseTo(3, 12);
  });
  it('the input ket is normalised, and (θ, φ) round-trips', () => {
    const k = ketOf(1.1, 2.2);
    expect(norm2(k)).toBeCloseTo(1, 12);
    const a = anglesOfKet(k);
    expect(a.theta).toBeCloseTo(1.1, 12);
    expect(a.phi).toBeCloseTo(2.2, 12);
    expect(C.abs(inner(k, k))).toBeCloseTo(1, 12);
  });
  it('a unitary keeps the norm, a Hermitian projector shortens it', () => {
    const s: State = baseState('hadamard');
    expect(readouts(s).normOut).toBeCloseTo(1, 12);
    expect(readouts({ ...s, A: presetEntries('projector'), preset: 'projector' }).normOut).toBeLessThan(1);
  });
});

function baseState(id: PresetId): State {
  return {
    mode: 'action',
    preset: id,
    A: presetEntries(id),
    h: { a: 1.5, bx: 0.5, by: 0.3, bz: 0.4 },
    s: 1,
    theta: 1,
    phi: 0.5,
    B: { a: 0, bx: 0, by: 0, bz: 1 },
    fn: 'exp',
    fTheta: 1,
    chi: 0,
    gamma: 0,
  };
}

describe('task predicates', () => {
  const t = (id: string, s: State) => taskDone(id, s, readouts(s));
  it('make-hermitian: only after the learner edited an entry (free) and the matrix is Hermitian', () => {
    const s = baseState('rotation');
    expect(t('make-hermitian', s)).toBe(false);
    expect(t('make-hermitian', { ...baseState('pauli-x'), preset: 'free' })).toBe(true);
    expect(t('make-hermitian', { ...baseState('pauli-x'), preset: 'pauli-x' })).toBe(false);
    expect(t('make-hermitian', { ...baseState('pauli-x'), preset: 'free', A: [c(0), c(0), c(0), c(0)] })).toBe(false);
  });
  it('real-eigen: eigenvalues 1 and 3', () => {
    const s = { ...baseState('custom-hermitian'), A: hermitianFrom({ a: 2, bx: 0, by: 1, bz: 0 }) };
    expect(t('real-eigen', s)).toBe(true);
    expect(t('real-eigen', baseState('custom-hermitian'))).toBe(false);
  });
  it('degenerate: the eigenvalues coincide', () => {
    expect(t('degenerate', { ...baseState('degenerate'), A: degenerateEntries(0) })).toBe(true);
    expect(t('degenerate', baseState('degenerate'))).toBe(false);
    expect(t('degenerate', baseState('pauli-x'))).toBe(false);
  });
  it('commute: B parallel to A in b-space, not a multiple of 1, A non-diagonal', () => {
    const s = { ...baseState('hadamard'), mode: 'commute' as const };
    expect(t('commute', s)).toBe(false);
    expect(t('commute', { ...s, B: { a: 0, bx: 0.5, by: 0, bz: 0.5 } })).toBe(true);
    expect(t('commute', { ...s, B: { a: 1, bx: 0, by: 0, bz: 0 } })).toBe(false);
    expect(t('commute', { ...baseState('pauli-z'), mode: 'commute' })).toBe(false);
  });
});

describe('flow layout', () => {
  it('wraps rows, centres them and reports the height', () => {
    const f = flowLayout([{ w: 100, h: 50 }, { w: 100, h: 80 }, { w: 100, h: 40 }], 230, 10);
    expect(f.pos[0]).toEqual({ x: 10, y: 0 });
    expect(f.pos[1]).toEqual({ x: 120, y: 0 });
    expect(f.pos[2]).toEqual({ x: 65, y: 90 });
    expect(f.height).toBe(130);
  });
  it('an item wider than the width still gets its own row', () => {
    const f = flowLayout([{ w: 300, h: 20 }, { w: 50, h: 20 }], 200, 8);
    expect(f.pos[0]!.y).toBe(0);
    expect(f.pos[1]!.y).toBe(28);
  });
});
