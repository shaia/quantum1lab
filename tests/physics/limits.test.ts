/**
 * Limits and failure modes: complex arithmetic identities, the documented RangeErrors, and the Gaussian-packet
 * convention (Δx = σ, Δp = 1/(2σ)).
 */

import { describe, expect, it } from 'vitest';
import {
  abs,
  abs2,
  arg,
  conj,
  cvecDot,
  cvecFrom,
  cvecNorm2,
  cvecNormalizeInPlace,
  div,
  exp,
  fromPolar,
  mul,
  sqrt,
} from '~/physics/complex';
import { fft } from '~/physics/fft';
import { eigenEnergy } from '~/physics/numerov';
import { makePeriodicGrid } from '~/physics/packet';
import { rectProfile, scatter, transferMatrix } from '~/physics/scatter';
import { finiteWellStates, doubleDeltaStates } from '~/physics/wells';
import { allowedInterval } from '~/physics/wkb';

describe('complex arithmetic', () => {
  it('Euler: e^{iπ} = −1, |z|² = z z*, (z/w)w = z, √z² = ±z, fromPolar/abs/arg round-trip (1e-15)', () => {
    const z = { re: 1.3, im: -0.7 };
    const w = { re: -0.4, im: 2.1 };
    const e = exp({ re: 0, im: Math.PI });
    const zz = mul(z, conj(z));
    const back = mul(div(z, w), w);
    const s = sqrt(mul(z, z));
    const p = fromPolar(abs(z), arg(z));
    const errs = [
      Math.abs(e.re + 1),
      Math.abs(e.im),
      Math.abs(zz.re - abs2(z)),
      Math.abs(zz.im),
      Math.hypot(back.re - z.re, back.im - z.im),
      Math.min(Math.hypot(s.re - z.re, s.im - z.im), Math.hypot(s.re + z.re, s.im + z.im)),
      Math.hypot(p.re - z.re, p.im - z.im),
    ];
    expect(Math.max(...errs)).toBeLessThan(1e-15);
  });
  it('split-array inner product is antilinear in the first slot: ⟨iu|v⟩ = −i⟨u|v⟩, ⟨u|u⟩ = ‖u‖², normalisation gives 1', () => {
    const u = cvecFrom([1, 2, -1], [0.5, 0, 2]);
    const v = cvecFrom([0.3, -1, 1], [1, 1, 0]);
    const iu = cvecFrom(Array.from(u.im).map((x) => -x), Array.from(u.re));
    const a = cvecDot(iu, v);
    const b = cvecDot(u, v);
    const self = cvecDot(u, u);
    expect(Math.abs(a.re - b.im) + Math.abs(a.im + b.re)).toBeLessThan(1e-15);
    expect(Math.abs(self.re - cvecNorm2(u)) + Math.abs(self.im)).toBeLessThan(1e-15);
    cvecNormalizeInPlace(u);
    expect(Math.abs(cvecNorm2(u) - 1)).toBeLessThan(1e-15);
  });
});

describe('documented failure modes throw RangeError', () => {
  it('fft and the periodic grid reject a length that is not a power of two', () => {
    expect(() => fft(new Float64Array(12), new Float64Array(12))).toThrow(RangeError);
    expect(() => makePeriodicGrid(0, 1, 100)).toThrow(RangeError);
  });
  it('scatter needs an open left channel; transferMatrix needs both outer regions open', () => {
    expect(() => scatter(rectProfile(1, 1), -0.5)).toThrow(RangeError);
    expect(() => transferMatrix({ xs: [0], V: [0, 2] }, 1)).toThrow(RangeError);
  });
  it('eigenEnergy rejects a bracket without the requested level; wells reject non-positive parameters', () => {
    expect(() => eigenEnergy(() => 0, 3, { xmin: 0, xmax: 1, n: 200 }, 0.1, 5)).toThrow(RangeError);
    expect(() => finiteWellStates(-1, 1)).toThrow(RangeError);
    expect(() => doubleDeltaStates(1, 0)).toThrow(RangeError);
  });
  it('allowedInterval reports a missing turning point instead of returning nonsense', () => {
    expect(() => allowedInterval((x) => x * x, -1, { xmin: -5, xmax: 5, rule: 'soft-soft' })).toThrow(RangeError);
  });
});
