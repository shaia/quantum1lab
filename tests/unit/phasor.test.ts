import { describe, expect, it } from 'vitest';
import { formatPhase, formatPhasor, phaseOf } from '~/sims/core/phasor';

describe('phasor dials label an amplitude by its modulus and phase', () => {
  it('measures the phase counter-clockwise from the positive real axis, in (−π, π]', () => {
    expect(phaseOf(1, 0)).toBe(0);
    expect(phaseOf(0, 1)).toBeCloseTo(Math.PI / 2, 12);
    expect(phaseOf(-1, 0)).toBeCloseTo(Math.PI, 12);
    expect(phaseOf(0, -1)).toBeCloseTo(-Math.PI / 2, 12);
    expect(phaseOf(0, 0)).toBe(0);
  });

  it('names simple phases as multiples of π and others in degrees', () => {
    expect(formatPhase(Math.PI / 2)).toBe('π/2');
    expect(formatPhase(-Math.PI / 4)).toBe('−π/4');
    expect(formatPhase(Math.PI)).toBe('π');
    expect(formatPhase(-Math.PI)).toBe('π');
    expect(formatPhase((37 * Math.PI) / 180)).toBe('37°');
    expect(formatPhase((-37 * Math.PI) / 180)).toBe('−37°');
  });

  it('formats a component as "modulus, phase" and drops the phase of a zero amplitude', () => {
    expect(formatPhasor(0, Math.SQRT1_2)).toBe('0.71, π/2');
    expect(formatPhasor(-0.6, 0)).toBe('0.60, π');
    expect(formatPhasor(0, 0)).toBe('0.00');
  });
});
