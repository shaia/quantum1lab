/**
 * MODEL SPECIFICATION (pure helpers of the figure GraphicalQuantization, lesson 5.3)
 *
 * System:        the finite well V = −V₀ for |x| < a, 0 outside, in the engine's units ħ = m = 1. With ξ = ka,
 *                η = κa and z₀ = a√(2mV₀)/ħ the bound states are the intersections, in the (ξ, η) plane, of the
 *                quarter circle ξ² + η² = z₀² with ξ tan ξ (even states) and −ξ cot ξ (odd states).
 *                The number of bound states is ⌈2z₀/π⌉; a new state is born, with η = 0 (E = 0), each time z₀ passes
 *                a multiple of π/2. The energy of a state in units of the depth is E/V₀ = −(η/z₀)² ∈ (−1, 0).
 * Source:        every root, the curves and the count come from src/physics/wells.ts (finiteWellStates,
 *                graphicalCurves, boundStateCount); nothing here solves an equation.
 * Dynamics:      none.
 * Failure modes: z₀ is kept in [Z0_MIN, Z0_MAX]; a z₀ at an exact multiple of π/2 has no state born yet.
 */

import { boundStateCount, finiteWellStates, graphicalCurves, wellStrength, type FiniteWellState } from '~/physics/wells';

export const Z0_MIN = 0.2;
export const Z0_MAX = 15;
export const DEFAULT_Z0 = 4;

export type ShowId = 'even' | 'odd' | 'both';
export const SHOW_IDS: ShowId[] = ['even', 'odd', 'both'];

export interface State {
  z0: number;
  /** half-width of the well; it sets only the length unit of the inset (z₀ is what the figure depends on) */
  a: number;
  show: ShowId;
  /** index (0-based) of the highlighted root */
  highlight: number;
}

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

/** z₀ = a√(2V₀) (ħ = m = 1) */
export const z0Of = (V0: number, a: number) => wellStrength(V0, a);
/** V₀ = z₀²/(2a²) */
export const V0Of = (z0: number, a: number) => (z0 * z0) / (2 * a * a);

export const clampZ0 = (z0: number) => clamp(z0, Z0_MIN, Z0_MAX);

export interface Root {
  /** 1-based number from the bottom */
  n: number;
  parity: 'even' | 'odd';
  xi: number;
  eta: number;
  /** E/V₀ = −(η/z₀)² */
  EoverV0: number;
  state: FiniteWellState;
}

export interface Solution {
  z0: number;
  a: number;
  count: number;
  roots: Root[];
  /** the z₀ at which the next state appears, N·π/2 with N the current count */
  next: number;
}

export function solve(z0: number, a = 1): Solution {
  const V0 = V0Of(z0, a);
  const roots = finiteWellStates(V0, a).map(
    (s): Root => ({ n: s.index + 1, parity: s.parity, xi: s.xi, eta: s.eta, EoverV0: -((s.eta / z0) ** 2), state: s }),
  );
  const count = boundStateCount(z0);
  return { z0, a, count, roots, next: (count * Math.PI) / 2 };
}

/** the residual of a root in the equation it solves (ξ tan ξ = η for even, −ξ cot ξ = η for odd), multiplied through by the trig factor so it has no pole */
export function residual(r: Root): number {
  const { xi, eta } = r;
  return r.parity === 'even' ? xi * Math.sin(xi) - eta * Math.cos(xi) : xi * Math.cos(xi) + eta * Math.sin(xi);
}

export interface Curves {
  xi: Float64Array;
  circle: Float64Array;
  even: Float64Array;
  odd: Float64Array;
  /** plot window: ξ in [0, xMax], η in [0, yMax] */
  xMax: number;
  yMax: number;
}

/** the plot window: a little beyond the circle, and at least past the first pole */
export function windowOf(z0: number): { xMax: number; yMax: number } {
  return { xMax: Math.max(z0 * 1.06, Math.PI / 2 + 0.35), yMax: Math.max(z0 * 1.12, 1.25) };
}

/**
 * The curves on (0, xMax]. Near a pole of tan or cot the engine returns NaN, so a polyline that breaks at NaN leaves a
 * gap there; the figure never draws a vertical asymptote.
 */
export function curves(z0: number, points = 900): Curves {
  const w = windowOf(z0);
  const c = graphicalCurves(z0, w.xMax, points, 3 * w.yMax);
  return { ...c, ...w };
}

/** the nπ/2 thresholds below `xMax`, n ≥ 1 */
export function thresholds(xMax: number): number[] {
  const out: number[] = [];
  for (let n = 1; (n * Math.PI) / 2 <= xMax; n++) out.push((n * Math.PI) / 2);
  return out;
}

/** a tick label for ξ = k·π/2 */
export function piLabel(k: number): string {
  if (k === 0) return '0';
  if (k % 2 === 0) return k === 2 ? 'π' : `${k / 2}π`;
  return k === 1 ? 'π/2' : `${k}π/2`;
}

export const clampHighlight = (h: number, count: number) => clamp(Math.round(Number.isFinite(h) ? h : 0), 0, Math.max(0, count - 1));

export function normState(s: State): State {
  const z0 = clampZ0(s.z0);
  const count = boundStateCount(z0);
  return { z0, a: clamp(s.a, 0.1, 10), show: s.show, highlight: clampHighlight(s.highlight, count) };
}

// ---------------------------------------------------------------------------------------------- tasks

export const TASKS = ['one-state', 'three-states', 'threshold'] as const;
export type TaskId = (typeof TASKS)[number];

/** a threshold nπ/2 (n ≥ 1) that z₀ has just passed by at most 1 % of it: the new state is there with η small */
export function thresholdPassed(z0: number): number | null {
  const n = Math.floor((2 * z0) / Math.PI);
  if (n < 1) return null;
  const t = (n * Math.PI) / 2;
  return z0 > t && z0 <= 1.01 * t ? t : null;
}

export function taskHolds(id: string, z0: number): boolean {
  switch (id) {
    case 'one-state':
      return boundStateCount(z0) === 1 && z0 < Math.PI / 2;
    case 'three-states':
      return boundStateCount(z0) === 3;
    case 'threshold':
      return thresholdPassed(z0) !== null;
    default:
      return false;
  }
}

/**
 * Same rule as the TaskGate of bloch-model.ts (that class is tied to the Bloch figure's parameter groups and its own
 * task ids, so it cannot be instantiated here): a task may tick only after the learner changed z₀, and only while z₀
 * differs from the value the last text step set. Pressing a chip, a step, or the initial props never ticks a task.
 */
export class Z0Gate {
  private touched = false;
  private base: number | null = null;
  private static key = (z0: number) => z0.toFixed(6);
  /** a text step set this z₀: nothing the learner did before counts any more */
  step(z0: number) {
    this.touched = false;
    this.base = z0;
  }
  reset() {
    this.touched = false;
    this.base = null;
  }
  /** the learner moved z₀ from `prev` to `next` */
  learner(prev: number, next: number) {
    if (Z0Gate.key(prev) !== Z0Gate.key(next)) this.touched = true;
  }
  allows(z0: number): boolean {
    if (!this.touched) return false;
    return this.base === null || Z0Gate.key(z0) !== Z0Gate.key(this.base);
  }
}

// ---------------------------------------------------------------------------------------------- formatting

const MINUS = '−';

/** a short decimal: up to `d` places, trailing zeros trimmed, minus sign U+2212 */
export function decimal(v: number, d = 3): string {
  if (!Number.isFinite(v)) return '∞';
  const t = v.toFixed(d);
  const trimmed = t.includes('.') ? t.replace(/\.?0+$/, '') : t;
  return (trimmed === '-0' ? '0' : trimmed).replace('-', MINUS);
}

export const PARITY_LABEL: Record<'even' | 'odd', string> = { even: 'זוגי', odd: 'אי-זוגי' };
