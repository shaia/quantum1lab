/**
 * MODEL SPECIFICATION
 *
 * System:        the WKB (semiclassical) approximation for a particle in a 1D potential V(x), dimensionless ħ = m = 1
 *                (SI mapping as in grid1d.ts), with p(x) = √(2(E − V)) in the allowed region and κ(x) = √(2(V − E)) in
 *                the forbidden one.
 *                Bohr–Sommerfeld: ∫ₐᵇ p dx = π(n + γ), n = 0, 1, 2, …, with the connection constant γ set by the ends
 *                of the allowed region [a, b]:
 *                  'soft-soft' (two smooth turning points)     γ = ½,
 *                  'soft-hard' (smooth at b, hard wall at a)   γ = ¾,
 *                  'hard-hard' (two hard walls)                 γ = 1.
 *                Wave function (soft-soft): ψ = (A/√p) cos(∫ₐˣ p dx' − π/4) in (a, b), decaying (A/2)(1/√κ)
 *                e^{−∫κ} outside, A = √(2/∫ₐᵇ dx/p) for unit norm (the classical half period τ = ∫dx/p).
 *                Tunnelling: T ≈ e^{−2∫κ dx}, the exponent being `tunnelingExponent` = ∫κ dx between the turning
 *                points on either side of the barrier. Phase-space orbit: the curve p = ±√(2(E − V(x))).
 * Dynamics:      none (stationary).
 * Boundary:      a hard wall at xmin and/or xmax is requested through the rule: the allowed region then starts at
 *                xmin ('soft-hard') or runs from xmin to xmax ('hard-hard').
 * Ignored:       the O(ħ²) corrections; the exact behaviour near turning points (the 1/√p divergence is clipped).
 * Valid when:    the potential changes little over a de Broglie wavelength: |dλ/dx| ≪ 1, i.e. n ≳ 1 (error of the n-th
 *                level is O(1/n²) relative to the spacing for smooth wells; exact for the oscillator for every n).
 *                Integrals use the substitution x = mid + h sin φ over the allowed interval (smooth integrand for
 *                analytic V) with composite 8-point Gauss–Legendre (`panels` = 64 by default: ~1e-13 for analytic V).
 * Failure modes: near a turning point the WKB ψ is wrong (diverges as 1/√p; clipped at `pFloor`); a kink in V away from the
 *                window midpoint limits the integral to ~1e-6 (at the midpoint it is harmless); multi-well potentials (more than one allowed interval at
 *                the energy) are not handled by `bohrSommerfeldEnergies` (it uses the outermost turning points);
 *                `RangeError` when no turning points exist in the scan window.
 */

export type ConnectionRule = 'soft-soft' | 'soft-hard' | 'hard-hard';

/** γ in ∫p dx = π(n + γ) */
export function connectionConstant(rule: ConnectionRule): number {
  return rule === 'soft-soft' ? 0.5 : rule === 'soft-hard' ? 0.75 : 1;
}

const GL_X = [0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363];
const GL_W = [0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763];

/**
 * ∫ₐᵇ f(x) dx with the substitution x = mid + h sin φ (φ ∈ [−π/2, π/2]), which turns the √ endpoint behaviour of p and
 * κ into a smooth integrand, and composite 8-point Gauss–Legendre on `panels` equal φ-panels (rounded up to even so
 * that a kink at the midpoint, as in V = F|x|, falls on a panel boundary). The end points are never evaluated.
 */
function integrateSub(f: (x: number) => number, a: number, b: number, panels: number): number {
  const mid = 0.5 * (a + b);
  const h = 0.5 * (b - a);
  const n = 2 * Math.ceil(panels / 2);
  const w = Math.PI / n;
  let s = 0;
  for (let i = 0; i < n; i++) {
    const c0 = -Math.PI / 2 + (i + 0.5) * w;
    for (let k = 0; k < 4; k++) {
      for (const sg of [-1, 1]) {
        const phi = c0 + sg * GL_X[k]! * 0.5 * w;
        const v = f(mid + h * Math.sin(phi)) * h * Math.cos(phi);
        s += GL_W[k]! * (Number.isFinite(v) ? v : 0);
      }
    }
  }
  return s * 0.5 * w;
}

/** classical turning points: roots of E = V(x) in [xmin, xmax] (ascending), by scan and bisection */
export function turningPoints(V: (x: number) => number, E: number, xmin: number, xmax: number, scan = 2000): number[] {
  const out: number[] = [];
  const dx = (xmax - xmin) / scan;
  let xPrev = xmin;
  let fPrev = E - V(xmin);
  for (let i = 1; i <= scan; i++) {
    const x = xmin + i * dx;
    const f = E - V(x);
    if (fPrev === 0) out.push(xPrev);
    else if (fPrev * f < 0) {
      let lo = xPrev;
      let hi = x;
      const sLo = Math.sign(fPrev);
      for (let it = 0; it < 100 && hi - lo > 1e-15 * Math.max(1, Math.abs(hi)); it++) {
        const mid = 0.5 * (lo + hi);
        if (Math.sign(E - V(mid)) === sLo) lo = mid;
        else hi = mid;
      }
      out.push(0.5 * (lo + hi));
    }
    xPrev = x;
    fPrev = f;
  }
  if (fPrev === 0) out.push(xPrev);
  return out;
}

/** ∫ₐᵇ p dx, p = √(2(E − V)) (zero where E < V) */
export function phaseIntegral(V: (x: number) => number, E: number, a: number, b: number, panels = 64): number {
  return integrateSub((x) => Math.sqrt(Math.max(0, 2 * (E - V(x)))), a, b, panels);
}
/** ∫ₐᵇ κ dx, κ = √(2(V − E)) between the turning points a, b of a barrier (the exponent: T ≈ e^{−2·this}) */
export function tunnelingExponent(V: (x: number) => number, E: number, a: number, b: number, panels = 64): number {
  return integrateSub((x) => Math.sqrt(Math.max(0, 2 * (V(x) - E))), a, b, panels);
}
/** WKB transmission T ≈ e^{−2∫κ dx} */
export function wkbTransmission(V: (x: number) => number, E: number, a: number, b: number, panels = 64): number {
  return Math.exp(-2 * tunnelingExponent(V, E, a, b, panels));
}
/** classical half-period τ = ∫ₐᵇ dx/p (the full period is 2τ) */
export function halfPeriod(V: (x: number) => number, E: number, a: number, b: number, panels = 64): number {
  return integrateSub((x) => 1 / Math.sqrt(2 * (E - V(x))), a, b, panels);
}

export interface WkbWindow {
  xmin: number;
  xmax: number;
  /** soft turning points are found by scanning this window; walls sit at its ends according to the rule */
  rule: ConnectionRule;
}

/** the allowed interval [a, b] at energy E under the rule (hard ends sit at the window ends) */
export function allowedInterval(V: (x: number) => number, E: number, w: WkbWindow): [number, number] {
  const tp = turningPoints(V, E, w.xmin, w.xmax);
  let a: number;
  let b: number;
  if (w.rule === 'hard-hard') {
    a = w.xmin;
    b = w.xmax;
  } else if (w.rule === 'soft-hard') {
    if (tp.length < 1) throw new RangeError('allowedInterval: no turning point in the window');
    a = w.xmin;
    b = tp[tp.length - 1]!;
  } else {
    if (tp.length < 2) throw new RangeError('allowedInterval: need two turning points in the window');
    a = tp[0]!;
    b = tp[tp.length - 1]!;
  }
  return [a, b];
}

/**
 * Bohr–Sommerfeld energies Eₙ, n = 0…count−1: ∫ₐᵇ p dx = π(n + γ), by bisection on E in [Elo, Ehi] (S(E) is increasing).
 * Under 'soft-hard' the hard wall is at window.xmin and the soft turning point is the last root in the window; under
 * 'hard-hard' both walls are at the window ends.
 */
export function bohrSommerfeldEnergies(
  V: (x: number) => number,
  w: WkbWindow,
  count: number,
  Elo: number,
  Ehi: number,
  panels = 64,
): number[] {
  const gamma = connectionConstant(w.rule);
  const S = (E: number) => {
    const [a, b] = allowedInterval(V, E, w);
    return phaseIntegral(V, E, a, b, panels);
  };
  const out: number[] = [];
  for (let n = 0; n < count; n++) {
    const target = Math.PI * (n + gamma);
    let lo = Elo;
    let hi = Ehi;
    for (let it = 0; it < 100 && hi - lo > 1e-13 * Math.max(1, Math.abs(hi)); it++) {
      const mid = 0.5 * (lo + hi);
      let s: number;
      try {
        s = S(mid);
      } catch {
        s = 0;
      }
      if (s < target) lo = mid;
      else hi = mid;
    }
    out.push(0.5 * (lo + hi));
  }
  return out;
}

/**
 * Unit-normalised soft-soft WKB wave function at energy E for the allowed interval [a, b], on the points xs.
 * p is clipped at `pFloor` (default 1e-2 of the maximum of p) so the turning-point divergence stays finite and drawable.
 */
export function wkbWavefunction(
  V: (x: number) => number,
  E: number,
  a: number,
  b: number,
  xs: ArrayLike<number>,
  pFloorFraction = 1e-2,
  panels = 24,
): Float64Array {
  const tau = halfPeriod(V, E, a, b);
  const A = Math.sqrt(2 / tau);
  let pmax = 0;
  for (let i = 0; i <= 200; i++) pmax = Math.max(pmax, Math.sqrt(Math.max(0, 2 * (E - V(a + ((b - a) * i) / 200)))));
  const pFloor = pFloorFraction * pmax;
  const nIdx = Math.round(phaseIntegral(V, E, a, b) / Math.PI - 0.5);
  const signB = nIdx % 2 === 0 ? 1 : -1;
  const out = new Float64Array(xs.length);
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i]!;
    if (x >= a && x <= b) {
      const p = Math.max(pFloor, Math.sqrt(Math.max(0, 2 * (E - V(x)))));
      const phase = phaseIntegral(V, E, a, x, panels);
      out[i] = (A / Math.sqrt(p)) * Math.cos(phase - Math.PI / 4);
    } else {
      // forbidden: (A/2)/√κ · e^{−∫κ} from the nearer turning point; the right side carries the sign (−1)ⁿ of the
      // interior wave at b, n = the nearest Bohr–Sommerfeld index of E
      const edge = x < a ? a : b;
      const k = Math.sqrt(Math.max(0, 2 * (V(x) - E)));
      const expo = integrateSub((u) => Math.sqrt(Math.max(0, 2 * (V(u) - E))), Math.min(edge, x), Math.max(edge, x), panels);
      out[i] = (x < a ? 1 : signB) * (A / 2 / Math.sqrt(Math.max(k, pFloor))) * Math.exp(-expo);
    }
  }
  return out;
}

export interface Orbit {
  x: Float64Array;
  p: Float64Array;
}

/**
 * The classical orbit at energy E in phase space (x, p): p = +√(2(E − V)) from a to b, then p = −√ back from b to a;
 * `points` samples in total (closed: the last point equals the first). Positions are spaced uniformly in the angle
 * θ of x = mid + h cos θ so that the turning points are resolved.
 */
export function phaseSpaceOrbit(V: (x: number) => number, E: number, a: number, b: number, points = 200): Orbit {
  const mid = 0.5 * (a + b);
  const h = 0.5 * (b - a);
  const x = new Float64Array(points);
  const p = new Float64Array(points);
  for (let i = 0; i < points; i++) {
    const th = (2 * Math.PI * i) / (points - 1);
    const xi = mid + h * Math.cos(th);
    x[i] = xi;
    const mag = Math.sqrt(Math.max(0, 2 * (E - V(xi))));
    p[i] = th <= Math.PI ? -mag : mag;
  }
  return { x, p };
}
