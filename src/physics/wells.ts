/**
 * MODEL SPECIFICATION
 *
 * System:        analytic bound states of 1D potentials in dimensionless units ħ = m = 1 (SI mapping as in grid1d.ts):
 *                  - the infinite well on [0, L]: Eₙ = n²π²/(2L²), ψₙ = √(2/L) sin(nπx/L), n = 1, 2, …;
 *                  - the finite well V = −V₀ for |x| < a, 0 outside (V₀ > 0; bound energies −V₀ < E < 0): with
 *                    k = √(2(E + V₀)), κ = √(−2E), ξ = ka, η = κa, ξ² + η² = z₀², z₀ = a√(2V₀):
 *                      even:  ξ tan ξ = η   (ψ = C cos kx inside, D e^{−κ|x|} outside)
 *                      odd:  −ξ cot ξ = η   (ψ = C sin kx inside, ±D e^{−κ|x|} outside)
 *                    number of bound states N = ⌈2z₀/π⌉ (at least one; none is "missing" at small z₀);
 *                  - the single δ well V = −αδ(x), α > 0: E = −α²/2, ψ = √α e^{−α|x|};
 *                  - the double δ well V = −α[δ(x + d/2) + δ(x − d/2)]: even κ = α(1 + e^{−κd}), odd κ = α(1 − e^{−κd})
 *                    (the odd state exists iff αd > 1), E = −κ²/2.
 * Dynamics:      none (stationary).
 * Boundary:      ψ → 0 at infinity; ψ continuous, ψ' continuous at the finite well's edges, ψ'(+) − ψ'(−) = −2αψ at a
 *                δ well.
 * Ignored:       the continuum states (see scatter.ts).
 * Valid when:    always for the stated parameter ranges (V₀, a, α, d > 0). Roots are found by bisection on brackets
 *                that provably contain exactly one root, so every bound state is found and none is double counted;
 *                they are accurate to ~1e-15 in ξ.
 * Failure modes: z₀ at an exact multiple of π/2 puts a root on the edge of a bracket (found as the edge, E = 0 states
 *                are excluded: a level with η = 0 is not bound); non-positive parameters → RangeError. The graphical
 *                curves return NaN at the poles and where |y| exceeds `yMax`.
 */

// ------------------------------------------------------------- infinite well

/** Eₙ = n²π²/(2L²) (n ≥ 1) */
export function infiniteWellEnergy(n: number, L: number): number {
  return (n * n * Math.PI * Math.PI) / (2 * L * L);
}
/** ψₙ(x) = √(2/L) sin(nπx/L) on [0, L], 0 outside */
export function infiniteWellPsi(n: number, x: number, L: number): number {
  return x < 0 || x > L ? 0 : Math.sqrt(2 / L) * Math.sin((n * Math.PI * x) / L);
}
/**
 * φₙ(p) = (1/√(2π)) ∫₀ᴸ ψₙ(x) e^{−ipx} dx (ħ = 1), as {re, im}; ∫|φₙ|²dp = 1. The limits at p = ±nπ/L are exact
 * (∓i√(L/2)/√(2π)).
 */
export function infiniteWellMomentumPsi(n: number, p: number, L: number): { re: number; im: number } {
  const kappa = (n * Math.PI) / L;
  const pre = Math.sqrt(2 / L) / Math.sqrt(2 * Math.PI);
  const d = kappa * kappa - p * p;
  if (Math.abs(d) < 1e-9 * kappa * kappa) {
    const sgn = p > 0 ? -1 : 1;
    return { re: 0, im: sgn * pre * (L / 2) };
  }
  // ∫₀ᴸ sin(κx) e^{−ipx} dx = κ(1 − (−1)ⁿ e^{−ipL})/(κ² − p²)
  const s = n % 2 === 0 ? 1 : -1;
  const re = (kappa * (1 - s * Math.cos(p * L))) / d;
  const im = (kappa * (s * Math.sin(p * L))) / d;
  return { re: pre * re, im: pre * im };
}

// --------------------------------------------------------------- finite well

export interface FiniteWellState {
  /** index from the bottom: 0 is the ground state (even) */
  index: number;
  parity: 'even' | 'odd';
  /** ξ = ka and η = κa at the root */
  xi: number;
  eta: number;
  /** k = √(2(E + V₀)), κ = √(−2E) */
  k: number;
  kappa: number;
  /** energy relative to V = 0 outside (negative) */
  E: number;
  /** energy above the bottom of the well, E + V₀ = k²/2 */
  EAboveBottom: number;
}

/** z₀ = a√(2V₀) (ħ = m = 1) */
export function wellStrength(V0: number, a: number): number {
  return a * Math.sqrt(2 * V0);
}
/** number of bound states ⌈2z₀/π⌉ (a level at exactly z₀ = nπ/2 is not bound) */
export function boundStateCount(z0: number): number {
  return Math.ceil((2 * z0) / Math.PI - 1e-12);
}

function bisect(f: (x: number) => number, lo: number, hi: number): number {
  let flo = f(lo);
  if (flo === 0) return lo;
  for (let i = 0; i < 200 && hi - lo > 1e-16 * Math.max(1, hi); i++) {
    const mid = 0.5 * (lo + hi);
    const fm = f(mid);
    if (fm === 0) return mid;
    if (fm * flo < 0) hi = mid;
    else {
      lo = mid;
      flo = fm;
    }
  }
  return 0.5 * (lo + hi);
}

/**
 * All bound states of the finite well, ascending in energy. Roots are bracketed branch by branch:
 * even ξ ∈ (nπ, min(nπ + π/2, z₀)) for g(ξ) = ξ sin ξ − η cos ξ, odd ξ ∈ (nπ + π/2, min((n+1)π, z₀)) for
 * h(ξ) = ξ cos ξ + η sin ξ (no poles, one sign change per bracket).
 */
export function finiteWellStates(V0: number, a: number): FiniteWellState[] {
  if (!(V0 > 0) || !(a > 0)) throw new RangeError('finiteWellStates: V0 and a must be positive');
  const z0 = wellStrength(V0, a);
  const eta = (xi: number) => Math.sqrt(Math.max(0, z0 * z0 - xi * xi));
  const g = (xi: number) => xi * Math.sin(xi) - eta(xi) * Math.cos(xi);
  const h = (xi: number) => xi * Math.cos(xi) + eta(xi) * Math.sin(xi);
  const roots: { xi: number; parity: 'even' | 'odd' }[] = [];
  for (let n = 0; n * Math.PI < z0; n++) {
    const hi = Math.min(n * Math.PI + Math.PI / 2, z0);
    const lo = n * Math.PI;
    if (hi > lo + 1e-14) roots.push({ xi: bisect(g, lo, hi), parity: 'even' });
    const lo2 = n * Math.PI + Math.PI / 2;
    const hi2 = Math.min((n + 1) * Math.PI, z0);
    if (z0 > lo2 + 1e-14) roots.push({ xi: bisect(h, lo2, hi2), parity: 'odd' });
  }
  roots.sort((p, q) => p.xi - q.xi);
  return roots.map((r, index) => {
    const e = eta(r.xi);
    const k = r.xi / a;
    const kappa = e / a;
    return { index, parity: r.parity, xi: r.xi, eta: e, k, kappa, E: -(kappa * kappa) / 2, EAboveBottom: (k * k) / 2 };
  });
}

/** normalised ψ(x) of a finite-well state (real; odd states are odd functions) */
export function finiteWellPsi(s: FiniteWellState, a: number, x: number): number {
  const { k, kappa } = s;
  if (s.parity === 'even') {
    const norm = a / 2 + Math.sin(2 * k * a) / (4 * k) + Math.cos(k * a) ** 2 / (2 * kappa);
    const C = 1 / Math.sqrt(2 * norm);
    return Math.abs(x) < a ? C * Math.cos(k * x) : C * Math.cos(k * a) * Math.exp(-kappa * (Math.abs(x) - a));
  }
  const norm = a / 2 - Math.sin(2 * k * a) / (4 * k) + Math.sin(k * a) ** 2 / (2 * kappa);
  const C = 1 / Math.sqrt(2 * norm);
  if (Math.abs(x) < a) return C * Math.sin(k * x);
  return Math.sign(x) * C * Math.sin(k * a) * Math.exp(-kappa * (Math.abs(x) - a));
}

export interface GraphicalCurves {
  /** ξ values in (0, ξmax] */
  xi: Float64Array;
  /** the circle η = √(z₀² − ξ²) (NaN beyond z₀) */
  circle: Float64Array;
  /** ξ tan ξ (NaN near the poles and above yMax) */
  even: Float64Array;
  /** −ξ cot ξ (NaN near the poles and above yMax) */
  odd: Float64Array;
}

/**
 * Curves of the graphical solution: intersections of the circle ξ² + η² = z₀² with ξ tan ξ (even) and −ξ cot ξ
 * (odd) in the (ξ, η) plane. `points` samples on (0, ξmax]; `yMax` clips the branches that run off to infinity.
 */
export function graphicalCurves(z0: number, xiMax: number, points = 800, yMax = 1.5 * z0 + 2): GraphicalCurves {
  const xi = new Float64Array(points);
  const circle = new Float64Array(points);
  const even = new Float64Array(points);
  const odd = new Float64Array(points);
  for (let i = 0; i < points; i++) {
    const x = ((i + 1) / points) * xiMax;
    xi[i] = x;
    circle[i] = x <= z0 ? Math.sqrt(z0 * z0 - x * x) : NaN;
    const c = Math.cos(x);
    const s = Math.sin(x);
    const e = Math.abs(c) < 1e-9 ? NaN : x * (s / c);
    const o = Math.abs(s) < 1e-9 ? NaN : -x * (c / s);
    even[i] = Number.isFinite(e) && Math.abs(e) <= yMax ? e : NaN;
    odd[i] = Number.isFinite(o) && Math.abs(o) <= yMax ? o : NaN;
  }
  // break the line at a pole: where consecutive finite values jump across the branch, set NaN
  for (const arr of [even, odd]) {
    for (let i = 1; i < points; i++) {
      if (Number.isFinite(arr[i]!) && Number.isFinite(arr[i - 1]!) && Math.abs(arr[i]! - arr[i - 1]!) > yMax) arr[i - 1] = NaN;
    }
  }
  return { xi, circle, even, odd };
}

// -------------------------------------------------------------------- δ wells

/** single δ well V = −αδ: E = −α²/2 */
export function deltaWellEnergy(alpha: number): number {
  return -(alpha * alpha) / 2;
}
/** ψ(x) = √α e^{−α|x|} (ħ = m = 1) */
export function deltaWellPsi(alpha: number, x: number): number {
  return Math.sqrt(alpha) * Math.exp(-alpha * Math.abs(x));
}

export interface DoubleDeltaState {
  parity: 'even' | 'odd';
  kappa: number;
  /** −κ²/2 */
  E: number;
}

/**
 * Bound states of V = −α[δ(x + d/2) + δ(x − d/2)] ascending in energy: the even state always, the odd state iff
 * αd > 1. In the limit d → 0 the even level tends to −2α² (a single δ of strength 2α), in d → ∞ both to −α²/2.
 */
export function doubleDeltaStates(alpha: number, d: number): DoubleDeltaState[] {
  if (!(alpha > 0) || !(d > 0)) throw new RangeError('doubleDeltaStates: alpha and d must be positive');
  const even = bisect((k) => k - alpha - alpha * Math.exp(-k * d), alpha, 2 * alpha);
  const out: DoubleDeltaState[] = [{ parity: 'even', kappa: even, E: -(even * even) / 2 }];
  if (alpha * d > 1) {
    const odd = bisect((k) => k + alpha * Math.expm1(-k * d), 1e-12, alpha);
    out.push({ parity: 'odd', kappa: odd, E: -(odd * odd) / 2 });
  }
  return out.sort((p, q) => p.E - q.E);
}

/** normalised ψ(x) of a double-δ state (wells at ±d/2) */
export function doubleDeltaPsi(s: DoubleDeltaState, d: number, x: number): number {
  const b = d / 2;
  const kp = s.kappa;
  if (s.parity === 'even') {
    const norm = 2 * (b / 2 + Math.sinh(2 * kp * b) / (4 * kp) + Math.cosh(kp * b) ** 2 / (2 * kp));
    const C = 1 / Math.sqrt(norm);
    return Math.abs(x) < b ? C * Math.cosh(kp * x) : C * Math.cosh(kp * b) * Math.exp(-kp * (Math.abs(x) - b));
  }
  const norm = 2 * (-b / 2 + Math.sinh(2 * kp * b) / (4 * kp) + Math.sinh(kp * b) ** 2 / (2 * kp));
  const C = 1 / Math.sqrt(norm);
  if (Math.abs(x) < b) return C * Math.sinh(kp * x);
  return Math.sign(x) * C * Math.sinh(kp * b) * Math.exp(-kp * (Math.abs(x) - b));
}
