/**
 * MODEL SPECIFICATION
 *
 * System:        the 1D time-independent Schrödinger equation in dimensionless units ħ = m = 1,
 *                  ψ'' = 2(V − E)ψ = −g(x)ψ,   g(x) = 2(E − V(x)),
 *                solved by Numerov's method on the grid xᵢ = xmin + i·h, i = 0…n (n intervals, h = (xmax−xmin)/n):
 *                  (1 + h²g_{i+1}/12)ψ_{i+1} = 2(1 − 5h²gᵢ/12)ψᵢ − (1 + h²g_{i−1}/12)ψ_{i−1}.
 *                The ShootingMethod figure draws `shoot(V, E, domain)`: ψ(xmin) = 0, ψ'(xmin) = 1 (the scale is
 *                arbitrary), integrated to xmax; for E not an eigenvalue the tail diverges and `endSign` is the sign
 *                of the divergence, which flips each time E crosses an eigenvalue. Mapping to SI as in grid1d.ts.
 * Dynamics:      none (stationary).
 * Boundary:      Dirichlet at both ends: ψ(xmin) = ψ(xmax) = 0, with the ends placed in the classically forbidden
 *                region (or at the walls of an infinite well). The eigenvalue condition is the sign change of ψ(xmax)
 *                (or equivalently the jump of the node count by one).
 * Ignored:       the continuum; non-smooth V is integrated as given (an error of order h² at a jump of V).
 * Valid when:    V is smooth on the scale h, h·√|g| ≲ 0.3 (error O(h⁴) per the Numerov scheme; at 1600 intervals
 *                the oscillator levels are accurate to ≲ 1e-9 relative); the domain ends are far enough into the
 *                forbidden region that the Dirichlet condition does not matter.
 * Failure modes: ψ grows like e^{κL} through a forbidden region of length L (rescaled on the fly against overflow, but
 *                the tail then carries only the sign); node-count bisection needs the bracket [Elo, Ehi] to contain
 *                the level (it throws RangeError otherwise); at an exact eigenvalue ψ(xmax) = 0 and `endSign` is 0.
 */

export interface Domain {
  xmin: number;
  xmax: number;
  /** number of intervals (nodes 0…n) */
  n: number;
}

export interface Shot {
  /** node positions x₀…x_n */
  x: Float64Array;
  /** ψ at the nodes, with ψ₀ = 0, ψ₁ = h */
  psi: Float64Array;
  /** sign changes of ψ over nodes 1…n = number of eigenvalues below E (Sturm oscillation theorem) */
  nodes: number;
  /** sign of ψ(xmax): the direction of divergence (+1, −1; 0 if exactly 0) */
  endSign: -1 | 0 | 1;
}

function gArray(V: (x: number) => number, E: number, d: Domain): { g: Float64Array; h: number } {
  const h = (d.xmax - d.xmin) / d.n;
  const g = new Float64Array(d.n + 1);
  for (let i = 0; i <= d.n; i++) g[i] = 2 * (E - V(d.xmin + i * h));
  return { g, h };
}

/** Numerov step: ψ_{i+s} from ψᵢ and ψ_{i−s}; s = ±1 */
function march(g: Float64Array, h: number, psi: Float64Array, from: number, to: number): void {
  const s = to > from ? 1 : -1;
  const c = (h * h) / 12;
  for (let i = from + s; i !== to; i += s) {
    const next = (2 * (1 - 5 * c * g[i]!) * psi[i]! - (1 + c * g[i - s]!) * psi[i - s]!) / (1 + c * g[i + s]!);
    psi[i + s] = next;
    if (Math.abs(next) > 1e200) {
      const lo = Math.min(from, i + s);
      const hi = Math.max(from, i + s);
      for (let j = lo; j <= hi; j++) psi[j] = psi[j]! * 1e-100;
    }
  }
}

function signChanges(psi: Float64Array, from: number, to: number): number {
  let count = 0;
  let prev = 0;
  for (let i = from; i <= to; i++) {
    const v = psi[i]!;
    const s = v > 0 ? 1 : v < 0 ? -1 : 0;
    if (s !== 0) {
      if (prev !== 0 && s !== prev) count++;
      prev = s;
    }
  }
  return count;
}

/** shoot from xmin with ψ = 0, ψ' = 1 at energy E */
export function shoot(V: (x: number) => number, E: number, d: Domain): Shot {
  const { g, h } = gArray(V, E, d);
  const psi = new Float64Array(d.n + 1);
  psi[1] = h;
  march(g, h, psi, 0, d.n);
  const x = new Float64Array(d.n + 1);
  for (let i = 0; i <= d.n; i++) x[i] = d.xmin + i * h;
  const end = psi[d.n]!;
  return { x, psi, nodes: signChanges(psi, 1, d.n), endSign: end > 0 ? 1 : end < 0 ? -1 : 0 };
}

/** number of eigenvalues below E (cheap: no arrays kept besides the march) */
export function countBelow(V: (x: number) => number, E: number, d: Domain): number {
  return shoot(V, E, d).nodes;
}

/**
 * The k-th eigenvalue (k = 0 lowest) by bisection on the node count in [Elo, Ehi]: the smallest E for which at least
 * k+1 levels lie below. Throws RangeError when the bracket does not contain it.
 */
export function eigenEnergy(
  V: (x: number) => number,
  k: number,
  d: Domain,
  Elo: number,
  Ehi: number,
  tol = 1e-12,
): number {
  if (countBelow(V, Elo, d) > k || countBelow(V, Ehi, d) <= k) {
    throw new RangeError(`eigenEnergy: level ${k} is not inside [${Elo}, ${Ehi}]`);
  }
  let lo = Elo;
  let hi = Ehi;
  for (let it = 0; it < 200 && hi - lo > tol * Math.max(1, Math.abs(lo), Math.abs(hi)); it++) {
    const mid = 0.5 * (lo + hi);
    if (countBelow(V, mid, d) > k) hi = mid;
    else lo = mid;
  }
  return 0.5 * (lo + hi);
}

/** the lowest `count` eigenvalues in [Elo, Ehi] (ascending) */
export function eigenEnergies(
  V: (x: number) => number,
  count: number,
  d: Domain,
  Elo: number,
  Ehi: number,
  tol = 1e-12,
): number[] {
  const out: number[] = [];
  for (let k = 0; k < count; k++) out.push(eigenEnergy(V, k, d, Elo, Ehi, tol));
  return out;
}

/**
 * Eigenvalue by bisection on the tail sign: [Elo, Ehi] must bracket exactly one level (the sign of ψ(xmax) differs at
 * the ends). Throws RangeError otherwise. This is what the learner does by hand in the ShootingMethod figure.
 */
export function eigenEnergyByTail(
  V: (x: number) => number,
  d: Domain,
  Elo: number,
  Ehi: number,
  tol = 1e-12,
): number {
  let sLo = shoot(V, Elo, d).endSign;
  const sHi = shoot(V, Ehi, d).endSign;
  if (sLo === 0 || sHi === 0 || sLo === sHi) throw new RangeError('eigenEnergyByTail: the tail sign does not change on the bracket');
  let lo = Elo;
  let hi = Ehi;
  for (let it = 0; it < 200 && hi - lo > tol * Math.max(1, Math.abs(lo), Math.abs(hi)); it++) {
    const mid = 0.5 * (lo + hi);
    const s = shoot(V, mid, d).endSign;
    if (s === sLo || s === 0) {
      lo = mid;
      sLo = s === 0 ? sLo : s;
    } else hi = mid;
  }
  return 0.5 * (lo + hi);
}

export interface Eigenstate {
  x: Float64Array;
  /** normalised: Σψ²h = 1, first lobe positive */
  psi: Float64Array;
  /** interior nodes (= k for the k-th level) */
  nodes: number;
}

/**
 * The eigenfunction at an eigenvalue E: left shoot and right shoot matched at the largest |ψ| of the left solution
 * inside the classically allowed region, then normalised (the plain tail of `shoot` diverges for E off the level by
 * round-off).
 */
export function eigenstate(V: (x: number) => number, E: number, d: Domain): Eigenstate {
  const { g, h } = gArray(V, E, d);
  const n = d.n;
  let rt = 1;
  for (let i = 1; i < n; i++) if (g[i]! > 0) rt = i;
  const left = new Float64Array(n + 1);
  left[1] = h;
  march(g, h, left, 0, Math.min(n, rt + 1));
  let m = 1;
  let best = 0;
  for (let i = 1; i <= rt; i++) {
    if (Math.abs(left[i]!) > best) {
      best = Math.abs(left[i]!);
      m = i;
    }
  }
  const right = new Float64Array(n + 1);
  right[n - 1] = h;
  march(g, h, right, n, m);
  const scale = left[m]! / right[m]!;
  const psi = new Float64Array(n + 1);
  for (let i = 0; i <= m; i++) psi[i] = left[i]!;
  for (let i = m + 1; i <= n; i++) psi[i] = right[i]! * scale;
  let s = 0;
  for (let i = 0; i <= n; i++) s += psi[i]! * psi[i]!;
  const f = 1 / Math.sqrt(s * h);
  for (let i = 0; i <= n; i++) psi[i] = psi[i]! * f;
  const x = new Float64Array(n + 1);
  for (let i = 0; i <= n; i++) x[i] = d.xmin + i * h;
  return { x, psi, nodes: signChanges(psi, 1, n - 1) };
}
