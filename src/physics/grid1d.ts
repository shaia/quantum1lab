/**
 * MODEL SPECIFICATION
 *
 * System:        one particle on a line in dimensionless units ħ = m = 1: H = −½ d²/dx² + V(x) on a uniform grid.
 *                Mapping to SI: lengths in units of a chosen L₀, energies in units of ħ²/(m L₀²), times in units of
 *                m L₀²/ħ. (An electron with L₀ = 1 nm: energy unit ħ²/(m_e·1 nm²) = 2·0.0380998 eV = 0.0762 eV.)
 * Dynamics:      none (stationary problem Hψ = Eψ). The lowest N eigenpairs of the symmetric tridiagonal matrix
 *                  H_ii = 1/dx² + V(xᵢ),   H_{i,i±1} = −1/(2dx²)
 *                are found by Sturm-sequence bisection (eigenvalues, to machine precision) and inverse iteration with
 *                Gram–Schmidt against the lower states (eigenvectors).
 * Boundary:      Dirichlet: ψ = 0 at xmin and xmax, which are NOT grid nodes. The n nodes are
 *                xᵢ = xmin + (i+1)·dx, dx = (xmax − xmin)/(n+1), i = 0…n−1. For an infinite well on [0, L] choose
 *                xmin = 0, xmax = L (the walls are exact); for a finite or smooth potential choose xmin/xmax well
 *                inside the forbidden region.
 * Ignored:       the continuum (a finite box turns it into discrete levels); anything beyond second order in dx.
 * Valid when:    ψ is smooth on the scale dx: the relative energy error is about (kₙ·dx)²/12 with kₙ = √(2(E−V)) the
 *                local wavenumber (for the lowest states of a well with 1000 nodes: ≲ 1e-5). For the infinite well the
 *                FD levels are below the exact ones: (1 − cos(k dx))/dx² < k²/2.
 * Failure modes: a box too narrow squeezes the states (energies too high); too few nodes per wavelength gives errors
 *                ≫ 1e-3; the eigenvalue search tolerates but does not resolve exactly degenerate levels (a 1D
 *                Dirichlet problem has simple spectrum, so this arises only through round-off in a double well whose
 *                splitting is below ~1e-13 of the energy scale).
 */

export interface Grid1D {
  /** number of nodes */
  n: number;
  xmin: number;
  xmax: number;
  dx: number;
  /** node positions */
  x: Float64Array;
}

/** n interior nodes between the Dirichlet ends xmin and xmax */
export function makeGrid(xmin: number, xmax: number, n: number): Grid1D {
  const dx = (xmax - xmin) / (n + 1);
  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) x[i] = xmin + (i + 1) * dx;
  return { n, xmin, xmax, dx, x };
}

export interface Tridiagonal {
  /** main diagonal, length n */
  diag: Float64Array;
  /** off-diagonal, length n−1 (symmetric) */
  off: Float64Array;
}

/** finite-difference H = −½ d²/dx² + V on the grid */
export function hamiltonian(grid: Grid1D, V: (x: number) => number): Tridiagonal {
  const diag = new Float64Array(grid.n);
  const off = new Float64Array(Math.max(0, grid.n - 1));
  const t = 1 / (grid.dx * grid.dx);
  for (let i = 0; i < grid.n; i++) diag[i] = t + V(grid.x[i]!);
  off.fill(-t / 2);
  return { diag, off };
}

/** number of eigenvalues of the tridiagonal matrix strictly below λ (Sturm count) */
export function sturmCount(h: Tridiagonal, lambda: number): number {
  const n = h.diag.length;
  let count = 0;
  let q = 1;
  for (let i = 0; i < n; i++) {
    const o = i > 0 ? h.off[i - 1]! : 0;
    q = h.diag[i]! - lambda - (i > 0 ? (o * o) / (q === 0 ? 1e-300 : q) : 0);
    if (q < 0) count++;
  }
  return count;
}

/** the k-th smallest eigenvalue (k = 0 is the lowest), by bisection */
export function eigenvalue(h: Tridiagonal, k: number): number {
  const n = h.diag.length;
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const r = (i > 0 ? Math.abs(h.off[i - 1]!) : 0) + (i < n - 1 ? Math.abs(h.off[i]!) : 0);
    lo = Math.min(lo, h.diag[i]! - r);
    hi = Math.max(hi, h.diag[i]! + r);
  }
  const scale = Math.max(Math.abs(lo), Math.abs(hi), 1e-300);
  for (let it = 0; it < 200 && hi - lo > 4 * Number.EPSILON * scale; it++) {
    const mid = 0.5 * (lo + hi);
    if (sturmCount(h, mid) > k) hi = mid;
    else lo = mid;
  }
  return 0.5 * (lo + hi);
}

/** solve (H − σ)y = b in place (b ← y), tridiagonal LU without row exchanges, tiny pivots replaced */
function solveShifted(h: Tridiagonal, sigma: number, b: Float64Array, work: Float64Array): void {
  const n = b.length;
  const tiny = 1e-14 * (Math.abs(sigma) + 1);
  let p = h.diag[0]! - sigma;
  if (Math.abs(p) < tiny) p = tiny;
  work[0] = p;
  for (let i = 1; i < n; i++) {
    const o = h.off[i - 1]!;
    const l = o / work[i - 1]!;
    let d = h.diag[i]! - sigma - l * o;
    if (Math.abs(d) < tiny) d = tiny;
    work[i] = d;
    b[i] = b[i]! - l * b[i - 1]!;
  }
  b[n - 1] = b[n - 1]! / work[n - 1]!;
  for (let i = n - 2; i >= 0; i--) b[i] = (b[i]! - h.off[i]! * b[i + 1]!) / work[i]!;
}

export interface EigenPairs {
  /** ascending */
  values: Float64Array;
  /** vectors[k] has unit Euclidean norm; sign: the first lobe is positive */
  vectors: Float64Array[];
}

/** the lowest N eigenpairs of the tridiagonal matrix (eigenvectors have unit Euclidean norm) */
export function lowestEigenpairs(h: Tridiagonal, N: number): EigenPairs {
  const n = h.diag.length;
  const count = Math.min(N, n);
  const values = new Float64Array(count);
  const vectors: Float64Array[] = [];
  const work = new Float64Array(n);
  for (let k = 0; k < count; k++) {
    const lam = eigenvalue(h, k);
    values[k] = lam;
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = 1 + 0.37 * Math.sin(1.7 * (i + 1) * (k + 1)) + 0.11 * ((i * 7919 + k * 104729) % 13);
    // shift slightly off the eigenvalue so that H − σ is invertible
    const sigma = lam + 1e-10 * (Math.abs(lam) + 1);
    for (let it = 0; it < 4; it++) {
      solveShifted(h, sigma, y, work);
      for (const q of vectors) {
        let d = 0;
        for (let i = 0; i < n; i++) d += q[i]! * y[i]!;
        for (let i = 0; i < n; i++) y[i] = y[i]! - d * q[i]!;
      }
      let nn = 0;
      for (let i = 0; i < n; i++) nn += y[i]! * y[i]!;
      nn = Math.sqrt(nn);
      for (let i = 0; i < n; i++) y[i] = y[i]! / nn;
    }
    // sign: first lobe positive
    let m = 0;
    for (let i = 0; i < n; i++) m = Math.max(m, Math.abs(y[i]!));
    for (let i = 0; i < n; i++) {
      if (Math.abs(y[i]!) > 1e-3 * m) {
        if (y[i]! < 0) for (let j = 0; j < n; j++) y[j] = -y[j]!;
        break;
      }
    }
    vectors.push(y);
  }
  return { values, vectors };
}

export interface GridSolution {
  grid: Grid1D;
  /** energies, ascending (ħ = m = 1) */
  energies: Float64Array;
  /** states[k][i] = ψ_k(xᵢ), normalised so that Σ ψ² dx = 1, first lobe positive */
  states: Float64Array[];
}

/** the lowest N bound-state energies and wave functions of V on the grid */
export function solve(grid: Grid1D, V: (x: number) => number, N: number): GridSolution {
  const { values, vectors } = lowestEigenpairs(hamiltonian(grid, V), N);
  const states = vectors.map((v) => normalize(v, grid.dx));
  return { grid, energies: values, states };
}

/** ∫ f dx on the grid (rectangle rule: the end values are zero for Dirichlet states) */
export function integrate(f: ArrayLike<number>, dx: number): number {
  let s = 0;
  for (let i = 0; i < f.length; i++) s += f[i]!;
  return s * dx;
}

/** a copy of ψ scaled so that Σψ²dx = 1 */
export function normalize(psi: ArrayLike<number>, dx: number): Float64Array {
  let s = 0;
  for (let i = 0; i < psi.length; i++) s += psi[i]! * psi[i]!;
  const f = 1 / Math.sqrt(s * dx);
  const o = new Float64Array(psi.length);
  for (let i = 0; i < psi.length; i++) o[i] = psi[i]! * f;
  return o;
}

/** ⟨f(x)⟩ = Σ f(xᵢ) ψᵢ² dx for a normalised real ψ */
export function expectation(grid: Grid1D, psi: ArrayLike<number>, f: (x: number) => number): number {
  let s = 0;
  for (let i = 0; i < grid.n; i++) s += f(grid.x[i]!) * psi[i]! * psi[i]!;
  return s * grid.dx;
}
/** ⟨x⟩ */
export function expectX(grid: Grid1D, psi: ArrayLike<number>): number {
  return expectation(grid, psi, (x) => x);
}
/** Δx = √(⟨x²⟩ − ⟨x⟩²) */
export function widthX(grid: Grid1D, psi: ArrayLike<number>): number {
  const m = expectX(grid, psi);
  return Math.sqrt(Math.max(0, expectation(grid, psi, (x) => x * x) - m * m));
}
/** ⟨p²⟩ = ∫ ψ(−ψ'')dx by the same second difference as H (real ψ, ħ = 1) */
export function expectP2(grid: Grid1D, psi: ArrayLike<number>): number {
  let s = 0;
  const n = grid.n;
  for (let i = 0; i < n; i++) {
    const l = i > 0 ? psi[i - 1]! : 0;
    const r = i < n - 1 ? psi[i + 1]! : 0;
    s += psi[i]! * (2 * psi[i]! - l - r);
  }
  return s / grid.dx;
}
/** ⟨V⟩ */
export function expectV(grid: Grid1D, psi: ArrayLike<number>, V: (x: number) => number): number {
  return expectation(grid, psi, V);
}
/** ⟨ψ_a|ψ_b⟩ = Σ ψ_a ψ_b dx for real states */
export function overlap(a: ArrayLike<number>, b: ArrayLike<number>, dx: number): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i]! * b[i]!;
  return s * dx;
}
