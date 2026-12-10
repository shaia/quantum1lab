/**
 * MODEL SPECIFICATION
 *
 * System:        1D scattering of a particle of energy E > 0 (dimensionless ħ = m = 1: k = √(2(E − V))) from a
 *                piecewise-constant potential plus δ functions. A `Profile` has m interfaces at xs[0] < … < xs[m−1];
 *                V[j] is the constant potential in region j (V[0] left of xs[0], V[m] right of xs[m−1]) and g[i] is the
 *                strength of a δ at interface i: V ∋ g[i]·δ(x − xs[i]). Course sign: V = −αδ is attractive, so
 *                g = −α (a δ barrier has g > 0). Mapping to SI as in grid1d.ts.
 * Dynamics:      stationary. The state (ψ, ψ') is propagated exactly: through a region of width L,
 *                  [[cos kL, sin(kL)/k], [−k sin kL, cos kL]]   (E > V),
 *                  [[cosh κL, sinh(κL)/κ], [κ sinh κL, cosh κL]] (E < V, κ = √(2(V−E))),   [[1, L], [0, 1]] (E = V),
 *                and across a δ by ψ continuous, ψ'(+) − ψ'(−) = 2gψ. The product P of these real matrices has
 *                det P = 1 and is the "transfer matrix" in the (ψ, ψ') basis (`transferPsi`). `transferMatrix` gives
 *                the same map on flux-normalised plane-wave amplitudes (a, b) = √k·(A, B) of A e^{ikx} + B e^{−ikx}
 *                on the two outer sides, for which det M = 1 exactly and (a_R, b_R) = M (a_L, b_L).
 * Boundary:      incidence from the left with amplitude 1 and nothing incident from the right:
 *                ψ = e^{ik_L x} + r e^{−ik_L x} (left),  ψ = t e^{ik_R x} (right).
 *                R = |r|², T = (k_R/k_L)|t|² are ratios of probability currents j = (ħ/m)Im(ψ*ψ'); R + T = 1.
 * Ignored:       the continuum of other channels; for E < V_R (right region closed) T = 0 and R = 1 (ψ decays on the
 *                right); Fabry–Perot structure beyond what the exact solution contains is not approximated.
 * Valid when:    E > V[0] (an open left channel). Everything is exact to double precision except at huge optical
 *                thickness (κL ≳ 300: ψ overflows e^{κL} in the back-propagation; T underflows to 0 first).
 * Failure modes: E ≤ V[0] → RangeError; E = V[0] or V[m] exactly makes k = 0 (singular): avoid.
 *                `findResonances` scans a grid of energies, so peaks narrower than the grid step are missed.
 */

export interface Profile {
  /** interface positions, strictly ascending */
  xs: number[];
  /** potential in each region (length xs.length + 1) */
  V: number[];
  /** δ strengths at the interfaces (length xs.length; omitted = none) */
  g?: number[];
}

// ------------------------------------------------------------------- builders

/** step V = 0 for x < 0, V₀ for x > 0 */
export function stepProfile(V0: number): Profile {
  return { xs: [0], V: [0, V0] };
}
/** rectangular barrier V₀ > 0 on [0, width] (V₀ < 0 is a well) */
export function rectProfile(V0: number, width: number): Profile {
  return { xs: [0, width], V: [0, V0, 0] };
}
/** single δ: V = g·δ(x) (g > 0 barrier; the course's −αδ well is g = −α) */
export function deltaProfile(g: number): Profile {
  return { xs: [0], V: [0, 0], g: [g] };
}
/** two equal δ at x = ±d/2: V = g[δ(x + d/2) + δ(x − d/2)] */
export function doubleDeltaProfile(g: number, d: number): Profile {
  return { xs: [-d / 2, d / 2], V: [0, 0, 0], g: [g, g] };
}
/** a general piecewise-constant profile */
export function piecewiseProfile(xs: number[], V: number[], g?: number[]): Profile {
  return g ? { xs, V, g } : { xs, V };
}

// --------------------------------------------------------------------- matrices

type M2 = [number, number, number, number];

function mul2(a: M2, b: M2): M2 {
  return [
    a[0] * b[0] + a[1] * b[2],
    a[0] * b[1] + a[1] * b[3],
    a[2] * b[0] + a[3] * b[2],
    a[2] * b[1] + a[3] * b[3],
  ];
}

function region(E: number, V: number, L: number): M2 {
  const k2 = 2 * (E - V);
  if (Math.abs(k2) < 1e-14) return [1, L, 0, 1];
  if (k2 > 0) {
    const k = Math.sqrt(k2);
    return [Math.cos(k * L), Math.sin(k * L) / k, -k * Math.sin(k * L), Math.cos(k * L)];
  }
  const q = Math.sqrt(-k2);
  return [Math.cosh(q * L), Math.sinh(q * L) / q, q * Math.sinh(q * L), Math.cosh(q * L)];
}

function validate(p: Profile): void {
  if (p.xs.length < 1 || p.V.length !== p.xs.length + 1 || (p.g && p.g.length !== p.xs.length)) {
    throw new RangeError('scatter: need V.length = xs.length + 1 ≥ 2 and g.length = xs.length');
  }
}

/** transfer matrix in the (ψ, ψ') basis from just left of xs[0] to just right of xs[m−1]; det = 1 */
export function transferPsi(p: Profile, E: number): [number, number, number, number] {
  validate(p);
  let P: M2 = [1, 0, 0, 1];
  for (let i = 0; i < p.xs.length; i++) {
    const gi = p.g ? p.g[i]! : 0;
    P = mul2([1, 0, 2 * gi, 1], P);
    if (i + 1 < p.xs.length) P = mul2(region(E, p.V[i + 1]!, p.xs[i + 1]! - p.xs[i]!), P);
  }
  return P;
}

function kOf(E: number, V: number): number {
  return Math.sqrt(2 * (E - V));
}

/**
 * Flux-normalised amplitude transfer matrix M, (a_R, b_R)ᵀ = M (a_L, b_L)ᵀ, entries as [Re, Im] pairs in row-major
 * order [M11, M12, M21, M22]; det M = 1. Needs both outer regions open (E > V[0] and E > V[m]).
 */
export function transferMatrix(p: Profile, E: number): { re: number[]; im: number[] } {
  validate(p);
  const m = p.xs.length;
  const kL = kOf(E, p.V[0]!);
  const kR = kOf(E, p.V[m]!);
  if (!(kL > 0) || !(kR > 0)) throw new RangeError('transferMatrix: both outer regions must be open (E > V)');
  const P = transferPsi(p, E);
  const xL = p.xs[0]!;
  const xR = p.xs[m - 1]!;
  // (ψ, ψ') = W (u, v), W = [[1, 1], [ik, −ik]], with u = A e^{ik xL}, v = B e^{−ik xL}
  // W_R^{-1} = (1/(−2ikR)) [[−ikR, −1], [−ikR, 1]] = [[1/2, 1/(2ikR)], [1/2, −1/(2ikR)]] = [[.5, −i/(2kR)], [.5, i/(2kR)]]
  // Mu = W_R^{-1} P W_L ; entries complex. W_L = [[1, 1], [ikL, −ikL]]
  // (P W_L) columns: c1 = (P0 + i kL P1, P2 + i kL P3), c2 = (P0 − i kL P1, P2 − i kL P3)
  const c1: [number, number][] = [
    [P[0], kL * P[1]],
    [P[2], kL * P[3]],
  ];
  const c2: [number, number][] = [
    [P[0], -kL * P[1]],
    [P[2], -kL * P[3]],
  ];
  const wr = (c: [number, number][]): { re: number[]; im: number[] } => {
    const [x, y] = c as [[number, number], [number, number]];
    // row 1: 0.5 x + (−i/(2kR)) y ; row 2: 0.5 x + (i/(2kR)) y ;  (−i)(a+ib) = b − ia ; i(a+ib) = −b + ia
    return {
      re: [0.5 * x[0] + y[1] / (2 * kR), 0.5 * x[0] - y[1] / (2 * kR)],
      im: [0.5 * x[1] - y[0] / (2 * kR), 0.5 * x[1] + y[0] / (2 * kR)],
    };
  };
  const col1 = wr(c1);
  const col2 = wr(c2);
  // Mu = [[col1[0], col2[0]], [col1[1], col2[1]]] ; M = D_R Mu D_L^{-1}
  // D_R = diag(√kR e^{−ikR xR}, √kR e^{+ikR xR}); D_L^{-1} = diag(e^{ikL xL}, e^{−ikL xL})/√kL
  const f = Math.sqrt(kR / kL);
  const rowPhase = [-kR * xR, kR * xR];
  const colPhase = [kL * xL, -kL * xL];
  const re: number[] = [];
  const im: number[] = [];
  for (let r = 0; r < 2; r++) {
    for (let c = 0; c < 2; c++) {
      const src = c === 0 ? col1 : col2;
      const zr = src.re[r]!;
      const zi = src.im[r]!;
      const ph = rowPhase[r]! + colPhase[c]!;
      re.push(f * (zr * Math.cos(ph) - zi * Math.sin(ph)));
      im.push(f * (zr * Math.sin(ph) + zi * Math.cos(ph)));
    }
  }
  return { re, im };
}

export interface Scattering {
  /** reflection amplitude r (ψ = e^{ikx} + r e^{−ikx} on the left) */
  rRe: number;
  rIm: number;
  /** transmission amplitude t (ψ = t e^{ik_R x} on the right; 0 when the right side is closed) */
  tRe: number;
  tIm: number;
  /** R = |r|², T = (k_R/k_L)|t|² */
  R: number;
  T: number;
  kL: number;
  /** k_R (0 when the right region is closed) */
  kR: number;
}

/** scattering amplitudes and R, T for incidence from the left */
export function scatter(p: Profile, E: number): Scattering {
  validate(p);
  const m = p.xs.length;
  const kL = kOf(E, p.V[0]!);
  if (!(kL > 0)) throw new RangeError('scatter: E must exceed V on the left');
  const VR = p.V[m]!;
  const open = E > VR;
  const kR = open ? kOf(E, VR) : 0;
  const q = open ? 0 : Math.sqrt(2 * (VR - E));
  const P = transferPsi(p, E);
  // right state just right of xR: ψ = 1, ψ' = ikR (open: complex) or −q (closed: real)
  // back-propagate: s_L = P^{-1} s_R, P^{-1} = [[P3, −P1], [−P2, P0]]
  const sRre = 1;
  const sRim = 0;
  const dRre = open ? 0 : -q;
  const dRim = open ? kR : 0;
  const psiLre = P[3] * sRre - P[1] * dRre;
  const psiLim = P[3] * sRim - P[1] * dRim;
  const dLre = -P[2] * sRre + P[0] * dRre;
  const dLim = -P[2] * sRim + P[0] * dRim;
  // u = (ψ + ψ'/(ik))/2, v = (ψ − ψ'/(ik))/2 ; ψ'/(ik) = −i ψ'/k = (ψ'_im − i ψ'_re)/k
  const ur = 0.5 * (psiLre + dLim / kL);
  const ui = 0.5 * (psiLim - dLre / kL);
  const vr = 0.5 * (psiLre - dLim / kL);
  const vi = 0.5 * (psiLim + dLre / kL);
  const xL = p.xs[0]!;
  const xR = p.xs[m - 1]!;
  // A = u e^{−ik xL}, B = v e^{+ik xL}
  const aR = ur * Math.cos(kL * xL) + ui * Math.sin(kL * xL);
  const aI = ui * Math.cos(kL * xL) - ur * Math.sin(kL * xL);
  const bR = vr * Math.cos(kL * xL) - vi * Math.sin(kL * xL);
  const bI = vi * Math.cos(kL * xL) + vr * Math.sin(kL * xL);
  const den = aR * aR + aI * aI;
  const rRe = (bR * aR + bI * aI) / den;
  const rIm = (bI * aR - bR * aI) / den;
  let tRe = 0;
  let tIm = 0;
  let T = 0;
  if (open) {
    // ψ(x > xR) = (1/A) e^{ikR (x − xR)} → t = e^{−ikR xR}/A
    const ph = -kR * xR;
    const ir = aR / den;
    const ii = -aI / den;
    tRe = ir * Math.cos(ph) - ii * Math.sin(ph);
    tIm = ir * Math.sin(ph) + ii * Math.cos(ph);
    T = (kR / kL) * (tRe * tRe + tIm * tIm);
  }
  const R = rRe * rRe + rIm * rIm;
  return { rRe, rIm, tRe, tIm, R, T, kL, kR };
}

/** reflection and transmission coefficients (current ratios) */
export function RT(p: Profile, E: number): { R: number; T: number } {
  const s = scatter(p, E);
  return { R: s.R, T: s.T };
}

/**
 * ψ(x) for incidence e^{ikx} from the left at energy E, on the points xs (any order), as split arrays.
 * |ψ|² → 1 + R + 2√R cos(…) on the left (standing-wave ripple) and T·k_L/k_R on the right.
 */
export function scatteringWavefunction(p: Profile, E: number, xs: ArrayLike<number>): { re: Float64Array; im: Float64Array } {
  const s = scatter(p, E);
  const m = p.xs.length;
  const x0 = p.xs[0]!;
  // left state at x0⁻
  const kL = s.kL;
  const c0 = Math.cos(kL * x0);
  const s0 = Math.sin(kL * x0);
  // ψ(x0) = e^{ik x0} + r e^{−ik x0}, ψ'(x0) = ik (e^{ik x0} − r e^{−ik x0})
  const e1r = c0;
  const e1i = s0;
  const e2r = s.rRe * c0 + s.rIm * s0;
  const e2i = s.rIm * c0 - s.rRe * s0;
  type St = [number, number, number, number]; // ψ re, im, ψ' re, im
  const left: St = [e1r + e2r, e1i + e2i, -kL * (e1i - e2i), kL * (e1r - e2r)];
  const apply = (mm: M2, st: St): St => [
    mm[0] * st[0] + mm[1] * st[2],
    mm[0] * st[1] + mm[1] * st[3],
    mm[2] * st[0] + mm[3] * st[2],
    mm[2] * st[1] + mm[3] * st[3],
  ];
  // states just right of each interface
  const after: St[] = [];
  let st = left;
  for (let i = 0; i < m; i++) {
    const gi = p.g ? p.g[i]! : 0;
    st = [st[0], st[1], st[2] + 2 * gi * st[0], st[3] + 2 * gi * st[1]];
    after.push(st);
    if (i + 1 < m) st = apply(region(E, p.V[i + 1]!, p.xs[i + 1]! - p.xs[i]!), st);
  }
  const re = new Float64Array(xs.length);
  const im = new Float64Array(xs.length);
  for (let n = 0; n < xs.length; n++) {
    const x = xs[n]!;
    let j = 0;
    while (j < m && x >= p.xs[j]!) j++;
    // region j: 0 = left of xs[0] … m = right of xs[m−1]
    const out =
      j === 0 ? apply(region(E, p.V[0]!, x - x0), left) : apply(region(E, p.V[j]!, x - p.xs[j - 1]!), after[j - 1]!);
    re[n] = out[0];
    im[n] = out[1];
  }
  return { re, im };
}

/** probability current j = Im(ψ* ψ') at the points between samples of ψ (uniform spacing dx), centred differences */
export function probabilityCurrent(re: ArrayLike<number>, im: ArrayLike<number>, dx: number): Float64Array {
  const n = re.length;
  const j = new Float64Array(n);
  for (let i = 1; i < n - 1; i++) {
    const dr = (re[i + 1]! - re[i - 1]!) / (2 * dx);
    const di = (im[i + 1]! - im[i - 1]!) / (2 * dx);
    j[i] = re[i]! * di - im[i]! * dr;
  }
  return j;
}

export interface Resonance {
  /** energy of the transmission maximum */
  E: number;
  /** T at the maximum */
  T: number;
  /** full width at half height of T(E) around the peak (NaN when a half-height point is outside the scanned range) */
  fwhm: number;
}

/**
 * Transmission resonances in [Emin, Emax]: local maxima of T(E) found on a scan of `samples` points, each refined by
 * golden-section search. A resonance narrower than the scan step may be missed.
 */
export function findResonances(p: Profile, Emin: number, Emax: number, samples = 2000): Resonance[] {
  const dE = (Emax - Emin) / samples;
  const Ts: number[] = [];
  for (let i = 0; i <= samples; i++) Ts.push(scatter(p, Emin + i * dE).T);
  const out: Resonance[] = [];
  const f = (E: number) => scatter(p, E).T;
  for (let i = 1; i < samples; i++) {
    if (Ts[i]! >= Ts[i - 1]! && Ts[i]! > Ts[i + 1]! && Ts[i]! > 1e-6) {
      let a = Emin + (i - 1) * dE;
      let b = Emin + (i + 1) * dE;
      const gr = (Math.sqrt(5) - 1) / 2;
      let c = b - gr * (b - a);
      let d = a + gr * (b - a);
      for (let it = 0; it < 80; it++) {
        if (f(c) > f(d)) b = d;
        else a = c;
        c = b - gr * (b - a);
        d = a + gr * (b - a);
      }
      const E = 0.5 * (a + b);
      const Tp = f(E);
      const half = Tp / 2;
      const edge = (dir: 1 | -1): number => {
        let lo = E;
        let step = dE / 4;
        let hi = E + dir * step;
        while (f(hi) > half) {
          lo = hi;
          step *= 2;
          hi = E + dir * step;
          if (hi < Emin || hi > Emax) return NaN;
        }
        for (let it = 0; it < 60; it++) {
          const mid = 0.5 * (lo + hi);
          if (f(mid) > half) lo = mid;
          else hi = mid;
        }
        return 0.5 * (lo + hi);
      };
      out.push({ E, T: Tp, fwhm: edge(1) - edge(-1) });
    }
  }
  return out;
}
