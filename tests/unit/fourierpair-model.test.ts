import { describe, expect, it } from 'vitest';
import {
  FAt,
  GRID,
  SHAPES,
  VIEW,
  clampParams,
  fAt,
  fftSpectrum,
  normK,
  normX,
  parseval,
  product,
  taskHolds,
  widths,
  type Params,
  type Shape,
} from '~/sims/fourierpair-model';

const P = (shape: Shape, sigma = 1, k0 = 2, sep = 3): Params => ({ shape, sigma, k0, sep });
const SIGMAS = [0.2, 0.5, 1, 2];

/** the worst |FFT − closed form| over the plotted window |k| ≤ VIEW, relative to max |F| (one assertion per case) */
function worstFftError(p: Params): number {
  const spec = fftSpectrum(p);
  let peak = 0;
  let worst = 0;
  for (let j = 0; j < spec.k.length; j++) {
    const k = spec.k[j]!;
    if (Math.abs(k) > VIEW) continue;
    const [re, im] = FAt(p, k);
    peak = Math.max(peak, Math.hypot(re, im));
    worst = Math.max(worst, Math.hypot(spec.re[j]! - re, spec.im[j]! - im));
  }
  return worst / peak;
}

describe('analytic transform against the FFT dots (course convention F(k) = (2π)^(−1/2) ∫ f e^{−ikx} dx)', () => {
  // tolerance = worst |FFT − closed form| / max |F| over |k| ≤ 10, σ ∈ {0.2, 0.5, 1, 2}
  const TOL: Record<Shape, number> = {
    // gaussian family: the lobe at σ = 2 is 1e-7 of its peak at the grid edge (wrap-around)
    gaussian: 2e-6,
    packet: 2e-6,
    'two-gaussians': 2e-6,
    // exp-abs: wrap-around of the 1/√b e^{−|x|/b} tail at σ = 2 (3.5e-3 of the peak at x = ±16), and its kink
    'exp-abs': 5e-3,
    // box: the 1/k tail aliases from k ± 200 and the edge is a partial cell
    box: 2e-3,
  };
  for (const shape of SHAPES) {
    it(`${shape}: within ${TOL[shape]} of the peak at every σ`, () => {
      const errs = SIGMAS.map((s) => worstFftError(P(shape, s, 3, 5)));
      expect(Math.max(...errs)).toBeLessThan(TOL[shape]);
    });
  }

  it('the packet transform is the Gaussian one shifted to k₀ (sign of the exponent: e^{+ik₀x} gives k = +k₀)', () => {
    const spec = fftSpectrum(P('packet', 1, 3));
    let kAt = 0;
    let best = -1;
    for (let j = 0; j < spec.k.length; j++) {
      const a = Math.hypot(spec.re[j]!, spec.im[j]!);
      if (a > best) {
        best = a;
        kAt = spec.k[j]!;
      }
    }
    expect(Math.abs(kAt - 3)).toBeLessThan(0.1);
  });
});

describe('every shape is normalised and Parseval holds', () => {
  it('the FFT samples obey Parseval to rounding: Σ|F_FFT|²dk = Σ|f|²dx (σ from 0.2 to 2, sep up to 8)', () => {
    let worst = 0;
    for (const shape of SHAPES) {
      for (const s of SIGMAS) {
        for (const sep of [0, 3, 8]) {
          const { nx, nk } = parseval(P(shape, s, 3, sep));
          worst = Math.max(worst, Math.abs(nk / nx - 1));
        }
      }
    }
    expect(worst).toBeLessThan(1e-12);
  });

  it('the closed forms: ∫|f|²dx = ∫|F|²dk = 1 to 5e-4 for every shape (box: |F|² ~ 1/k² tail corrected)', () => {
    let worst = 0;
    for (const shape of SHAPES) {
      for (const s of SIGMAS) {
        for (const sep of [0, 3, 8]) {
          const p = P(shape, s, 3, sep);
          worst = Math.max(worst, Math.abs(normX(p) - 1), Math.abs(normK(p) - 1));
        }
      }
    }
    expect(worst).toBeLessThan(5e-4);
  });
});

describe('widths: closed forms against moments of the sampled functions', () => {
  /** moments of a density on a uniform grid, by midpoint sum */
  const std = (f: (t: number) => number, lo: number, hi: number, n: number) => {
    const h = (hi - lo) / n;
    let m0 = 0;
    let m1 = 0;
    let m2 = 0;
    for (let i = 0; i < n; i++) {
      const t = lo + (i + 0.5) * h;
      const w = f(t);
      m0 += w;
      m1 += w * t;
      m2 += w * t * t;
    }
    const mean = m1 / m0;
    return { mean, sd: Math.sqrt(m2 / m0 - mean * mean) };
  };

  it('Δx of |f|² and Δk of |F|² match the closed forms (box excluded for Δk)', () => {
    const errs: number[] = [];
    for (const p of [P('gaussian', 0.7), P('exp-abs', 0.7), P('packet', 0.7, 3), P('two-gaussians', 0.7, 0, 3), P('two-gaussians', 1.5, 0, 6), P('box', 0.7)]) {
      const w = widths(p);
      const sx = std((x) => fAt(p, x)[0] ** 2 + fAt(p, x)[1] ** 2, -60, 60, 240000);
      errs.push(Math.abs(sx.sd - w.dx) / w.dx, Math.abs(sx.mean - w.xMean));
      if (Number.isFinite(w.dk)) {
        // exp-abs has a 1/k⁴ tail in |F|²k²: integrate far enough that the cut-off error is below the tolerance
        const kmax = p.shape === 'exp-abs' ? 6000 : 80;
        const sk = std((k) => FAt(p, k)[0] ** 2, -kmax, kmax, 600000);
        errs.push(Math.abs(sk.sd - w.dk) / w.dk, Math.abs(sk.mean - w.kMean));
      }
    }
    expect(Math.max(...errs)).toBeLessThan(2e-3);
  });

  it('the box has Δk = ∞ (the second moment of |F|² diverges)', () => {
    const w = widths(P('box', 1));
    expect(w.dk).toBe(Infinity);
    expect(product(w)).toBe(Infinity);
  });
});

describe('the uncertainty product ΔxΔk', () => {
  it('a Gaussian has exactly ½ for every σ, and so does a packet (k₀ moves the centre, not the width)', () => {
    const errs = SIGMAS.flatMap((s) => [Math.abs(product(widths(P('gaussian', s))) - 0.5), Math.abs(product(widths(P('packet', s, 5))) - 0.5)]);
    expect(Math.max(...errs)).toBeLessThan(1e-14);
  });

  it('Δx = σ and Δk = 1/(2σ) for a Gaussian', () => {
    const w = widths(P('gaussian', 0.4));
    expect(w.dx).toBeCloseTo(0.4, 14);
    expect(w.dk).toBeCloseTo(1.25, 14);
  });

  it('exp-abs gives 1/√2 and every non-Gaussian shape is above ½ (two-gaussians: grows with the separation)', () => {
    expect(product(widths(P('exp-abs', 1)))).toBeCloseTo(Math.SQRT1_2, 14);
    const seps = [0, 1, 2, 3, 4, 6, 8];
    const prods = seps.map((s) => product(widths(P('two-gaussians', 1, 0, s))));
    expect(prods[0]).toBeCloseTo(0.5, 12);
    expect(prods.slice(1).every((v) => v > 0.5)).toBe(true);
    expect(prods[6]!).toBeGreaterThan(prods[3]!);
  });
});

describe('clampParams', () => {
  it('snaps to the slider grid and clamps to the range', () => {
    const c = clampParams({ shape: 'nonsense' as Shape, sigma: 9, k0: -50, sep: 3.1 });
    expect(c).toEqual({ shape: 'gaussian', sigma: 2, k0: -6, sep: 3 });
    expect(clampParams(P('gaussian', 0.3000001)).sigma).toBe(0.3);
  });
});

describe('task predicates', () => {
  it('narrow: σ ≤ 0.3', () => {
    expect(taskHolds('narrow', P('gaussian', 0.3))).toBe(true);
    expect(taskHolds('narrow', P('gaussian', 0.35))).toBe(false);
  });
  it('minimum: product within 1% of ½ (Gaussian and packet, not the box or exp-abs or a separated pair)', () => {
    expect(taskHolds('minimum', P('gaussian'))).toBe(true);
    expect(taskHolds('minimum', P('packet', 0.5, 3))).toBe(true);
    expect(taskHolds('minimum', P('box'))).toBe(false);
    expect(taskHolds('minimum', P('exp-abs'))).toBe(false);
    expect(taskHolds('minimum', P('two-gaussians', 1, 0, 4))).toBe(false);
    expect(taskHolds('minimum', P('two-gaussians', 1, 0, 0))).toBe(true);
  });
  it('shifted: packet with k₀ = 3 ± 0.1', () => {
    expect(taskHolds('shifted', P('packet', 1, 3.1))).toBe(true);
    expect(taskHolds('shifted', P('packet', 1, 3.2))).toBe(false);
    expect(taskHolds('shifted', P('gaussian', 1, 3))).toBe(false);
  });
  it('fringes: two-gaussians with sep ≥ 4', () => {
    expect(taskHolds('fringes', P('two-gaussians', 1, 0, 4))).toBe(true);
    expect(taskHolds('fringes', P('two-gaussians', 1, 0, 3.75))).toBe(false);
    expect(taskHolds('fringes', P('packet', 1, 0, 6))).toBe(false);
  });
});

describe('the FFT grid', () => {
  it('has 1024 points on [−16, 16): dx = 1/32, a point at x = 0', () => {
    expect(GRID.n).toBe(1024);
    expect(GRID.xmin + (GRID.n / 2) * GRID.dx).toBe(0);
    expect(GRID.dx * GRID.n).toBe(32);
  });
});
