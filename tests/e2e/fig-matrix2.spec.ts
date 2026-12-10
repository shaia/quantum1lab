import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Matrix2 on the test-only page /dev/fig-matrix2/ (ids fig-dev-m2-<key>). */

const ACTION = ['action', 'nonherm'];
const EIGEN = ['eigen', 'rotation', 'nonnormal', 'degenerate'];
const KEYS = [...ACTION, ...EIGEN, 'commute'];

const open = async (page: Page, id: string, steps = false) => {
  const errors: string[] = [];
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto(steps ? '/dev/fig-matrix2/?steps' : '/dev/fig-matrix2/');
  if (!steps) await freezeSteps(page);
  const fig = page.locator(`#fig-dev-m2-${id}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas'));
  if (steps) await page.waitForTimeout(400);
  return { fig, errors };
};

const ro = (fig: Locator, name: string) => fig.locator(`[data-readout="${name}"]`);
const num = async (fig: Locator, name: string) => Number(await ro(fig, name).locator('[data-num]').first().getAttribute('data-num'));
const im = async (fig: Locator, name: string) => Number(await ro(fig, name).getAttribute('data-im'));
const on = async (fig: Locator, name: string) => (await ro(fig, name).getAttribute('data-on')) === '1';
const tasks = async (page: Page) => Object.keys((await progress(page))?.tasks ?? {});
const slider = (fig: Locator, i: number) => fig.locator('input[type=range]').nth(i);
const chip = (fig: Locator, name: string) => fig.getByRole('button', { name, exact: true });

test.describe('Matrix2', () => {
  test('every figure draws with no console errors and every read-out carries a number', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    page.on('pageerror', (e) => errors.push(String(e)));
    await page.goto('/dev/fig-matrix2/');
    for (const k of KEYS) {
      const fig = page.locator(`#fig-dev-m2-${k}`);
      await fig.scrollIntoViewIfNeeded();
      await hydrated(fig.locator('canvas'));
      await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(50);
      const names = ACTION.includes(k)
        ? ['herm', 'unit', 'proj', 'det', 'tr', 'normIn', 'normOut']
        : EIGEN.includes(k)
          ? ['lam1', 'lam2', 'overlap', 'trSum', 'detProd']
          : ['comm', 'tr', 'det', 'trP', 'detP'];
      for (const n of names) expect(Number.isFinite(await num(fig, n)), `${k}:${n}`).toBe(true);
      await expect(fig.locator('.sim-stage')).toHaveCSS('direction', 'ltr');
    }
    expect(errors).toEqual([]);
  });

  test('the badges follow the matrix: H is Hermitian and unitary, the projector is Hermitian and idempotent', async ({ page }) => {
    const { fig } = await open(page, 'action');
    expect([await on(fig, 'herm'), await on(fig, 'unit'), await on(fig, 'proj')]).toEqual([true, true, false]);
    await expect(ro(fig, 'proj').locator('[data-fail]')).toContainText('A² ≠ A');
    await chip(fig, 'היטל').click();
    await expect.poll(() => on(fig, 'proj')).toBe(true);
    expect([await on(fig, 'herm'), await on(fig, 'unit')]).toEqual([true, false]);
    await chip(fig, 'סיבוב').click();
    await expect.poll(() => on(fig, 'herm')).toBe(false);
    expect(await on(fig, 'unit')).toBe(true);
    await expect(ro(fig, 'herm').locator('[data-fail]')).toContainText('A₁₂ ≠ A₂₁*');
  });

  test('a unitary keeps the norm of the ket; the θ slider changes the input and the output together', async ({ page }) => {
    const { fig } = await open(page, 'action');
    expect(await num(fig, 'normOut')).toBeCloseTo(1, 9);
    await slider(fig, 0).fill('120');
    await expect.poll(async () => num(fig, 'normIn')).toBeCloseTo(1, 9);
    expect(await num(fig, 'normOut')).toBeCloseTo(1, 9);
    await chip(fig, 'היטל').click();
    await expect.poll(() => num(fig, 'normOut')).toBeLessThan(1);
  });

  test('make-hermitian ticks only when the learner edits the entries to a Hermitian matrix, never from a step', async ({ page }) => {
    const { fig } = await open(page, 'nonherm');
    expect(await on(fig, 'herm')).toBe(false);
    expect(await tasks(page)).not.toContain('fig-dev-m2-nonherm:make-hermitian');
    // sliders: θ, φ, then (modulus, phase) of A11, A12, A21, A22; start A12 = 0.6 + 0.8i, A21 = 0.3
    await slider(fig, 4).fill('0.3');
    expect(await tasks(page)).not.toContain('fig-dev-m2-nonherm:make-hermitian');
    await slider(fig, 5).fill('0');
    await expect.poll(() => on(fig, 'herm')).toBe(true);
    await expect.poll(() => tasks(page)).toContain('fig-dev-m2-nonherm:make-hermitian');
  });

  test('a step that lands on a Hermitian matrix does not tick make-hermitian', async ({ page }) => {
    const { fig } = await open(page, 'nonherm', true);
    await page.locator('[data-fig="fig-dev-m2-nonherm"]').first().click();
    await expect.poll(() => on(fig, 'proj')).toBe(true);
    expect(await tasks(page)).toEqual([]);
  });

  test('Hermitian: real eigenvalues, overlap 0; real-eigen ticks at a = 2, b = (1, 0, 0)', async ({ page }) => {
    const { fig } = await open(page, 'eigen');
    expect(await num(fig, 'overlap')).toBeCloseTo(0, 9);
    expect(await im(fig, 'lam1')).toBeCloseTo(0, 9);
    expect(await tasks(page)).not.toContain('fig-dev-m2-eigen:real-eigen');
    // sliders in the eigen mode: a, bx, by, bz of custom-hermitian, then θ of exp(iθA)
    await slider(fig, 0).fill('2');
    await slider(fig, 1).fill('1');
    await slider(fig, 2).fill('0');
    await slider(fig, 3).fill('0');
    await expect.poll(() => num(fig, 'lam1')).toBeCloseTo(1, 6);
    expect(await num(fig, 'lam2')).toBeCloseTo(3, 6);
    expect(await num(fig, 'trSum')).toBeCloseTo(4, 6);
    expect(await num(fig, 'detProd')).toBeCloseTo(3, 6);
    await expect.poll(() => tasks(page)).toContain('fig-dev-m2-eigen:real-eigen');
  });

  test('f(A) from the spectrum differs from entry-wise application', async ({ page }) => {
    const { fig } = await open(page, 'eigen');
    expect(await num(fig, 'fDiff')).toBeGreaterThan(0.1);
    await chip(fig, 'A²').click();
    await expect.poll(() => num(fig, 'fDiff')).toBeGreaterThan(0.1);
    await expect(ro(fig, 'fA')).toContainText('A²');
  });

  test('rotation: complex eigenvalues shown in the complex plane; non-normal: eigenvectors not orthogonal', async ({ page }) => {
    const { fig } = await open(page, 'rotation');
    expect(Math.abs(await im(fig, 'lam1'))).toBeCloseTo(Math.sin(Math.PI / 3), 6);
    expect(await num(fig, 'lam1')).toBeCloseTo(0.5, 6);
    expect(await num(fig, 'overlap')).toBeCloseTo(0, 9);
    await chip(fig, 'לא נורמלית').click();
    await expect.poll(() => num(fig, 'overlap')).toBeCloseTo(Math.SQRT1_2, 6);
    expect(await im(fig, 'lam1')).toBeCloseTo(0, 9);
  });

  test('degenerate: s = 0 makes the eigenvalues equal and ticks the task from the learner, not from a step', async ({ page }) => {
    const { fig } = await open(page, 'degenerate');
    expect(await num(fig, 'lam2')).toBeCloseTo(3, 6);
    await slider(fig, 0).fill('0');
    await expect.poll(() => num(fig, 'lam1')).toBeCloseTo(2, 6);
    expect(await num(fig, 'lam2')).toBeCloseTo(2, 6);
    await expect.poll(() => tasks(page)).toContain('fig-dev-m2-degenerate:degenerate');
  });

  test('a step to s = 0 does not tick the degenerate task', async ({ page }) => {
    const { fig } = await open(page, 'degenerate', true);
    await page.locator('[data-fig="fig-dev-m2-degenerate"]').first().click();
    await expect.poll(() => num(fig, 'lam2')).toBeCloseTo(2, 6);
    expect(await tasks(page)).toEqual([]);
  });

  test('commute: B along the axis of A gives ‖[A,B]‖ = 0, a common eigenbasis, and ticks the task', async ({ page }) => {
    const { fig } = await open(page, 'commute');
    expect(await num(fig, 'comm')).toBeGreaterThan(1);
    expect(await ro(fig, 'common').locator('[data-value]').getAttribute('data-num')).toBe('0');
    expect(await tasks(page)).not.toContain('fig-dev-m2-commute:commute');
    // sliders in the commute mode: B a, bx, by, bz, then χ, γ; A = H has b = (1, 0, 1)/√2
    await slider(fig, 1).fill('0.5');
    await slider(fig, 3).fill('0.5');
    await expect.poll(() => num(fig, 'comm')).toBeLessThan(1e-6);
    expect(await ro(fig, 'common').locator('[data-value]').getAttribute('data-num')).toBe('1');
    await expect.poll(() => tasks(page)).toContain('fig-dev-m2-commute:commute');
  });

  test('a basis change keeps tr and det', async ({ page }) => {
    const { fig } = await open(page, 'commute');
    const tr = await num(fig, 'tr');
    const det = await num(fig, 'det');
    await slider(fig, 4).fill('73');
    await slider(fig, 5).fill('140');
    await expect.poll(() => num(fig, 'trP')).toBeCloseTo(tr, 9);
    expect(await num(fig, 'detP')).toBeCloseTo(det, 9);
  });

  test('no sideways overflow at 390 px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 800 });
    await open(page, 'eigen');
    const w = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
    expect(w[0]).toBeLessThanOrEqual(w[1]);
  });
});
