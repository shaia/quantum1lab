import { expect, test, type Locator, type Page } from '@playwright/test';
import { hydrated, inked, progress } from './helpers';

/** FourierPair on the test-only page /dev/fig-fourierpair/ (ids fig-dev-fp-<key>). */

const KEYS = ['gaussian', 'box', 'exp-abs', 'two-gaussians', 'packet', 'q-gaussian', 'q-packet', 'tasks'];

const open = async (page: Page, key: string, steps = false) => {
  await page.goto(steps ? '/dev/fig-fourierpair/?steps' : '/dev/fig-fourierpair/');
  const fig = page.locator(`#fig-dev-fp-${key}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas'));
  if (steps) await page.waitForTimeout(400);
  return fig;
};

const ro = (fig: Locator, name: string) => fig.locator(`[data-readout="${name}"]`);
const num = async (fig: Locator, name: string) => Number(await ro(fig, name).locator('[data-num]').first().getAttribute('data-num'));
const tasks = async (page: Page) => Object.keys((await progress(page))?.tasks ?? {});
/** sliders in DOM order: sigma first, then k0 (packet) or sep (two-gaussians) */
const slider = (fig: Locator, i = 0) => fig.locator('input[type=range]').nth(i);

test.describe('FourierPair', () => {
  test('renders with no console errors and every read-out has a number', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    page.on('pageerror', (e) => errors.push(String(e)));
    const fig = await open(page, 'gaussian');
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(50);
    await expect(fig.locator('.sim-stage')).toHaveCSS('direction', 'ltr');
    await expect(slider(fig)).toHaveAttribute('dir', 'ltr');
    for (const k of ['dx', 'dk', 'product', 'norm']) expect(Number.isFinite(await num(fig, k)), k).toBe(true);
    expect(await num(fig, 'dx')).toBeCloseTo(1, 12);
    expect(await num(fig, 'dk')).toBeCloseTo(0.5, 12);
    expect(await num(fig, 'product')).toBeCloseTo(0.5, 12);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
    expect(errors).toEqual([]);
  });

  test('quantum mode reads dp, not dk, and shows the bound ħ/2', async ({ page }) => {
    const fig = await open(page, 'q-gaussian');
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(50);
    await expect(ro(fig, 'dk')).toHaveCount(0);
    expect(await num(fig, 'dp')).toBeCloseTo(1 / 1.2, 10);
    await expect(ro(fig, 'product')).toContainText('ħ/2');
  });

  test('the box has an infinite Δk; exp-abs has a product of 1/√2', async ({ page }) => {
    const box = await open(page, 'box');
    expect(await num(box, 'dk')).toBe(Infinity);
    await expect(ro(box, 'dk').locator('[data-value]')).toHaveText('∞');
    const ex = await open(page, 'exp-abs');
    expect(await num(ex, 'product')).toBeCloseTo(Math.SQRT1_2, 12);
  });

  test('the sigma slider and the arrow keys change the read-outs (Δx Δk stays ½ for a Gaussian)', async ({ page }) => {
    const fig = await open(page, 'gaussian');
    await slider(fig).fill('0.5');
    await expect.poll(() => num(fig, 'dx')).toBeCloseTo(0.5, 12);
    expect(await num(fig, 'dk')).toBeCloseTo(1, 12);
    expect(await num(fig, 'product')).toBeCloseTo(0.5, 12);
    await fig.locator('canvas').focus();
    await page.keyboard.press('ArrowRight');
    await expect.poll(() => num(fig, 'dx')).toBeCloseTo(0.55, 12);
    await page.keyboard.press('Shift+ArrowLeft');
    await expect.poll(() => num(fig, 'dx')).toBeCloseTo(0.3, 12);
  });

  test('tasks tick from the learner and not from a step', async ({ page }) => {
    const fig = await open(page, 'tasks');
    // the box at sigma 1: nothing holds yet
    expect(await tasks(page)).toEqual([]);
    await slider(fig).fill('0.3');
    await expect.poll(() => tasks(page)).toContain('fig-dev-fp-tasks:narrow');
    // minimum: choose the Gaussian chip
    await fig.getByRole('button', { name: 'גאוסיאן', exact: true }).click();
    await expect.poll(() => tasks(page)).toContain('fig-dev-fp-tasks:minimum');
    // shifted: packet, then k0 = 3
    await fig.getByRole('button', { name: 'חבילת גלים' }).click();
    await slider(fig, 1).fill('3');
    await expect.poll(() => tasks(page)).toContain('fig-dev-fp-tasks:shifted');
    // fringes: two gaussians, sep >= 4
    await fig.getByRole('button', { name: 'שני גאוסיאנים' }).click();
    await slider(fig, 1).fill('4.5');
    await expect.poll(() => tasks(page)).toContain('fig-dev-fp-tasks:fringes');
  });

  test('a Step sets the state and ticks nothing, even when the state satisfies tasks', async ({ page }) => {
    const fig = await open(page, 'tasks', true);
    await page.locator('.step[data-fig="fig-dev-fp-tasks"]').first().evaluate((el) => (el as HTMLElement).click());
    await expect.poll(() => num(fig, 'dx')).toBeCloseTo(0.3, 12);
    expect(await num(fig, 'product')).toBeCloseTo(0.5, 12);
    expect(await tasks(page)).toEqual([]);
  });

  test('every figure draws, and nothing widens the page at 390 px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/dev/fig-fourierpair/');
    for (const key of KEYS) {
      const canvas = page.locator(`#fig-dev-fp-${key} canvas`);
      await canvas.scrollIntoViewIfNeeded();
      await hydrated(canvas);
      await expect.poll(() => inked(canvas), { message: key }).toBeGreaterThan(50);
    }
    const { sw, cw } = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth }));
    expect(sw).toBeLessThanOrEqual(cw);
  });
});
