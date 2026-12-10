import { expect, test, type Locator, type Page } from '@playwright/test';
import { hydrated, inked, progress } from './helpers';

/** WaveFunctionView on the test-only page /dev/fig-wavefunctionview/ (ids fig-dev-wfv-<key>). */

const KEYS = ['gaussian', 'two-bumps', 'box', 'exp-abs', 'phase-twist', 'unnormalised', 'tasks'];

const open = async (page: Page, key: string, steps = false) => {
  await page.goto(steps ? '/dev/fig-wavefunctionview/?steps' : '/dev/fig-wavefunctionview/');
  const fig = page.locator(`#fig-dev-wfv-${key}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas'));
  if (steps) await page.waitForTimeout(400);
  return fig;
};

const ro = (fig: Locator, name: string) => fig.locator(`[data-readout="${name}"]`);
const num = async (fig: Locator, name: string) => Number(await ro(fig, name).locator('[data-num]').first().getAttribute('data-num'));
const tasks = async (page: Page) => Object.keys((await progress(page))?.tasks ?? {});
/** sliders in DOM order: a, b, sigma, x0, then k0 (phase-twist) or the separation (two-bumps) */
const slider = (fig: Locator, i: number) => fig.locator('input[type=range]').nth(i);
const chip = (fig: Locator, name: string) => fig.getByRole('button', { name, exact: true });

test.describe('WaveFunctionView', () => {
  test('renders with no console errors and every read-out has a number', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    page.on('pageerror', (e) => errors.push(String(e)));
    const fig = await open(page, 'gaussian');
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(50);
    await expect(fig.locator('.sim-stage')).toHaveCSS('direction', 'ltr');
    await expect(slider(fig, 0)).toHaveAttribute('dir', 'ltr');
    for (const k of ['prob', 'norm', 'mean', 'dx', 'meanf']) expect(Number.isFinite(await num(fig, k)), k).toBe(true);
    // gaussian, sigma 1, [-1, 1]: erf(1/sqrt 2)
    expect(await num(fig, 'prob')).toBeCloseTo(0.6826894921, 6);
    expect(await num(fig, 'norm')).toBe(1);
    expect(await num(fig, 'mean')).toBeCloseTo(0, 9);
    expect(await num(fig, 'dx')).toBeCloseTo(1, 8);
    expect(await num(fig, 'meanf')).toBeCloseTo(1, 8);
    expect(errors).toEqual([]);
  });

  test('every preset draws and gives a norm of 1 when normalised', async ({ page }) => {
    for (const key of ['two-bumps', 'box', 'exp-abs', 'phase-twist']) {
      const fig = await open(page, key);
      await expect.poll(() => inked(fig.locator('canvas')), { message: key }).toBeGreaterThan(50);
      expect(await num(fig, 'norm'), key).toBe(1);
      expect(await num(fig, 'dx'), key).toBeGreaterThan(0.5);
    }
  });

  test('the unnormalised state reads N and the constant that fixes it; the toggle normalises', async ({ page }) => {
    const fig = await open(page, 'unnormalised');
    expect(await num(fig, 'norm')).toBeCloseTo(Math.sqrt(2 * Math.PI), 8);
    expect(await num(fig, 'nconst')).toBeCloseTo(1 / Math.sqrt(Math.sqrt(2 * Math.PI)), 8);
    await chip(fig, 'נרמול').click();
    await expect.poll(() => num(fig, 'norm')).toBe(1);
    await expect(ro(fig, 'nconst')).toHaveCount(0);
  });

  test('the phase twist changes Re and Im but not |psi|^2: the read-outs stay put as k0 moves', async ({ page }) => {
    const fig = await open(page, 'phase-twist');
    const before = [await num(fig, 'prob'), await num(fig, 'dx'), await num(fig, 'norm')];
    await slider(fig, 4).fill('4.5');
    await expect.poll(() => num(fig, 'prob')).toBeCloseTo(before[0]!, 9);
    expect(await num(fig, 'dx')).toBeCloseTo(before[1]!, 9);
    expect(await num(fig, 'norm')).toBeCloseTo(before[2]!, 9);
  });

  test('sliders, keys and a drag change the interval and its probability', async ({ page }) => {
    const fig = await open(page, 'gaussian');
    await slider(fig, 1).fill('2');
    await expect.poll(() => num(fig, 'prob')).toBeCloseTo(0.8185946, 5);
    const canvas = fig.locator('canvas');
    await canvas.focus();
    await page.keyboard.press('ArrowRight');
    await expect.poll(() => num(fig, 'prob')).toBeLessThan(0.8185);
    const box = (await canvas.boundingBox())!;
    const before = await num(fig, 'prob');
    // drag the nearer handle (b, near x = 2) out to the right edge of the window
    await page.mouse.move(box.x + box.width * 0.62, box.y + box.height * 0.5);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * 0.85, box.y + box.height * 0.5, { steps: 5 });
    await page.mouse.up();
    await expect.poll(() => num(fig, 'prob')).toBeGreaterThan(before);
  });

  test('tasks tick from the learner and not from a step', async ({ page }) => {
    const fig = await open(page, 'tasks');
    expect(await tasks(page)).toEqual([]);
    // normalise: from the unnormalised psi to the normalised one
    await chip(fig, 'נרמול').click();
    await expect.poll(() => tasks(page)).toContain('fig-dev-wfv-tasks:normalise');
    // half: two-bumps symmetric about 0, [0, 8] holds one half
    await slider(fig, 0).fill('0');
    await slider(fig, 1).fill('8');
    await expect.poll(() => tasks(page)).toContain('fig-dev-wfv-tasks:half');
    // same-density: phase twist, then k0 moved by more than 1
    await chip(fig, 'גאוסיאן עם פאזה').click();
    expect(await tasks(page)).not.toContain('fig-dev-wfv-tasks:same-density');
    await slider(fig, 4).fill('4');
    await expect.poll(() => tasks(page)).toContain('fig-dev-wfv-tasks:same-density');
  });

  test('a Step sets the state and ticks nothing, even when the state satisfies tasks', async ({ page }) => {
    const fig = await open(page, 'tasks', true);
    await page.locator('.step[data-fig="fig-dev-wfv-tasks"]').first().evaluate((el) => (el as HTMLElement).click());
    await expect.poll(() => num(fig, 'norm')).toBeGreaterThan(1.5);
    expect(await num(fig, 'prob')).toBeGreaterThan(0.1);
    expect(await tasks(page)).toEqual([]);
  });

  test('every figure draws, and nothing widens the page at 390 px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/dev/fig-wavefunctionview/');
    for (const key of KEYS) {
      const canvas = page.locator(`#fig-dev-wfv-${key} canvas`);
      await canvas.scrollIntoViewIfNeeded();
      await hydrated(canvas);
      await expect.poll(() => inked(canvas), { message: key }).toBeGreaterThan(50);
    }
    const { sw, cw } = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth }));
    expect(sw).toBeLessThanOrEqual(cw);
  });
});
