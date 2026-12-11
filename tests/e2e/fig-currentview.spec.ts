import { expect, test, type Locator, type Page } from '@playwright/test';
import { hydrated, inked, progress } from './helpers';

/** CurrentView on the test-only page /dev/fig-currentview/ (ids fig-dev-cv-<key>). */

const KEYS = ['plane', 'standing', 'counter', 'evanescent', 'tasks'];

const open = async (page: Page, key: string, steps = false) => {
  await page.goto(steps ? '/dev/fig-currentview/?steps' : '/dev/fig-currentview/');
  const fig = page.locator(`#fig-dev-cv-${key}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas'));
  if (steps) await page.waitForTimeout(400);
  return fig;
};

const ro = (fig: Locator, name: string) => fig.locator(`[data-readout="${name}"]`);
const num = async (fig: Locator, name: string) => Number(await ro(fig, name).locator('[data-num]').first().getAttribute('data-num'));
const tasks = async (page: Page) => Object.keys((await progress(page))?.tasks ?? {});
const slider = (fig: Locator, i: number) => fig.locator('input[type=range]').nth(i);
const chip = (fig: Locator, name: string) => fig.getByRole('button', { name, exact: true });

test.describe('CurrentView', () => {
  test('plane preset renders with no console errors and exact read-outs', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    page.on('pageerror', (e) => errors.push(String(e)));

    const fig = await open(page, 'plane');
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(50);
    await expect(fig.locator('.sim-stage')).toHaveCSS('direction', 'ltr');
    await expect(slider(fig, 0)).toHaveAttribute('dir', 'ltr');

    for (const k of ['j', 'rho', 'vg', 'vph', 't']) {
      expect(Number.isFinite(await num(fig, k)), k).toBe(true);
    }
    // k = 2, A = 1 -> j = 2, rho = 1, vg = 2, vph = 1
    expect(await num(fig, 'j')).toBeCloseTo(2, 9);
    expect(await num(fig, 'rho')).toBeCloseTo(1, 9);
    expect(await num(fig, 'vg')).toBeCloseTo(2, 9);
    expect(await num(fig, 'vph')).toBeCloseTo(1, 9);
    expect(errors).toEqual([]);
  });

  test('standing preset keeps j = 0 when global phase φ changes', async ({ page }) => {
    const fig = await open(page, 'standing');
    expect(await num(fig, 'j')).toBe(0);
    expect(await num(fig, 'rho')).toBeCloseTo(1, 9);
    // slider 2 is phi in degrees (0..360)
    await slider(fig, 2).fill('120');
    await expect.poll(() => num(fig, 'j')).toBe(0);
    expect(await num(fig, 'rho')).toBeCloseTo(1, 9);
  });

  test('counter preset shows jinc, jref, R and cancels j when A = B', async ({ page }) => {
    const fig = await open(page, 'counter');
    // k = 2, A = 1, B = 0.5 -> j = 1.5, jinc = 2, jref = -0.5, R = 0.25, rho = 2.25
    expect(await num(fig, 'j')).toBeCloseTo(1.5, 9);
    expect(await num(fig, 'jinc')).toBeCloseTo(2, 9);
    expect(await num(fig, 'jref')).toBeCloseTo(-0.5, 9);
    expect(await num(fig, 'R')).toBeCloseTo(0.25, 9);
    expect(await num(fig, 'rho')).toBeCloseTo(2.25, 9);
    // slider 2 is B
    await slider(fig, 2).fill('1');
    await expect.poll(() => num(fig, 'j')).toBeCloseTo(0, 9);
    expect(await num(fig, 'R')).toBeCloseTo(1, 9);
  });

  test('evanescent preset disables play, has j = 0 at D = 0, and flows when D > 0', async ({ page }) => {
    const fig = await open(page, 'evanescent');
    await expect(fig.getByRole('button', { name: 'הפעלה' })).toBeDisabled();
    await expect(ro(fig, 't')).toHaveCount(0);
    expect(await num(fig, 'j')).toBe(0);
    // slider 2 is D; kappa = 0.8, C = 1, theta = pi/2 -> at D = 0.5, j = 0.8
    await slider(fig, 2).fill('0.5');
    await expect.poll(() => num(fig, 'j')).toBeCloseTo(0.8, 6);
    // slider 3 is theta in degrees; at 0 deg -> j = 0
    await slider(fig, 3).fill('0');
    await expect.poll(async () => Math.abs(await num(fig, 'j'))).toBeLessThan(1e-9);
  });

  test('play/pause advances t and stops cleanly on pause', async ({ page }) => {
    const fig = await open(page, 'plane');
    const t0 = await num(fig, 't');
    await fig.getByRole('button', { name: 'הפעלה' }).click();
    await expect.poll(() => num(fig, 't')).toBeGreaterThan(t0 + 0.05);
    await fig.getByRole('button', { name: 'עצירה' }).click();
    const tStop = await num(fig, 't');
    await page.waitForTimeout(200);
    expect(await num(fig, 't')).toBeCloseTo(tStop, 6);
  });

  test('tasks tick only from learner moves and never from a Step', async ({ page }) => {
    const fig = await open(page, 'tasks');
    expect(await tasks(page)).toEqual([]);

    // reverse-current on plane: set k = -1.5 (slider 0)
    await slider(fig, 0).fill('-1.5');
    await expect.poll(() => tasks(page)).toContain('fig-dev-cv-tasks:reverse-current');

    // cancel-current on counter: switch to counter, set B = 1 (slider 2)
    await chip(fig, 'צירוף גלים נגדיים').click();
    expect(await tasks(page)).not.toContain('fig-dev-cv-tasks:cancel-current');
    await slider(fig, 2).fill('1');
    await expect.poll(() => tasks(page)).toContain('fig-dev-cv-tasks:cancel-current');

    // global-phase on standing: switch to standing, move phi to 90 deg (slider 2)
    await chip(fig, 'גל עומד').click();
    expect(await tasks(page)).not.toContain('fig-dev-cv-tasks:global-phase');
    await slider(fig, 2).fill('90');
    await expect.poll(() => tasks(page)).toContain('fig-dev-cv-tasks:global-phase');

    // evanescent-flow on evanescent: switch to evanescent, raise D to 0.6 (slider 2)
    await chip(fig, 'גל דועך').click();
    expect(await tasks(page)).not.toContain('fig-dev-cv-tasks:evanescent-flow');
    await slider(fig, 2).fill('0.6');
    await expect.poll(() => tasks(page)).toContain('fig-dev-cv-tasks:evanescent-flow');
  });

  test('a Step sets state and ticks nothing even when the state satisfies a task', async ({ page }) => {
    const fig = await open(page, 'tasks', true);
    await page.locator('.step[data-fig="fig-dev-cv-tasks"]').first().evaluate((el) => (el as HTMLElement).click());
    await expect.poll(() => num(fig, 'j')).toBeCloseTo(0, 9);
    expect(await num(fig, 'R')).toBeCloseTo(1, 9);
    expect(await tasks(page)).toEqual([]);
  });

  test('every figure draws and nothing causes horizontal overflow at 390 px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/dev/fig-currentview/');
    for (const key of KEYS) {
      const canvas = page.locator(`#fig-dev-cv-${key} canvas`);
      await canvas.scrollIntoViewIfNeeded();
      await hydrated(canvas);
      await expect.poll(() => inked(canvas), { message: key }).toBeGreaterThan(50);
    }
    const { sw, cw } = await page.evaluate(() => ({
      sw: document.documentElement.scrollWidth,
      cw: document.documentElement.clientWidth,
    }));
    expect(sw).toBeLessThanOrEqual(cw);
  });
});
