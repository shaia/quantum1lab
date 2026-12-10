import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 5.1, the time-independent Schrödinger equation in 1D: ShootingMethod (fig-5-1a), finite well V0 = 8, a = 1. */

const LESSON = '/lessons/5-1/';
/** the three levels of the finite well V0 = 8, a = 1 (ħ = m = 1), roots of z tan z = √(16 − z²) and −z cot z = √(16 − z²) */
const LEVELS = [-7.215806, -4.938235, -1.536891];

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
/** the slider whose label starts with `key:` (E, V₀) */
const slider = (fig: Locator, key: string) =>
  fig.locator('label.slider').filter({ hasText: new RegExp(`^${key}:`) }).locator('input[type=range]');

/**
 * The learner's walk: set E at `from` and raise it in slider steps of 0.005 until the tail sign changes from `sign`.
 * Adjacent trial energies 0.005 apart bracket a level to well under 1 % of its height above the bottom (V = −8).
 */
async function walkUp(fig: Locator, from: number, sign: number) {
  for (let k = 0; k < 12; k++) {
    const E = Math.round((from + 0.005 * k) * 1000) / 1000;
    await slider(fig, 'E').fill(String(E));
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(E, 5);
    if ((await num(fig, 'tail')) === -sign) return E;
  }
  throw new Error(`the tail never left sign ${sign} above E = ${from}`);
}

/** Bring the figure into view, wait for its island, stop text steps from driving it, and reset it. */
async function ready(page: Page) {
  const f = page.locator('#fig-5-1a');
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס' }).click();
  return f;
}

/** Click a text step and wait until the figure shows its energy. */
async function step(page: Page, fig: Locator, id: string, E: number) {
  const s = page.locator(`#${id}`);
  await s.scrollIntoViewIfNeeded();
  await s.click();
  await expect.poll(() => num(fig, 'E')).toBeCloseTo(E, 5);
}

test.describe('lesson 5.1: the stationary Schrödinger equation in 1D', () => {
  test('the figure draws, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    const c = page.locator('#fig-5-1a canvas').first();
    await c.scrollIntoViewIfNeeded();
    await hydrated(c);
    await expect(page.locator('#fig-5-1a .sim-stage')).toHaveCSS('direction', 'ltr');
    await expect.poll(() => inked(c)).toBeGreaterThan(200);
    expect(errors).toEqual([]);
  });

  test('the props: E = −7.5 lies below the ground level, so the tail runs up with no node', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect(await num(fig, 'E')).toBeCloseTo(-7.5, 6);
    expect(await num(fig, 'tail')).toBe(1);
    expect(await num(fig, 'nodes')).toBe(0);
  });

  test('the shooting step (E = −7) flips the tail and adds a node, and ticks nothing', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-5-1a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await step(page, fig, 'shooting', -7);
    expect(await num(fig, 'tail')).toBe(-1);
    expect(await num(fig, 'nodes')).toBe(1);
    // the step below the bottom of the well must not tick no-solution-below, even after the 1 s it needs
    await step(page, fig, 'above-minimum', -8.5);
    await page.waitForTimeout(1500);
    expect((await tasks(page))['fig-5-1a:no-solution-below']).toBeFalsy();
  });

  test('find-ground: the learner brackets the ground level to 1 % and the task ticks', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect((await tasks(page))['fig-5-1a:find-ground']).toBeFalsy();
    const above = await walkUp(fig, -7.245, 1);
    expect(above).toBeGreaterThan(LEVELS[0] - 0.01);
    expect(above).toBeLessThan(LEVELS[0] + 0.01);
    await expect.poll(() => num(fig, 'found')).toBe(1);
    const vals = (await fig.locator('[data-readout="found"]').getAttribute('data-vals')) ?? '';
    expect(Number(vals.split(',')[0])).toBeCloseTo(LEVELS[0], 2);
    await expect.poll(async () => (await tasks(page))['fig-5-1a:find-ground']).toBeTruthy();
  });

  test('find-third: bracketing the level with two nodes ticks the task', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    // below the third level two nodes, above it three (nodes = levels below E); the tail runs up below it
    await slider(fig, 'E').fill('-1.565');
    await expect.poll(() => num(fig, 'nodes')).toBe(2);
    const above = await walkUp(fig, -1.565, await num(fig, 'tail'));
    expect(above).toBeGreaterThan(LEVELS[2] - 0.01);
    expect(await num(fig, 'nodes')).toBe(3);
    await expect.poll(async () => (await tasks(page))['fig-5-1a:find-third']).toBeTruthy();
  });

  test('no-solution-below: the learner holds E under the bottom for a second', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    await slider(fig, 'E').fill('-8.5');
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(-8.5, 5);
    expect(await num(fig, 'nodes')).toBe(0);
    await expect.poll(async () => (await tasks(page))['fig-5-1a:no-solution-below'], { timeout: 4000 }).toBeTruthy();
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-5.1-separation', 'Q-5.1-psi-continuous', 'Q-5.1-classify-energies', 'Q-5.1-shooting', 'Q-5.1-degenerate']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-5-1-"]');
    await expect(examples).toHaveCount(6);
    await expect(examples.first().locator('details').first()).not.toHaveAttribute('open', '');
  });

  test('no sideways scroll at 390 px, with every solution open', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(LESSON);
    await page.evaluate(() => document.querySelectorAll('details').forEach((d) => d.setAttribute('open', '')));
    const { sw, cw } = await page.evaluate(() => ({
      sw: document.documentElement.scrollWidth,
      cw: document.documentElement.clientWidth,
    }));
    expect(sw).toBeLessThanOrEqual(cw);
  });
});
