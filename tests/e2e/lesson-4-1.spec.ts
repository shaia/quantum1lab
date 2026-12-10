import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 4.1, the position basis and the wave function: WaveFunctionView (fig-4-1a). */

const LESSON = '/lessons/4-1/';
const FIG = 'fig-4-1a';

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
/** sliders in DOM order: a, b, sigma, x0, then k0 (phase-twist) or the separation (two-bumps) */
const slider = (fig: Locator, i: number) => fig.locator('input[type=range]').nth(i);
const chip = (fig: Locator, name: string) => fig.getByRole('button', { name, exact: true });

/** Bring the figure into view, wait for its island, stop text steps from driving it, and reset it. */
async function ready(page: Page) {
  const f = page.locator(`#${FIG}`);
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס' }).click();
  return f;
}

/** Click a text step by its id and wait for the figure to follow. */
async function step(page: Page, id: string) {
  const s = page.locator(`#${id}`);
  await s.scrollIntoViewIfNeeded();
  await s.click();
  await page.waitForTimeout(300);
}

test.describe('lesson 4.1: the position basis and the wave function', () => {
  test('the figure draws, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    const c = page.locator(`#${FIG} canvas`).first();
    await c.scrollIntoViewIfNeeded();
    await hydrated(c);
    await expect(page.locator(`#${FIG} .sim-stage`)).toHaveCSS('direction', 'ltr');
    await expect.poll(() => inked(c)).toBeGreaterThan(200);
    expect(errors).toEqual([]);
  });

  test('the Gaussian of the props: norm 1, Δx = σ = 1, and P(−σ < x < σ) = erf(1/√2)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 6);
    expect(await num(fig, 'mean')).toBeCloseTo(0, 6);
    expect(await num(fig, 'dx')).toBeCloseTo(1, 6);
    expect(await num(fig, 'prob')).toBeCloseTo(0.682689, 5);
  });

  test('the grid step: a cell of width 0.1 at the centre holds 0.040', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator(`#${FIG}`);
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await step(page, 'grid');
    await expect.poll(() => num(fig, 'prob')).toBeCloseTo(0.0398776, 5); // erf(0.05/√2)
  });

  test('the unnormalised Gaussian reads ∫|ψ|² = √(2π) and the constant (2π)^(−1/4); the toggle ticks normalise', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator(`#${FIG}`);
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await step(page, 'inner-product');
    await expect.poll(() => num(fig, 'norm')).toBeCloseTo(Math.sqrt(2 * Math.PI), 5);
    expect(await num(fig, 'nconst')).toBeCloseTo((2 * Math.PI) ** -0.25, 5);
    expect((await tasks(page))[`${FIG}:normalise`]).toBeFalsy();
    await freezeSteps(page);
    await chip(fig, 'נרמול').click();
    await expect.poll(() => num(fig, 'norm')).toBeCloseTo(1, 6);
    await expect.poll(async () => (await tasks(page))[`${FIG}:normalise`]).toBeTruthy();
  });

  test('two bumps (σ = 0.7, centres ±2): ⟨x⟩ = 0, Δx = 2.103, P(|x| < 0.5) = 0.024, and nothing ticks from the step', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator(`#${FIG}`);
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await step(page, 'expectation');
    await expect.poll(() => num(fig, 'dx')).toBeCloseTo(2.10324, 3);
    expect(await num(fig, 'mean')).toBeCloseTo(0, 6);
    expect(await num(fig, 'prob')).toBeCloseTo(0.024335, 3);
    expect(await num(fig, 'meanf')).toBeCloseTo(2.10324 ** 2, 2);
    expect((await tasks(page))[`${FIG}:half`]).toBeFalsy();
  });

  test('the learner choosing [0, 8] on the two bumps ticks half', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator(`#${FIG}`);
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await step(page, 'expectation');
    await freezeSteps(page);
    await slider(fig, 1).fill('8');
    await slider(fig, 0).fill('0');
    await expect.poll(() => num(fig, 'prob')).toBeCloseTo(0.5, 3);
    await expect.poll(async () => (await tasks(page))[`${FIG}:half`]).toBeTruthy();
  });

  test('the spread step: ⟨x²⟩ = 4.25 while Δx = 0.5', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator(`#${FIG}`);
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await step(page, 'spread');
    await expect.poll(() => num(fig, 'meanf')).toBeCloseTo(4.25, 4);
    expect(await num(fig, 'dx')).toBeCloseTo(0.5, 5);
  });

  test('the phase step keeps the density; moving k₀ by the learner ticks same-density, the step does not', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator(`#${FIG}`);
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await step(page, 'phase');
    await expect.poll(() => num(fig, 'prob')).toBeCloseTo(0.682689, 5);
    expect(await num(fig, 'dx')).toBeCloseTo(1, 6);
    expect((await tasks(page))[`${FIG}:same-density`]).toBeFalsy();
    await freezeSteps(page);
    await slider(fig, 4).fill('4');
    await expect.poll(async () => (await tasks(page))[`${FIG}:same-density`]).toBeTruthy();
    expect(await num(fig, 'prob')).toBeCloseTo(0.682689, 5);
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-4.1-delta-normalisation', 'Q-4.1-born-density', 'Q-4.1-prob-interval', 'Q-4.1-sandwich', 'Q-4.1-units']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-4-1-"]');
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
