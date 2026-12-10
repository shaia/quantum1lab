import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 2.2, bases and representations: KetPlane in basis mode (fig-2-2a). */

const LESSON = '/lessons/2-2/';
const S = Math.SQRT1_2;

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const primed = (fig: Locator) => fig.locator('[data-readout="sumSq"]').getAttribute('data-primed').then(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
const slider = (fig: Locator, label: string) => fig.locator('label.slider', { hasText: label }).locator('input[type=range]');

/** Bring the figure into view, wait for its island, stop text steps from driving it, and reset it. */
async function ready(page: Page) {
  const f = page.locator('#fig-2-2a');
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס' }).click();
  return f;
}

test.describe('lesson 2.2: bases and representations', () => {
  test('the figure draws, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    const c = page.locator('#fig-2-2a canvas').first();
    await c.scrollIntoViewIfNeeded();
    await hydrated(c);
    await expect(page.locator('#fig-2-2a .sim-stage')).toHaveCSS('direction', 'ltr');
    await expect.poll(() => inked(c)).toBeGreaterThan(200);
    expect(errors).toEqual([]);
  });

  test('initial state: |c₁| = |c₂| = 1/√2, β = 30°, and Σ|c|² is 1 in both bases', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect(await num(fig, 'c1')).toBeCloseTo(S, 5);
    expect(await num(fig, 'c2')).toBeCloseTo(S, 5);
    expect(await num(fig, 'beta')).toBeCloseTo(30, 3);
    expect(await num(fig, 'c1p')).toBeCloseTo(0.846467, 4);
    expect(await num(fig, 'c2p')).toBeCloseTo(0.532441, 4);
    expect(await num(fig, 'sumSq')).toBeCloseTo(1, 5);
    expect(await primed(fig)).toBeCloseTo(1, 5);
    expect(await num(fig, 'orthoCheck')).toBeLessThan(1e-9);
  });

  test('the Explore step β = 45°, γ = 0 gives |c′| = (cos 30°, sin 30°)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-2-2a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    // the step at #representation sets β = 45°, γ = 0 (|1′⟩ = |u₊⟩)
    const step = page.locator('#representation');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 'beta')).toBeCloseTo(45, 3);
    expect(await num(fig, 'c1p')).toBeCloseTo(Math.sqrt(3) / 2, 4);
    expect(await num(fig, 'c2p')).toBeCloseTo(0.5, 4);
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-2-2a:basis-zero']).toBeFalsy();
  });

  test('the learner choosing β = 45°, γ = 60° makes c₂′ vanish, |c₁′| = 1, and basis-zero ticks', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect((await tasks(page))['fig-2-2a:basis-zero']).toBeFalsy();
    await slider(fig, 'β:').fill('45');
    await slider(fig, 'γ:').fill('60');
    await expect.poll(() => num(fig, 'gamma')).toBeCloseTo(60, 3);
    expect(await num(fig, 'c2p')).toBeLessThan(1e-4);
    expect(await num(fig, 'c1p')).toBeCloseTo(1, 4);
    expect(await primed(fig)).toBeCloseTo(1, 5);
    await expect.poll(async () => (await tasks(page))['fig-2-2a:basis-zero']).toBeTruthy();
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-2.2-coefficient-formula', 'Q-2.2-coefficient', 'Q-2.2-completeness-identity', 'Q-2.2-nonorthogonal', 'Q-2.2-column-other-basis']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-2-2-"]');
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
