import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 5.2, the infinite well: WellExplorer in levels mode (fig-5-2a) and in evolve mode (fig-5-2b). */

const LESSON = '/lessons/5-2/';
const T = 4 / Math.PI; // revival time 4mL²/πħ in the figure's units (ħ = m = 1, L = 1)

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
const slider = (fig: Locator, label: string) => fig.locator('label.slider', { hasText: label }).locator('input[type=range]');

/** Bring a figure into view, wait for its island, stop text steps from driving it, and reset it. */
async function ready(page: Page, fig: string) {
  const f = page.locator(`#${fig}`);
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס' }).click();
  return f;
}

test.describe('lesson 5.2: the infinite well', () => {
  test('both figures draw, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    for (const id of ['fig-5-2a', 'fig-5-2b']) {
      const c = page.locator(`#${id} canvas`).first();
      await c.scrollIntoViewIfNeeded();
      await hydrated(c);
      await expect(page.locator(`#${id} .sim-stage`)).toHaveCSS('direction', 'ltr');
      await expect.poll(() => inked(c), { message: id }).toBeGreaterThan(200);
    }
    expect(errors).toEqual([]);
  });

  test('levels: E₁ = π²/2 exactly, the arrow keys reach n = 4 with three nodes, and nodes-3 ticks', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-5-2a');
    expect(await num(fig, 'n')).toBe(1);
    expect(await num(fig, 'E')).toBeCloseTo(Math.PI ** 2 / 2, 8);
    expect(await num(fig, 'nodes')).toBe(0);
    expect((await tasks(page))['fig-5-2a:nodes-3']).toBeFalsy();
    await fig.locator('canvas').focus();
    for (let k = 0; k < 3; k++) await page.keyboard.press('ArrowUp');
    await expect.poll(() => num(fig, 'n')).toBe(4);
    expect(await num(fig, 'E')).toBeCloseTo((16 * Math.PI ** 2) / 2, 8); // E₄ = 16 E₁
    expect(await num(fig, 'nodes')).toBe(3);
    await expect.poll(async () => (await tasks(page))['fig-5-2a:nodes-3']).toBeTruthy();
  });

  test('levels: widening the well to L = 2 divides E₁ by four (the Predict)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-5-2a');
    await slider(fig, 'L:').fill('2');
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(Math.PI ** 2 / 8, 6);
  });

  test('a text step sets the figure and never ticks a task', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-5-2a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    // the step at #nodes selects n = 4, the level with three nodes: still no task may tick
    const step = page.locator('#nodes');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 'n')).toBe(4);
    expect(await num(fig, 'nodes')).toBe(3);
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-5-2a:nodes-3']).toBeFalsy();
  });

  test('evolve: half a density period of (ψ₁ + ψ₂)/√2 puts ⟨x⟩ at L/2 + 16L/9π²', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-5-2b');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    const step = page.locator('#time-evolution');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 't')).toBeCloseTo(T / 6, 5);
    expect(await num(fig, 'Ex')).toBeCloseTo(0.5 + 16 / (9 * Math.PI ** 2), 3);
    expect(await num(fig, 'Eh')).toBeCloseTo((5 * Math.PI ** 2) / 4, 6); // (E₁ + E₂)/2 = 5π²/4
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
  });

  test('evolve: T = 4L²/π, the learner moving t to T ticks revival, and the norm stays 1', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-5-2b');
    expect(await num(fig, 'T')).toBeCloseTo(T, 8);
    expect((await tasks(page))['fig-5-2b:revival']).toBeFalsy();
    const ex0 = await num(fig, 'Ex');
    // the t slider has 301 positions over [0, 1.5 T]: position 200 is T
    await slider(fig, 't:').fill('100');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(T / 2, 6);
    expect(await num(fig, 'Ex')).toBeCloseTo(1 - ex0, 3); // the mirror image at T/2 (result 5.2.7 (b))
    await slider(fig, 't:').fill('200');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(T, 6);
    expect(await num(fig, 'Ex')).toBeCloseTo(ex0, 6);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
    await expect.poll(async () => (await tasks(page))['fig-5-2b:revival']).toBeTruthy();
  });

  test('the revival step loads the half-well packet and ticks nothing', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-5-2b');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    const step = page.locator('#revival');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 't')).toBe(0);
    // the packet sits in the left half: ⟨x⟩ < L/2, and ⟨H⟩ is close to 4E₁ (the truncated series of example 6)
    expect(await num(fig, 'Ex')).toBeLessThan(0.3);
    expect(await num(fig, 'Eh') / (Math.PI ** 2 / 2)).toBeGreaterThan(3.7); // 3.83 with n ≤ 9
    expect(await num(fig, 'Eh') / (Math.PI ** 2 / 2)).toBeLessThan(4);
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-5-2b:revival']).toBeFalsy();
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-5.2-n-zero', 'Q-5.2-energy-prob', 'Q-5.2-nodes', 'Q-5.2-probs-constant', 'Q-5.2-delta-p']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-5-2-"]');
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
