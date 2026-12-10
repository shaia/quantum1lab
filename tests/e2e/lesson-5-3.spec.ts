import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/**
 * Lesson 5.3, the finite well: WellExplorer (preset finite) in fig-5-3a and fig-5-3c, GraphicalQuantization in
 * fig-5-3b. Units of WellExplorer: ħ = m = 1, a = 1, so V0 = z0²/2 and E = −V0 + z²/2. The roots below are the
 * numerical solutions of z tan z = √(z0² − z²) and −z cot z = √(z0² − z²) (screens/tools/lesson-5-3.py).
 */

const LESSON = '/lessons/5-3/';
// z0 = 6: four bound states
const Z6 = [1.344751, 2.678783, 3.985826, 5.225964];
const E6 = Z6.map((z) => -18 + (z * z) / 2);
const POUT6 = [0.007336, 0.031298, 0.080459, 0.192167];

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

test.describe('lesson 5.3: the finite well', () => {
  test('the three figures draw, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    for (const id of ['fig-5-3a', 'fig-5-3b', 'fig-5-3c']) {
      const c = page.locator(`#${id} canvas`).first();
      await c.scrollIntoViewIfNeeded();
      await hydrated(c);
      await expect(page.locator(`#${id} .sim-stage`)).toHaveCSS('direction', 'ltr');
      await expect.poll(() => inked(c), { message: id }).toBeGreaterThan(200);
    }
    expect(errors).toEqual([]);
  });

  test('WellExplorer at z0 = 6: four levels, E and Pout match the roots, nodes = n − 1', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-5-3a');
    expect(await num(fig, 'count')).toBe(4);
    expect(await num(fig, 'E')).toBeCloseTo(E6[0], 4);
    expect(await num(fig, 'Pout')).toBeCloseTo(POUT6[0], 4);
    await fig.locator('canvas').first().focus();
    for (let k = 1; k < 4; k++) {
      await page.keyboard.press('ArrowUp');
      await expect.poll(() => num(fig, 'n')).toBe(k + 1);
      expect(await num(fig, 'E')).toBeCloseTo(E6[k], 4);
      expect(await num(fig, 'nodes')).toBe(k);
      expect(await num(fig, 'Pout')).toBeCloseTo(POUT6[k], 4);
    }
    // the top level of z0 = 6 has Pout = 0.192 < 0.2: forbidden-prob has not ticked
    expect((await tasks(page))['fig-5-3a:forbidden-prob']).toBeFalsy();
  });

  test('the learner shrinking z0 below π/2 leaves one level and ticks shallow-one', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-5-3a');
    expect((await tasks(page))['fig-5-3a:shallow-one']).toBeFalsy();
    await slider(fig, 'z₀').fill('1.2');
    await expect.poll(() => num(fig, 'count')).toBe(1);
    // z0 = 1.2: z = 0.819289, Pout = 0.248 > 0.2, so forbidden-prob ticks too
    expect(await num(fig, 'Pout')).toBeCloseTo(0.248368, 3);
    await expect.poll(async () => (await tasks(page))['fig-5-3a:shallow-one']).toBeTruthy();
    await expect.poll(async () => (await tasks(page))['fig-5-3a:forbidden-prob']).toBeTruthy();
  });

  test('a text step sets the figure and never ticks a task', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-5-3b');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    // the step at #predict-return sets z0 = π/4: one root, but the task one-state is not watched and three-states must not tick
    const step = page.locator('#predict-return');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 'count')).toBe(1);
    expect(await num(fig, 'roots')).toBeCloseTo(0.633159, 4);
    expect(await num(fig, 'energies')).toBeCloseTo(-0.350102, 4);
    await page.waitForTimeout(400);
    const t = await tasks(page);
    expect(t['fig-5-3b:three-states']).toBeFalsy();
    expect(t['fig-5-3b:threshold']).toBeFalsy();
  });

  test('graphical solution: z0 = 6 gives the four roots; the learner reaching three states ticks three-states', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-5-3b');
    expect(await num(fig, 'count')).toBe(4);
    const roots = (await fig.locator('[data-readout="roots"]').getAttribute('data-values'))!.split(',').map(Number);
    expect(roots.length).toBe(4);
    roots.forEach((r, i) => expect(r).toBeCloseTo(Z6[i], 4));
    expect(await num(fig, 'next')).toBeCloseTo(2 * Math.PI, 6);
    await slider(fig, 'z₀').fill('4.2');
    await expect.poll(() => num(fig, 'count')).toBe(3);
    await expect.poll(async () => (await tasks(page))['fig-5-3b:three-states']).toBeTruthy();
  });

  test('the count is ⌈2z0/π⌉ on both sides of the threshold π, and stopping just above it ticks threshold', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-5-3b');
    await slider(fig, 'z₀').fill('3.13');
    await expect.poll(() => num(fig, 'count')).toBe(2);
    await slider(fig, 'z₀').fill('3.16');
    await expect.poll(() => num(fig, 'count')).toBe(3);
    // the new (third, even) state sits close to the rim: E/V0 near 0
    const energies = (await fig.locator('[data-readout="energies"]').getAttribute('data-values'))!.split(',').map(Number);
    expect(energies[2]).toBeGreaterThan(-0.01);
    await expect.poll(async () => (await tasks(page))['fig-5-3b:threshold']).toBeTruthy();
  });

  test('penetration figure: the deep-limit step puts the ground level near π/2 with a short tail', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-5-3c');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    const step = page.locator('#deep-limit');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 'count')).toBe(8);
    expect(await num(fig, 'E')).toBeCloseTo(-72 + 1.449693 ** 2 / 2, 3);
    expect(await num(fig, 'Pout')).toBeCloseTo(0.00113, 4);
    expect(await num(fig, 'decay')).toBeCloseTo(0.083948, 4);
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-5.3-even-condition', 'Q-5.3-count-z0', 'Q-5.3-decay-length', 'Q-5.3-penetration-trend', 'Q-5.3-odd-threshold']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-5-3-"]');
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
