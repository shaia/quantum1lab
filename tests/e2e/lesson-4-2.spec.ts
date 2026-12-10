import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 4.2, the momentum operator: FourierPair in quantum mode (fig-4-2a, fig-4-2b). ħ = 1 in the figure. */

const LESSON = '/lessons/4-2/';

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
/** sliders in DOM order: sigma first, then k0 (packet) or sep (two-gaussians) */
const slider = (fig: Locator, i = 0) => fig.locator('input[type=range]').nth(i);

/** Bring a figure into view, wait for its island, stop text steps from driving it, and reset it. */
async function ready(page: Page, fig: string) {
  const f = page.locator(`#${fig}`);
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס' }).click();
  return f;
}

test.describe('lesson 4.2: the momentum operator', () => {
  test('both figures draw, in LTR math space, in quantum mode, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    for (const id of ['fig-4-2a', 'fig-4-2b']) {
      const c = page.locator(`#${id} canvas`).first();
      await c.scrollIntoViewIfNeeded();
      await hydrated(c);
      await expect(page.locator(`#${id} .sim-stage`)).toHaveCSS('direction', 'ltr');
      await expect.poll(() => inked(c), { message: id }).toBeGreaterThan(200);
      // quantum mode reads Δp, not Δk
      await expect(page.locator(`#${id} [data-readout="dp"]`)).toHaveCount(1);
    }
    expect(errors).toEqual([]);
  });

  test('fig-4-2a starts on e^{-|x|}: product above ħ/2; halving σ doubles Δp (the Predict)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-4-2a');
    expect(await num(fig, 'dx')).toBeCloseTo(1, 10);
    expect(await num(fig, 'product')).toBeCloseTo(Math.SQRT1_2, 10);
    const dp1 = await num(fig, 'dp');
    await slider(fig).fill('0.5');
    await expect.poll(() => num(fig, 'dx')).toBeCloseTo(0.5, 10);
    expect(await num(fig, 'dp')).toBeCloseTo(2 * dp1, 10);
    expect(await num(fig, 'product')).toBeCloseTo(Math.SQRT1_2, 10);
  });

  test('the learner earns narrow, minimum and shifted; Parseval holds', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-4-2a');
    expect((await tasks(page))['fig-4-2a:minimum']).toBeFalsy();
    await slider(fig).fill('0.3');
    await expect.poll(async () => (await tasks(page))['fig-4-2a:narrow']).toBeTruthy();
    await fig.getByRole('button', { name: 'גאוסיאן', exact: true }).click();
    await expect.poll(() => num(fig, 'product')).toBeCloseTo(0.5, 10);
    expect(await num(fig, 'dp')).toBeCloseTo(1 / (2 * 0.3), 10); // Δp = ħ/2σ (result 4.2.8)
    await expect.poll(async () => (await tasks(page))['fig-4-2a:minimum']).toBeTruthy();
    await fig.getByRole('button', { name: 'חבילת גלים' }).click();
    await slider(fig, 1).fill('3');
    await expect.poll(async () => (await tasks(page))['fig-4-2a:shifted']).toBeTruthy();
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
  });

  test('a text step sets the figure and never ticks a task', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-4-2a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    // the step at #ccr sets a Gaussian with σ = 0.5: product ½, yet minimum may not tick
    const step = page.locator('#ccr');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 'dx')).toBeCloseTo(0.5, 10);
    expect(await num(fig, 'product')).toBeCloseTo(0.5, 10);
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-4-2a:minimum']).toBeFalsy();
  });

  test('fig-4-2b: the box has Δp = ∞; two separated Gaussians tick fringes', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-4-2b');
    expect(await num(fig, 'dp')).toBe(Infinity);
    await fig.getByRole('button', { name: 'שני גאוסיאנים' }).click();
    await slider(fig, 1).fill('4');
    await expect.poll(async () => (await tasks(page))['fig-4-2b:fringes']).toBeTruthy();
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-4.2-p-form', 'Q-4.2-translation', 'Q-4.2-commutator-value', 'Q-4.2-fourier-formula', 'Q-4.2-phase-shift']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-4-2-"]');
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
