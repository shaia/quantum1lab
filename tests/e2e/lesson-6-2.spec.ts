import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 6.2, the potential step: ScatteringLab in step preset (fig-6-2). */

const LESSON = '/lessons/6-2/';

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const ro = (fig: Locator, key: string) => fig.locator(`[data-readout="${key}"]`);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
const slider = (fig: Locator, key: string) =>
  fig.locator('label.slider').filter({ hasText: new RegExp(`^${key}:`) }).locator('input[type=range]');

/** Bring the figure into view, wait for its island, stop text steps from driving it, and reset it. */
async function ready(page: Page, fig = 'fig-6-2') {
  const f = page.locator(`#${fig}`);
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס' }).click();
  return f;
}

test.describe('lesson 6.2: the potential step', () => {
  test('the figure draws, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    const c = page.locator('#fig-6-2 canvas').first();
    await c.scrollIntoViewIfNeeded();
    await hydrated(c);
    await expect(page.locator('#fig-6-2 .sim-stage')).toHaveCSS('direction', 'ltr');
    await expect.poll(() => inked(c), { message: 'fig-6-2' }).toBeGreaterThan(200);
    expect(errors).toEqual([]);
  });

  test('below the step: R = 1, T = 0, kappa is shown; moving E just above V0 ticks above-reflect', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect(await num(fig, 'E')).toBeCloseTo(0.5, 6);
    expect(await num(fig, 'R')).toBe(1);
    expect(await num(fig, 'T')).toBe(0);
    await expect(ro(fig, 'RT').locator('[data-value]')).toHaveText('1.000');
    await expect(ro(fig, 'kappa')).toBeVisible();
    expect(await num(fig, 'kappa')).toBeCloseTo(Math.SQRT2, 6);
    expect((await tasks(page))['fig-6-2:above-reflect']).toBeFalsy();

    // Move E to 1.15 V0 (above the step, R ≈ 0.220 > 0.1)
    await slider(fig, 'E').fill('1.15');
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(1.15, 6);
    await expect(ro(fig, 'q')).toBeVisible();
    const qk = Math.sqrt(0.15 / 1.15);
    const expectedR = ((1 - qk) / (1 + qk)) ** 2;
    expect(await num(fig, 'R')).toBeCloseTo(expectedR, 6);
    expect(await num(fig, 'T')).toBeCloseTo(1 - expectedR, 6);
    await expect(ro(fig, 'RT').locator('[data-value]')).toHaveText('1.000');
    await expect.poll(async () => (await tasks(page))['fig-6-2:above-reflect']).toBeTruthy();
  });

  test('changing V0 at fixed E/V0 leaves R and T unchanged (Result 6.2.3)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    await slider(fig, 'E').fill('1.5');
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(1.5, 6);
    const rBefore = await num(fig, 'R');
    const tBefore = await num(fig, 'T');
    const kBefore = await num(fig, 'k');

    await slider(fig, 'V₀').fill('5');
    await expect.poll(() => num(fig, 'k')).toBeCloseTo(kBefore * Math.sqrt(5 / 2), 4);
    expect(await num(fig, 'R')).toBeCloseTo(rBefore, 6);
    expect(await num(fig, 'T')).toBeCloseTo(tBefore, 6);
  });

  test('a text step sets the figure into E > V0 with R > 0.1 and never ticks above-reflect', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-6-2');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    // #wavenumber-ratio sets E = 1.15 (R ≈ 0.22 > 0.1): still no task may tick
    const step = page.locator('#wavenumber-ratio');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(1.15, 6);
    expect(await num(fig, 'R')).toBeGreaterThan(0.1);
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-6-2:above-reflect']).toBeFalsy();
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-6.2-R-exact', 'Q-6.2-below-T', 'Q-6.2-classical-compare', 'Q-6.2-drop', 'Q-6.2-phase-shift']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-6-2-"]');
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
