import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 3.4, the Schrödinger equation: PhasorClock (fig-3-4a), ħ = 1, energies in ε, times in ħ/ε. */

const LESSON = '/lessons/3-4/';
const FIG = 'fig-3-4a';

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
const slider = (fig: Locator, label: string) => fig.locator('label.slider', { hasText: label }).locator('input[type=range]');

/** Bring the figure into view, wait for its island, stop text steps from driving it, and reset it to the props. */
async function ready(page: Page) {
  const f = page.locator(`#${FIG}`);
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס' }).click();
  return f;
}

test.describe('lesson 3.4: the Schrödinger equation', () => {
  test('the figure draws, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    const c = page.locator(`#${FIG} canvas`).first();
    await c.scrollIntoViewIfNeeded();
    await hydrated(c);
    await expect(page.locator(`#${FIG} .sim-stage`)).toHaveCSS('direction', 'ltr');
    await expect.poll(() => inked(c)).toBeGreaterThan(50);
    expect(errors).toEqual([]);
  });

  test('props: E = (1, 3), equal superposition: period π, |c_k|² = ½, norm 1, ⟨σx⟩(0) = 1', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect(await num(fig, 'period')).toBeCloseTo(Math.PI, 6); // 2πħ/(E₂ − E₁) with E₂ − E₁ = 2
    expect(await num(fig, 'expect')).toBeCloseTo(1, 6);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 6);
    await expect(fig.locator('[data-readout="probs"]')).toHaveAttribute('data-probs', '0.500000,0.500000');
  });

  test('stationary: the learner choosing a single level ticks the task, the start does not', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect((await tasks(page))[`${FIG}:stationary`]).toBeFalsy();
    await fig.getByRole('button', { name: 'רמה 1 בלבד' }).click();
    await expect.poll(async () => (await tasks(page))[`${FIG}:stationary`]).toBeTruthy();
    await expect(fig.locator('[data-readout="probs"]')).toHaveAttribute('data-probs', '1.000000,0.000000');
  });

  test('beat-period: the learner moving t to one period ticks it, and ⟨σx⟩ is back at 1', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect((await tasks(page))[`${FIG}:beat-period`]).toBeFalsy();
    // the t slider has 300 positions over 2.5 periods: position 120 is exactly one period
    await slider(fig, 't:').fill('120');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(Math.PI, 3);
    expect(await num(fig, 'expect')).toBeCloseTo(1, 3);
    await expect.poll(async () => (await tasks(page))[`${FIG}:beat-period`]).toBeTruthy();
  });

  test('shift-invariant: a global energy shift leaves ⟨σx⟩(t) = cos 2t unchanged and ticks', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    await slider(fig, 't:').fill('100');
    await expect.poll(() => num(fig, 't')).toBeGreaterThan(0.5);
    const t = await num(fig, 't');
    const e0 = await num(fig, 'expect');
    expect(e0).toBeCloseTo(Math.cos(2 * t), 6);
    expect((await tasks(page))[`${FIG}:shift-invariant`]).toBeFalsy();
    await slider(fig, 'הזזה כללית').fill('2');
    await expect.poll(async () => (await tasks(page))[`${FIG}:shift-invariant`]).toBeTruthy();
    expect(await num(fig, 'expect')).toBeCloseTo(e0, 6);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 6);
  });

  test('the #shift step sets shift 3 at t = 1.2, shows cos 2.4, and ticks nothing', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator(`#${FIG}`);
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    const step = page.locator('#shift');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 't')).toBeCloseTo(1.2, 3);
    expect(await num(fig, 'expect')).toBeCloseTo(Math.cos(2.4), 4);
    await page.waitForTimeout(400);
    const done = await tasks(page);
    for (const k of ['stationary', 'beat-period', 'shift-invariant']) expect(done[`${FIG}:${k}`]).toBeFalsy();
  });

  test('the #three-levels step: three equal weights, the period still 2π/(E₂ − E₁)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator(`#${FIG}`);
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    const step = page.locator('#three-levels');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect(fig.locator('[data-readout="probs"]')).toHaveAttribute('data-probs', '0.333333,0.333333,0.333333');
    expect(await num(fig, 'period')).toBeCloseTo(Math.PI, 6);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 6);
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-3.4-tdse-form', 'Q-3.4-norm-proof', 'Q-3.4-U-unitary', 'Q-3.4-stationary-meaning', 'Q-3.4-evolve-expect']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-3-4-"]');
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
