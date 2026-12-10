import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/**
 * Lesson 3.2, expectation value and spread; spin one half: MeasurementSim in stats mode (fig-3-2a) and BlochSphere in
 * state mode (fig-3-2b).
 */

const LESSON = '/lessons/3-2/';

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const probs = async (fig: Locator, key: string) =>
  ((await fig.locator(`[data-readout="${key}"]`).first().getAttribute('data-probs')) ?? '').split(',').map(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
const btn = (fig: Locator, label: string) => fig.locator('button', { hasText: label }).first();
const slider = (fig: Locator, i: number) => fig.locator('input[type=range]').nth(i);

/** Bring a figure into view, wait for its island, stop text steps from driving it, and reset it. */
async function ready(page: Page, fig: string) {
  const f = page.locator(`#${fig}`);
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס', exact: true }).click(); // the ↺ reset, not "איפוס ספירה"
  return f;
}

test.describe('lesson 3.2: expectation value and spread; spin one half', () => {
  test('both figures draw, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    for (const id of ['fig-3-2a', 'fig-3-2b']) {
      const c = page.locator(`#${id} canvas`).first();
      await c.scrollIntoViewIfNeeded();
      await hydrated(c);
      await expect(page.locator(`#${id} .sim-stage`)).toHaveCSS('direction', 'ltr');
      await expect.poll(() => inked(c), { message: id }).toBeGreaterThan(50);
    }
    expect(errors).toEqual([]);
  });

  test('stats: the state ½|+⟩ + (√3/2)|−⟩ gives ⟨σz⟩ = −½ and Δσz = √3/2 exactly; converge ticks from the learner', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-3-2a');
    const b = await probs(fig, 'born');
    expect(b[0]).toBeCloseTo(0.25, 6); // P(+) = cos²60°
    expect(b[1]).toBeCloseTo(0.75, 6);
    expect(await num(fig, 'expect')).toBeCloseTo(-0.5, 6); // ⟨S_z⟩ = −ħ/4 in units of ħ/2
    expect(await num(fig, 'uncert')).toBeCloseTo(Math.sqrt(3) / 2, 6); // ΔS_z = (√3/4)ħ
    expect((await tasks(page))['fig-3-2a:converge']).toBeFalsy();
    for (let i = 0; i < 3; i++) await btn(fig, '×1000').click();
    await expect.poll(() => num(fig, 'N')).toBe(3000);
    expect(await num(fig, 'dev')).toBeLessThan(0.03);
    expect(Math.abs((await num(fig, 'mean')) + 0.5)).toBeLessThan(0.06);
    await expect.poll(async () => (await tasks(page))['fig-3-2a:converge']).toBeTruthy();
  });

  test('stats: an eigenstate of the analyser gives std = 0, and sharp ticks from the learner (result 3.2.4)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-3-2a');
    await slider(fig, 0).fill('0'); // the state |+⟩, analyser z
    await expect.poll(() => num(fig, 'uncert')).toBeCloseTo(0, 9);
    await btn(fig, '×1000').click();
    await expect.poll(() => num(fig, 'N')).toBe(1000);
    expect(await num(fig, 'std')).toBeCloseTo(0, 9);
    expect(await num(fig, 'mean')).toBeCloseTo(1, 9);
    await expect.poll(async () => (await tasks(page))['fig-3-2a:sharp']).toBeTruthy();
  });

  test('a text step with runs sets the figure and ticks no task', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-3-2a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    const step = page.locator('#expectation');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 'N')).toBe(1000);
    await page.waitForTimeout(400);
    const t = await tasks(page);
    expect(t['fig-3-2a:converge']).toBeFalsy();
    expect(t['fig-3-2a:sharp']).toBeFalsy();
  });

  test('Bloch sphere: θ = 60°, φ = 45° gives P(+z) = ¾ and ⟨σx⟩ = ⟨σy⟩ = sin60°·cos45° (result 3.2.7)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-3-2b');
    expect(await num(fig, 'Pplus')).toBeCloseTo(0.75, 4);
    expect(await num(fig, 'Sz')).toBeCloseTo(0.5, 4);
    expect(await num(fig, 'Sx')).toBeCloseTo(Math.sin(Math.PI / 3) * Math.cos(Math.PI / 4), 4);
    expect(await num(fig, 'Sy')).toBeCloseTo(Math.sin(Math.PI / 3) * Math.sin(Math.PI / 4), 4);
  });

  test('the mixture step shows |+x⟩ measured along x: P(+) = 1, and ticks nothing', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-3-2b');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    const step = page.locator('#mixture');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 'Pplus')).toBeCloseTo(1, 4);
    expect(await num(fig, 'Sx')).toBeCloseTo(1, 4);
    const model = page.locator('#spin-model');
    await model.scrollIntoViewIfNeeded();
    await model.click();
    await expect.poll(() => num(fig, 'Pplus')).toBeCloseTo(0.5, 4); // |+⟩ measured along x
    await page.waitForTimeout(400);
    const t = await tasks(page);
    expect(t['fig-3-2b:along-x']).toBeFalsy();
    expect(t['fig-3-2b:equator']).toBeFalsy();
  });

  test('the learner moving the state to |+x⟩ ticks along-x and equator', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-3-2b');
    expect((await tasks(page))['fig-3-2b:along-x']).toBeFalsy();
    await slider(fig, 1).fill('0');
    await slider(fig, 0).fill('90');
    await expect.poll(() => num(fig, 'Sx')).toBeCloseTo(1, 3);
    await expect.poll(async () => (await tasks(page))['fig-3-2b:along-x']).toBeTruthy();
    await expect.poll(async () => (await tasks(page))['fig-3-2b:equator']).toBeTruthy();
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-3.2-expect-basic', 'Q-3.2-uncertainty-3level', 'Q-3.2-pauli-facts', 'Q-3.2-spin-n-prob', 'Q-3.2-superposition-vs-mixture']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-3-2-"]');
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
