import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 4.3, the free particle and wave packets: PacketLab in free mode (fig-4-3a). Units ħ = m = 1. */

const LESSON = '/lessons/4-3/';

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
const slider = (fig: Locator, label: string) => fig.locator('label.slider', { hasText: label }).locator('input[type=range]');

/** Bring the figure into view, wait for its island, stop text steps from driving it, and reset it. */
async function ready(page: Page) {
  const f = page.locator('#fig-4-3a');
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס' }).click();
  return f;
}

/** Click a text step by its element id and wait for the figure to take its state. */
async function step(page: Page, id: string) {
  const fig = page.locator('#fig-4-3a');
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas').first());
  const s = page.locator(`#${id}`);
  await s.scrollIntoViewIfNeeded();
  await s.click();
  return fig;
}

test.describe('lesson 4.3: the free particle and wave packets', () => {
  test('the figure draws, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    const c = page.locator('#fig-4-3a canvas').first();
    await c.scrollIntoViewIfNeeded();
    await hydrated(c);
    await expect(page.locator('#fig-4-3a .sim-stage')).toHaveCSS('direction', 'ltr');
    await expect.poll(() => inked(c)).toBeGreaterThan(200);
    expect(errors).toEqual([]);
  });

  test('props: σ = 1, x₀ = −6, p₀ = 2 give τ = 2σ² = 2, p₀/m = 2, Δx = 1, Δp = 1/2 and norm 1 at t = 0', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect(await num(fig, 't')).toBe(0);
    expect(await num(fig, 'tau')).toBeCloseTo(2, 10);
    expect(await num(fig, 'vg')).toBeCloseTo(2, 10);
    expect(await num(fig, 'meanx')).toBeCloseTo(-6, 6);
    expect(await num(fig, 'meanp')).toBeCloseTo(2, 6);
    expect(await num(fig, 'dx')).toBeCloseTo(1, 6);
    expect(await num(fig, 'dp')).toBeCloseTo(0.5, 6);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
  });

  test('result 4.3.5 on screen: at t = 3 the centre is at x₀ + p₀t/m and Δx = σ√(1 + (t/τ)²)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    await slider(fig, 't:').fill('3');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(3, 6);
    expect(await num(fig, 'meanx')).toBeCloseTo(0, 2); // −6 + 2·3
    expect(await num(fig, 'dx')).toBeCloseTo(Math.sqrt(1 + 2.25), 2); // 1.803
    expect(await num(fig, 'dp')).toBeCloseTo(0.5, 3); // Δp does not change (result 4.3.3)
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
  });

  test('the step at #spreading shows t ≈ √3τ with Δx ≈ 2σ, and ticks nothing', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'spreading');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(3.46, 6);
    expect(await num(fig, 'dx')).toBeCloseTo(1 * Math.sqrt(1 + (3.46 / 2) ** 2), 2);
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-4-3a:spread-double']).toBeFalsy();
  });

  test('the step at #spread-numbers (σ = 0.5, t = 3) gives Δx ≈ 3.04, and narrow-fast does not tick from it', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'spread-numbers');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(3, 6);
    expect(await num(fig, 'tau')).toBeCloseTo(0.5, 10);
    expect(await num(fig, 'dx')).toBeCloseTo(0.5 * Math.sqrt(37), 2);
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-4-3a:narrow-fast']).toBeFalsy();
  });

  test('narrow-fast ticks after the learner reduces σ and moves t past 2τ', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect((await tasks(page))['fig-4-3a:narrow-fast']).toBeFalsy();
    await slider(fig, 'σ').fill('0.5');
    await expect.poll(() => num(fig, 'tau')).toBeCloseTo(0.5, 10);
    await slider(fig, 't:').fill('1.2');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(1.2, 6);
    await expect.poll(async () => (await tasks(page))['fig-4-3a:narrow-fast']).toBeTruthy();
  });

  test('spread-double ticks when the learner changes σ and stops at √3τ', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    await slider(fig, 'σ').fill('0.5'); // τ = 0.5, √3τ = 0.866
    await expect.poll(() => num(fig, 't')).toBe(0);
    await slider(fig, 't:').fill('0.86');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(0.86, 6);
    expect(await num(fig, 'dx')).toBeCloseTo(1.0, 1);
    await expect.poll(async () => (await tasks(page))['fig-4-3a:spread-double']).toBeTruthy();
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-4.3-dispersion', 'Q-4.3-plane-wave-physical', 'Q-4.3-which-velocity', 'Q-4.3-narrow-faster', 'Q-4.3-momentum-constant']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-4-3-"]');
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
