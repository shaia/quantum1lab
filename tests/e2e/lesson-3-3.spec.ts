import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/**
 * Lesson 3.3, the uncertainty principle: BlochSphere in state mode (fig-3-3a) with the Robertson read-outs.
 * Units of the figure: ⟨S⟩ in ħ/2; `uncert` (ΔSx·ΔSy) and `bound` (½|⟨[Sx,Sy]⟩| = |⟨σz⟩|) in (ħ/2)².
 */

const LESSON = '/lessons/3-3/';
const FIG = 'fig-3-3a';

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
/** BlochSphere's sliders in state mode: 0 = θ (degrees), 1 = φ (degrees). */
const slider = (fig: Locator, i: number) => fig.locator('input[type=range]').nth(i);

/** Bring the figure into view, wait for its island, stop text steps from driving it, and reset it. */
async function ready(page: Page) {
  const f = page.locator(`#${FIG}`);
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס' }).click();
  return f;
}

test.describe('lesson 3.3: the uncertainty principle', () => {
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

  test('|+z⟩ at reset: ΔSx·ΔSy = bound = 1 in (ħ/2)², the equality case of result 3.3.5', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect(await num(fig, 'Sz')).toBeCloseTo(1, 8);
    expect(await num(fig, 'uncert')).toBeCloseTo(1, 8);
    expect(await num(fig, 'bound')).toBeCloseTo(1, 8);
  });

  test('the equator at φ = 60°: product √3/4 = 0.433 over a zero bound (the counterexample of claim 3.3.3)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    await slider(fig, 0).fill('90');
    await slider(fig, 1).fill('60');
    await expect.poll(() => num(fig, 'uncert')).toBeCloseTo(Math.sqrt(3) / 4, 6);
    expect(await num(fig, 'bound')).toBeCloseTo(0, 8);
  });

  test('the equality step (θ = 60°, φ = 0) sets equality and never ticks robertson-equal', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator(`#${FIG}`);
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    const step = page.locator('#equality');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 'bound')).toBeCloseTo(0.5, 6);
    expect(await num(fig, 'uncert')).toBeCloseTo(0.5, 6);
    await page.waitForTimeout(400);
    expect((await tasks(page))[`${FIG}:robertson-equal`]).toBeFalsy();
  });

  test('the learner reaching the xz-plane at θ = 60° ticks robertson-equal; θ = 60°, φ = 45° does not', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect((await tasks(page))[`${FIG}:robertson-equal`]).toBeFalsy();
    // φ first: at θ = 0 the bound is 1 (a pole, outside the task's range); θ first would pass through (60°, 0) and tick
    await slider(fig, 1).fill('45');
    await slider(fig, 0).fill('60');
    // (ΔSxΔSy)² − bound² = sin⁴θ sin²2φ / 4 = 9/64 in (ħ/2)⁴: product 0.625 over 0.5
    await expect.poll(() => num(fig, 'uncert')).toBeCloseTo(0.625, 6);
    expect(await num(fig, 'bound')).toBeCloseTo(0.5, 6);
    expect((await tasks(page))[`${FIG}:robertson-equal`]).toBeFalsy();
    await slider(fig, 1).fill('0');
    await expect.poll(() => num(fig, 'uncert')).toBeCloseTo(0.5, 6);
    await expect.poll(async () => (await tasks(page))[`${FIG}:robertson-equal`]).toBeTruthy();
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-3.3-robertson-statement', 'Q-3.3-commutator-imaginary', 'Q-3.3-disturbance', 'Q-3.3-bound-spin', 'Q-3.3-commuting-degenerate']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-3-3-"]');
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
