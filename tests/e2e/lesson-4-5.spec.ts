import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/**
 * Lesson 4.5, the Heisenberg picture: PacketLab (fig-4-5a) in mode `ehrenfest` with the constant force, and in mode
 * `free` for the comparison of the Predict. Figure units ħ = m = 1; the steps use σ = 0.6, so τ = 2σ² = 0.72.
 * Written against the contract of .claude/specs/ch4-5-figures-api.md part 2 (read-out keys t, meanx, meanp, dx, dp,
 * norm; the ↺ "איפוס" button; sliders labelled "F:" and "t:"): check the labels against the figure's As-built section.
 */

const LESSON = '/lessons/4-5/';
const SIGMA = 0.6;
const TAU = 2 * SIGMA * SIGMA;
const width = (t: number) => SIGMA * Math.sqrt(1 + (t / TAU) ** 2); // result 4.5.4 (c) with zero correlation

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
const slider = (fig: Locator, label: string) => fig.locator('label.slider', { hasText: label }).locator('input[type=range]');

/** Click a text step of the lesson and wait for the figure to follow it. */
async function step(page: Page, id: string) {
  const fig = page.locator('#fig-4-5a');
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas').first());
  const s = page.locator(`#${id}`);
  await s.scrollIntoViewIfNeeded();
  await s.click();
  return fig;
}

test.describe('lesson 4.5: the Heisenberg picture', () => {
  test('the figure draws, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    const c = page.locator('#fig-4-5a canvas').first();
    await c.scrollIntoViewIfNeeded();
    await hydrated(c);
    await expect(page.locator('#fig-4-5a .sim-stage')).toHaveCSS('direction', 'ltr');
    await expect.poll(() => inked(c)).toBeGreaterThan(200);
    expect(errors).toEqual([]);
  });

  test('force step: at t = 3 the centre and momentum follow 4.5.4 (b) and the width is the free one', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'free-force');
    await expect.poll(() => num(fig, 't'), { timeout: 15000 }).toBeCloseTo(3, 6);
    await expect.poll(() => num(fig, 'meanx'), { timeout: 15000 }).toBeCloseTo(-4 + 9 / 2, 2); // x0 + F t²/2
    expect(await num(fig, 'meanp')).toBeCloseTo(3, 2); // F t
    expect(await num(fig, 'dx')).toBeCloseTo(width(3), 2); // 2.571
    expect(await num(fig, 'dp')).toBeCloseTo(1 / (2 * SIGMA), 3); // ħ/2σ, constant
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
  });

  test('the free packet of the first explore step has the same width at t = 3 (the Predict)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'explore-free');
    await freezeSteps(page);
    await slider(fig, 't:').fill('3');
    await expect.poll(() => num(fig, 't'), { timeout: 15000 }).toBeCloseTo(3, 6);
    await expect.poll(() => num(fig, 'dx'), { timeout: 15000 }).toBeCloseTo(width(3), 2);
    expect(await num(fig, 'meanp')).toBeCloseTo(0, 3); // momentum conserved: ⟨p⟩ stays 0
  });

  test('a text step never ticks force-drift; the learner changing F and running past t = 2 does', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'symmetry'); // the step plays the force run with F = 1
    await page.waitForTimeout(3000);
    expect((await tasks(page))['fig-4-5a:force-drift']).toBeFalsy();
    await freezeSteps(page);
    await slider(fig, 'F:').fill('0.5');
    await slider(fig, 't:').fill('2.5');
    await expect.poll(() => num(fig, 'meanp'), { timeout: 15000 }).toBeCloseTo(0.5 * 2.5, 2);
    await expect.poll(async () => (await tasks(page))['fig-4-5a:force-drift'], { timeout: 15000 }).toBeTruthy();
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of [
      'Q-4.5-heisenberg-operator',
      'Q-4.5-heisenberg-equation',
      'Q-4.5-force-p',
      'Q-4.5-conserved-criterion',
      'Q-4.5-conserved-not-sharp',
    ]) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-4-5-"]');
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
