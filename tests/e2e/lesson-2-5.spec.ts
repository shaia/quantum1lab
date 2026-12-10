import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 2.5, commuting operators and change of basis: Matrix2 in commute mode (fig-2-5a commutators, fig-2-5b basis change). */

const LESSON = '/lessons/2-5/';

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const common = (fig: Locator) => fig.locator('[data-readout="common"] [data-value]').getAttribute('data-num');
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

test.describe('lesson 2.5: commuting operators and change of basis', () => {
  test('both figures draw, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    for (const id of ['fig-2-5a', 'fig-2-5b']) {
      const c = page.locator(`#${id} canvas`).first();
      await c.scrollIntoViewIfNeeded();
      await hydrated(c);
      await expect(page.locator(`#${id} .sim-stage`)).toHaveCSS('direction', 'ltr');
      await expect.poll(() => inked(c), { message: id }).toBeGreaterThan(200);
    }
    expect(errors).toEqual([]);
  });

  test('H and Z do not commute (‖[H,Z]‖ = 2); B = X + Z found by the learner commutes and ticks the task', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-2-5a');
    expect(await num(fig, 'comm')).toBeCloseTo(2, 9);
    expect(await common(fig)).toBe('0');
    expect((await tasks(page))['fig-2-5a:commute']).toBeFalsy();
    // B = b_x X + b_z Z with b_x = b_z is a multiple of H plus nothing: it commutes with H (example 3)
    await slider(fig, 'B: bx').fill('1');
    await expect.poll(() => num(fig, 'comm')).toBeLessThan(1e-9);
    expect(await common(fig)).toBe('1');
    await expect.poll(async () => (await tasks(page))['fig-2-5a:commute']).toBeTruthy();
  });

  test('a text step that makes B = 1 shows a common basis and never ticks the task', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-2-5a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    const step = page.locator('#common-basis');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 'comm')).toBeLessThan(1e-9);
    expect(await common(fig)).toBe('1');
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-2-5a:commute']).toBeFalsy();
  });

  test('the degenerate step: A = 2·1 commutes with B = Z, and a common basis exists', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-2-5a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    const step = page.locator('#common-basis-limits');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 'tr')).toBeCloseTo(4, 9); // A = 2·1
    expect(await num(fig, 'det')).toBeCloseTo(4, 9);
    expect(await num(fig, 'comm')).toBeLessThan(1e-9);
    expect(await common(fig)).toBe('1');
  });

  test('basis change: X at χ = 90° keeps tr 0 and det −1, and so does every χ, γ the learner picks', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-2-5b');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    const step = page.locator('#basis-figure');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 'trP')).toBeCloseTo(0, 9);
    expect(await num(fig, 'detP')).toBeCloseTo(-1, 9);
    await freezeSteps(page);
    await slider(fig, 'χ').fill('37');
    await slider(fig, 'γ').fill('211');
    await expect.poll(() => num(fig, 'detP')).toBeCloseTo(-1, 9);
    expect(await num(fig, 'trP')).toBeCloseTo(0, 9);
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-2.5-which-commute', 'Q-2.5-every-eigvec', 'Q-2.5-new-components', 'Q-2.5-matrix-new-basis', 'Q-2.5-invariants']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-2-5-"]');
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
