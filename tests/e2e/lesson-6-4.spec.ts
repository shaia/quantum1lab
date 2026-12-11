import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 6.4, scattering from a well and a delta, resonances and transfer matrices: ScatteringLab (fig-6-4a, fig-6-4b). */

const LESSON = '/lessons/6-4/';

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

test.describe('lesson 6.4: scattering from a well and a delta; resonances', () => {
  test('both figures draw, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    for (const id of ['fig-6-4a', 'fig-6-4b']) {
      const c = page.locator(`#${id} canvas`).first();
      await c.scrollIntoViewIfNeeded();
      await hydrated(c);
      await expect(page.locator(`#${id} .sim-stage`)).toHaveCSS('direction', 'ltr');
      await expect.poll(() => inked(c), { message: id }).toBeGreaterThan(200);
    }
    expect(errors).toEqual([]);
  });

  test('delta: T = 1/3 at E = 0.5, moving E to 1 gives T = 0.5 and ticks delta-half', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-6-4a');
    expect(await num(fig, 'E')).toBeCloseTo(0.5, 4);
    expect(await num(fig, 'T')).toBeCloseTo(1 / 3, 4);
    expect(await num(fig, 'R')).toBeCloseTo(2 / 3, 4);
    expect(await num(fig, 'RT')).toBeCloseTo(1, 6);
    expect((await tasks(page))['fig-6-4a:delta-half']).toBeFalsy();
    await slider(fig, 'E:').fill('1');
    await expect.poll(() => num(fig, 'T')).toBeCloseTo(0.5, 4);
    expect(await num(fig, 'R')).toBeCloseTo(0.5, 4);
    await expect.poll(async () => (await tasks(page))['fig-6-4a:delta-half']).toBeTruthy();
  });

  test('well: switching to the well preset and tuning E to a resonance reaches T > 0.999 and ticks resonance', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-6-4a');
    await fig.getByRole('button', { name: 'בור', exact: true }).click();
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(0.4, 3);
    expect(await num(fig, 'RT')).toBeCloseTo(1, 6);
    expect((await tasks(page))['fig-6-4a:resonance']).toBeFalsy();
    // default well (V0 = 2, total width a = 1.2) has its n = 1 resonance at E/V0 = pi^2 / (4 * 1.44) - 1 ≈ 0.7135
    await slider(fig, 'E:').fill('0.715');
    await expect.poll(() => num(fig, 'T')).toBeGreaterThan(0.999);
    await expect.poll(async () => (await tasks(page))['fig-6-4a:resonance']).toBeTruthy();
  });

  test('text steps drive fig-6-4a to exact task states without ticking any task', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-6-4a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    // #delta-scattering sets E = 1.0 (T = 0.5): must NOT tick delta-half
    const stepDelta = page.locator('#delta-scattering');
    await stepDelta.scrollIntoViewIfNeeded();
    await stepDelta.click();
    await expect.poll(() => num(fig, 'T')).toBeCloseTo(0.5, 4);
    await page.waitForTimeout(300);
    expect((await tasks(page))['fig-6-4a:delta-half']).toBeFalsy();
    // #well-resonances sets well (V0 = 4, a = 2) at E/V0 = 0.2337 (T = 1.000): must NOT tick resonance
    const stepWell = page.locator('#well-resonances');
    await stepWell.scrollIntoViewIfNeeded();
    await stepWell.click();
    await expect.poll(() => num(fig, 'T')).toBeGreaterThan(0.999);
    expect(await num(fig, 'q')).toBeCloseTo(Math.PI, 2);
    await page.waitForTimeout(300);
    expect((await tasks(page))['fig-6-4a:resonance']).toBeFalsy();
  });

  test('double-delta step shows resonant tunnelling T = 1 and double-barrier task ticks below V0', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-6-4b');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    // #double-delta sets alpha = 3, d = 2 at its first resonance E/(alpha^2/2) = 0.205
    const stepDD = page.locator('#double-delta');
    await stepDD.scrollIntoViewIfNeeded();
    await stepDD.click();
    await expect.poll(() => num(fig, 'T')).toBeGreaterThan(0.999);
    expect(await num(fig, 'RT')).toBeCloseTo(1, 6);
    // now freeze steps, switch to double-barrier (V0 = 2, a = 0.4, d = 2), and hit below-V0 peak at E/V0 = 0.235
    await freezeSteps(page);
    await fig.getByRole('button', { name: 'שני מחסומים', exact: true }).click();
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(0.3, 3);
    expect((await tasks(page))['fig-6-4b:resonance']).toBeFalsy();
    await slider(fig, 'E:').fill('0.235');
    await expect.poll(() => num(fig, 'T')).toBeGreaterThan(0.999);
    expect(await num(fig, 'E')).toBeLessThan(1);
    await expect.poll(async () => (await tasks(page))['fig-6-4b:resonance']).toBeTruthy();
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-6.4-delta-sign', 'Q-6.4-delta-bound-link', 'Q-6.4-ramsauer', 'Q-6.4-T-from-M', 'Q-6.4-double-delta']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-6-4-"]');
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
