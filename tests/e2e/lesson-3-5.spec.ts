import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/**
 * Lesson 3.5, two-level dynamics: BlochSphere in precess mode, field along z (fig-3-5a) and tilted (fig-3-5b).
 * Figure units: ħ = 1, H = (ω/2) n̂_B·σ; read-outs Sx, Sy, Sz in ħ/2, Pflip = P(−z). With presets: ['precess'] the
 * figure has no mode chips, so its range inputs are, in order: θ, φ (initial state, degrees), θ_B (degrees), ω, t.
 */

const LESSON = '/lessons/3-5/';

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
const slider = (fig: Locator, i: number) => fig.locator('input[type=range]').nth(i);
const PHI = 1;
const THETA_B = 2;
const T = 4;

/** Bring a figure into view, wait for its island, stop text steps from driving it, and reset it. */
async function ready(page: Page, fig: string) {
  const f = page.locator(`#${fig}`);
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס' }).click();
  return f;
}

test.describe('lesson 3.5: two-level dynamics', () => {
  test('both figures draw, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    for (const id of ['fig-3-5a', 'fig-3-5b']) {
      const c = page.locator(`#${id} canvas`).first();
      await c.scrollIntoViewIfNeeded();
      await hydrated(c);
      await expect(page.locator(`#${id} .sim-stage`)).toHaveCSS('direction', 'ltr');
      await expect.poll(() => inked(c), { message: id }).toBeGreaterThan(50);
    }
    expect(errors).toEqual([]);
  });

  test('result 3.5.1: about +z with ω > 0 the spin turns x → y and ⟨Sz⟩ stays', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-3-5a');
    expect(await num(fig, 'Sx')).toBeCloseTo(1, 6); // |+x⟩ from the props
    await slider(fig, T).fill('1.5');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(1.5, 3);
    expect(await num(fig, 'Sx')).toBeCloseTo(Math.cos(1.5), 3);
    expect(await num(fig, 'Sy')).toBeCloseTo(Math.sin(1.5), 3);
    expect(await num(fig, 'Sz')).toBeCloseTo(0, 6);
  });

  test('the Explore task: from |+y⟩ the spin reaches +x at ωt = 3π/2, not π/2, and along-x ticks', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-3-5a');
    await slider(fig, PHI).fill('90'); // the initial state |+y⟩
    await expect.poll(() => num(fig, 'Sy')).toBeCloseTo(1, 3);
    await slider(fig, T).fill('1.57');
    await expect.poll(() => num(fig, 'Sx')).toBeCloseTo(-1, 3); // a quarter turn counter-clockwise: −x
    expect((await tasks(page))['fig-3-5a:along-x']).toBeFalsy();
    await slider(fig, T).fill('4.71');
    await expect.poll(() => num(fig, 'Sx')).toBeGreaterThan(0.999);
    await expect.poll(async () => (await tasks(page))['fig-3-5a:along-x']).toBeTruthy();
  });

  test('result 3.5.2 on the tilted field: at 45° the flip never exceeds ½; at 90° it is complete and full-flip ticks', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-3-5b');
    await slider(fig, T).fill('3.14'); // ωt = π: the maximum of sin²θ_B sin²(ωt/2)
    await expect.poll(() => num(fig, 'Pflip')).toBeCloseTo(0.5 * Math.sin(1.57) ** 2, 3);
    expect((await tasks(page))['fig-3-5b:full-flip']).toBeFalsy();
    await slider(fig, THETA_B).fill('90');
    await expect.poll(() => num(fig, 'Pflip')).toBeGreaterThan(0.99);
    await expect.poll(async () => (await tasks(page))['fig-3-5b:full-flip']).toBeTruthy();
  });

  test('the ammonia step sets resonance at ωt = π/2 (Pflip = sin²(π/4) = ½) and ticks nothing', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-3-5b');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    const step = page.locator('#ammonia');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig, 't')).toBeCloseTo(Math.PI / 2, 3);
    expect(await num(fig, 'Pflip')).toBeCloseTo(0.5, 3); // sin²(ωt/2) at ωt = π/2
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-3-5b:full-flip']).toBeFalsy();
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-3.5-precession-sx', 'Q-3.5-parallel-component', 'Q-3.5-resonance', 'Q-3.5-ammonia-levels', 'Q-3.5-rabi-max']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-3-5-"]');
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
