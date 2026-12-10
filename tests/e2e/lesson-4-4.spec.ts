import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/**
 * Lesson 4.4, Ehrenfest's theorem: PacketLab in mode 'ehrenfest' (fig-4-4a), driven by text steps.
 * Written against the PacketLab contract (.claude/specs/ch4-5-figures-api.md, part 2): read-outs `t`, `meanx`, `meanp`,
 * `xcl`, `gap`, `dx`, `norm`; tasks `ehrenfest-exact`, `ehrenfest-fails`, `force-drift`; engine units ħ = m = 1.
 */

const LESSON = '/lessons/4-4/';
const FIG = 'fig-4-4a';

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};

/** Click a text step and wait for the figure to reach its time. */
async function step(page: Page, id: string, t: number) {
  const fig = page.locator(`#${FIG}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas').first());
  const s = page.locator(`#${id}`);
  await s.scrollIntoViewIfNeeded();
  await s.click();
  await expect.poll(() => num(fig, 't')).toBeCloseTo(t, 3);
  return fig;
}

test.describe('lesson 4.4: Ehrenfest theorem and the classical limit', () => {
  test('the figure draws, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    const c = page.locator(`#${FIG} canvas`).first();
    await c.scrollIntoViewIfNeeded();
    await hydrated(c);
    await expect(page.locator(`#${FIG} .sim-stage`)).toHaveCSS('direction', 'ltr');
    await expect.poll(() => inked(c)).toBeGreaterThan(200);
    expect(errors).toEqual([]);
  });

  test('constant force F = 0.5 at t = 4: <p> = Ft = 2 and <x> = -5 + Ft²/2 = -1 (theorem 4.4.3)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'ehrenfest', 4);
    expect(await num(fig, 'meanp')).toBeCloseTo(2, 2);
    expect(await num(fig, 'meanx')).toBeCloseTo(-1, 2);
    expect(await num(fig, 'gap')).toBeLessThan(1e-3);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
  });

  test('½ω²x² + ¼λx⁴ with σ = 1.2 at t = 1: the centre has left the classical trajectory (claim 4.4.4 (b))', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'when-newton', 1);
    expect(await num(fig, 'gap')).toBeGreaterThan(0.2); // 0.47 in packetlab-model.ts
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
  });

  test('double well, packet at rest on the barrier: <x> stays 0 by symmetry (example 6)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'classical-limit', 3.5);
    expect(Math.abs(await num(fig, 'meanx'))).toBeLessThan(1e-6);
    expect(Math.abs(await num(fig, 'meanp'))).toBeLessThan(1e-6);
    expect(await num(fig, 'dx')).toBeGreaterThan(2); // split between the wells at ±3.16
  });

  test('text steps set the figure and never tick a task', async ({ page }) => {
    await page.goto(LESSON);
    await step(page, 'rate', 0);
    await step(page, 'ehrenfest', 4);
    await step(page, 'when-newton', 1);
    await page.waitForTimeout(400);
    const t = await tasks(page);
    for (const k of ['ehrenfest-exact', 'ehrenfest-fails', 'force-drift']) expect(t[`${FIG}:${k}`]).toBeFalsy();
  });

  test('the reset button restores the harmonic start (x0 = 3, p0 = 0)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator(`#${FIG}`);
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await freezeSteps(page);
    await fig.getByRole('button', { name: 'איפוס' }).click();
    await expect.poll(() => num(fig, 't')).toBe(0);
    expect(await num(fig, 'meanx')).toBeCloseTo(3, 3);
    expect(await num(fig, 'meanp')).toBeCloseTo(0, 3);
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-4.4-rate-formula', 'Q-4.4-stationary', 'Q-4.4-dpdt-form', 'Q-4.4-commutator-hp', 'Q-4.4-which-potentials']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-4-4-"]');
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
