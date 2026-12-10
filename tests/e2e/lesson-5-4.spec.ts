import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/**
 * Lesson 5.4, the δ well and piecewise potentials: WellExplorer with the δ and double-δ presets in levels mode
 * (fig-5-4a) and the double δ in evolve mode (fig-5-4b). Figure units: ħ = m = 1, κ₀ = α, E₀ = −α²/2; the figure's d is
 * the distance between the two δs, 2d in the lesson's notation. Expected numbers from screens/tools/lesson-5-4.py.
 */

const LESSON = '/lessons/5-4/';
// double δ, α = 1, figure d = 4 (lesson d = 2): ΔE = 0.036882, X = ∫x ψ_R² = 2.012173, transfer time π/ΔE = 85.18
const DE_4 = 0.036882;
const X_4 = 2.012173;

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

/** Click a text step and wait for the figure to follow it. */
async function step(page: Page, fig: string, id: string) {
  const f = page.locator(`#${fig}`);
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  const s = page.locator(`#${id}`);
  await s.scrollIntoViewIfNeeded();
  await s.click();
  return f;
}

test.describe('lesson 5.4: the δ well and piecewise potentials', () => {
  test('both figures draw, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    for (const id of ['fig-5-4a', 'fig-5-4b']) {
      const c = page.locator(`#${id} canvas`).first();
      await c.scrollIntoViewIfNeeded();
      await hydrated(c);
      await expect(page.locator(`#${id} .sim-stage`)).toHaveCSS('direction', 'ltr');
      await expect.poll(() => inked(c), { message: id }).toBeGreaterThan(200);
    }
    expect(errors).toEqual([]);
  });

  test('δ well: one level at E = −α²/2 exactly, and doubling α quadruples the binding (result 5.4.2)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-5-4a');
    // the figure opens on the finite well of the Hook (z₀ = 6: four levels), so the count does not answer the Predict
    expect(await num(fig, 'count')).toBe(4);
    await fig.getByRole('button', { name: 'בור δ', exact: true }).click();
    await expect.poll(() => num(fig, 'count')).toBe(1);
    expect(await num(fig, 'E')).toBeCloseTo(-0.5, 10);
    await expect(fig.locator('[data-readout="E"]').first()).toHaveAttribute('data-exact', 'true');
    expect(await num(fig, 'decay')).toBeCloseTo(1, 8);
    await slider(fig, 'α:').fill('2');
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(-2, 8);
    expect(await num(fig, 'count')).toBe(1);
    expect(await num(fig, 'decay')).toBeCloseTo(0.5, 8);
  });

  test('double δ: the learner widening the wells past αd = 1 brings the odd level and ticks double-odd', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-5-4a');
    await fig.getByRole('button', { name: 'שני בורות δ' }).click();
    await expect.poll(() => num(fig, 'count')).toBe(1); // props: d = 0.6, below the threshold
    expect((await tasks(page))['fig-5-4a:double-odd']).toBeFalsy();
    await slider(fig, 'd:').fill('1.2');
    await expect.poll(() => num(fig, 'count')).toBe(2);
    await expect.poll(async () => (await tasks(page))['fig-5-4a:double-odd']).toBeTruthy();
  });

  test('the double-well step shows E_even and E_odd of result 5.4.3 and ticks nothing', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'fig-5-4a', 'double-well');
    await expect.poll(() => num(fig, 'count')).toBe(2);
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(-0.544627, 4); // κ₀d = 1.5, even level
    const s = page.locator('#splitting');
    await s.scrollIntoViewIfNeeded();
    await s.click();
    await expect.poll(() => num(fig, 'n')).toBe(2);
    expect(await num(fig, 'E')).toBeCloseTo(-0.497487, 4); // κ₀d = 3, odd level
    expect(await num(fig, 'nodes')).toBe(1);
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-5-4a:double-odd']).toBeFalsy();
  });

  test('evolve: ψ_L moves to the right well in π/ΔE, ⟨x⟩ = −X cos(ΔE t), the norm stays 1', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-5-4b');
    await expect.poll(() => num(fig, 't')).toBe(0);
    expect(await num(fig, 'Ex')).toBeCloseTo(-X_4, 2);
    // the t slider has 301 positions over [0, 1.5 P], P = 2π/ΔE: position 100 is the transfer time π/ΔE
    await slider(fig, 't:').fill('100');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(Math.PI / DE_4, 1);
    expect(await num(fig, 'Ex')).toBeCloseTo(X_4, 2);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
  });

  test('the wall step selects the odd level of wells at ±1 (κ₀b = 1): E = −0.3175, one node', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'fig-5-4b', 'wall');
    await expect.poll(() => num(fig, 'n')).toBe(2);
    expect(await num(fig, 'E')).toBeCloseTo(-0.317455, 4);
    expect(await num(fig, 'nodes')).toBe(1);
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-5.4-psi-cusp', 'Q-5.4-kappa-expr', 'Q-5.4-one-state', 'Q-5.4-double-order', 'Q-5.4-wall-exists']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-5-4-"]');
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
