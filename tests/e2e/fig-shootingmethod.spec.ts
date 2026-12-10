import { expect, test, type Locator, type Page } from '@playwright/test';
import { hydrated, inked, progress } from './helpers';

/** ShootingMethod on the test-only page /dev/fig-shootingmethod/ (ids fig-dev-sm-<key>). */

const KEYS = ['infinite', 'harmonic', 'finite', 'asymmetric', 'zoomed'];

const open = async (page: Page, id: string, steps = false) => {
  await page.goto(steps ? '/dev/fig-shootingmethod/?steps' : '/dev/fig-shootingmethod/');
  const fig = page.locator(`#fig-dev-sm-${id}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas'));
  if (steps) await page.waitForTimeout(400);
  return fig;
};

const ro = (fig: Locator, name: string) => fig.locator(`[data-readout="${name}"]`);
const num = async (fig: Locator, name: string) => Number(await ro(fig, name).locator('[data-num]').first().getAttribute('data-num'));
const tasks = async (page: Page) => Object.keys((await progress(page))?.tasks ?? {});
/** the slider whose label starts with `key:` (E, V₀) */
// a slider's text is its label followed directly by its value ("V₀: עומק הבור20", "הגדלת ψ×1"): match the label as a
// prefix (the keys used here are not prefixes of one another)
const slider = (fig: Locator, key: string) => fig.locator('label.slider').filter({ hasText: new RegExp(`^${key}`) }).locator('input[type=range]');

test.describe('ShootingMethod', () => {
  test('every figure renders without console errors, draws, and its read-outs have numbers', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    page.on('pageerror', (e) => errors.push(String(e)));
    await page.goto('/dev/fig-shootingmethod/');
    for (const key of KEYS) {
      const fig = page.locator(`#fig-dev-sm-${key}`);
      await fig.scrollIntoViewIfNeeded();
      await hydrated(fig.locator('canvas'));
      await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(50);
      for (const name of ['E', 'tail', 'nodes', 'found']) {
        expect(Number.isFinite(await num(fig, name)), `${key} ${name}`).toBe(true);
      }
    }
    expect(errors).toEqual([]);
  });

  test('infinite well: the tail flips sign across E1 and the node count rises by one', async ({ page }) => {
    const fig = await open(page, 'infinite');
    expect(await num(fig, 'E')).toBe(2.5);
    expect(await num(fig, 'nodes')).toBe(1);
    await slider(fig, 'E').fill('0.9');
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(0.9, 6);
    const below = await num(fig, 'tail');
    expect(await num(fig, 'nodes')).toBe(0);
    await slider(fig, 'E').fill('1.1');
    await expect.poll(() => num(fig, 'nodes')).toBe(1);
    expect(await num(fig, 'tail')).toBe(-below);
  });

  test('keys and a preset chip move E; the harmonic oscillator has nodes = levels below E', async ({ page }) => {
    const fig = await open(page, 'infinite');
    await fig.locator('canvas').focus();
    await page.keyboard.press('ArrowRight');
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(2.501, 6);
    await page.keyboard.press('Shift+ArrowLeft');
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(2.491, 6);
    await fig.getByRole('button', { name: 'אוסצילטור הרמוני' }).click();
    await expect.poll(() => num(fig, 'E')).toBe(1);
    expect(await num(fig, 'nodes')).toBe(1);
    await slider(fig, 'E').fill('3');
    await expect.poll(() => num(fig, 'nodes')).toBe(3);
  });

  test('find-ground ticks when the learner brackets E1 to 1 %, not before, and shows the exact value', async ({ page }) => {
    const fig = await open(page, 'infinite');
    await slider(fig, 'E').fill('0.9');
    await slider(fig, 'E').fill('1.1');
    expect(await num(fig, 'found')).toBe(0);
    expect(await tasks(page)).not.toContain('fig-dev-sm-infinite:find-ground');
    await expect(ro(fig, 'exact').locator('[data-num]')).toHaveCount(0);
    await slider(fig, 'E').fill('0.996');
    await slider(fig, 'E').fill('1.004');
    await expect.poll(() => num(fig, 'found')).toBe(1);
    await expect.poll(() => tasks(page)).toContain('fig-dev-sm-infinite:find-ground');
    expect(await num(fig, 'exact')).toBeCloseTo(1, 9);
  });

  test('find-third ticks at the level with two nodes (harmonic, E = 2.5)', async ({ page }) => {
    const fig = await open(page, 'harmonic');
    await slider(fig, 'E').fill('2.496');
    await slider(fig, 'E').fill('2.504');
    await expect.poll(() => num(fig, 'found')).toBe(1);
    await expect.poll(() => tasks(page)).toContain('fig-dev-sm-harmonic:find-third');
    expect(await ro(fig, 'found').getAttribute('data-ks')).toBe('2');
  });

  test('asymmetric-level ticks after the learner bisects on the number of nodes', async ({ page }) => {
    const fig = await open(page, 'asymmetric');
    let lo = 0.1;
    let hi = 1.0;
    await slider(fig, 'E').fill(String(lo));
    await slider(fig, 'E').fill(String(hi));
    expect(await num(fig, 'nodes')).toBe(1);
    for (let i = 0; i < 12 && hi - lo > 0.004; i++) {
      const mid = Math.round(((lo + hi) / 2) * 1000) / 1000;
      await slider(fig, 'E').fill(String(mid));
      await expect.poll(() => num(fig, 'E')).toBeCloseTo(mid, 6);
      if ((await num(fig, 'nodes')) >= 1) hi = mid;
      else lo = mid;
    }
    await expect.poll(() => tasks(page)).toContain('fig-dev-sm-asymmetric:asymmetric-level');
  });

  test('no-solution-below ticks after a second below V_min reached by the learner; a step into that state does not', async ({ page }) => {
    const fig = await open(page, 'harmonic', true);
    await page.locator('#fig-dev-sm-harmonic').locator('xpath=ancestor::div[contains(@class,"spread")]').locator('.step').click();
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(-0.3, 6);
    await page.waitForTimeout(1400);
    expect(await tasks(page)).not.toContain('fig-dev-sm-harmonic:no-solution-below');
    await slider(fig, 'E').fill('-0.35');
    await page.waitForTimeout(500);
    expect(await tasks(page)).not.toContain('fig-dev-sm-harmonic:no-solution-below');
    await expect.poll(() => tasks(page), { timeout: 3000 }).toContain('fig-dev-sm-harmonic:no-solution-below');
  });

  test('below V_min the shot has no node and the tail is positive', async ({ page }) => {
    const fig = await open(page, 'harmonic');
    await slider(fig, 'E').fill('-0.3');
    await expect.poll(() => num(fig, 'nodes')).toBe(0);
    expect(await num(fig, 'tail')).toBe(1);
  });

  test('the finite well V0 slider and the zoom slider redraw without errors', async ({ page }) => {
    const fig = await open(page, 'finite');
    await slider(fig, 'V₀').fill('20');
    await slider(fig, 'הגדלת ψ').fill('10');
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(50);
  });

  test('no sideways overflow at 390 px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/dev/fig-shootingmethod/');
    for (const key of KEYS) {
      const fig = page.locator(`#fig-dev-sm-${key}`);
      await fig.scrollIntoViewIfNeeded();
      await hydrated(fig.locator('canvas'));
    }
    const w = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
    expect(w[0]).toBeLessThanOrEqual(w[1]);
  });
});
