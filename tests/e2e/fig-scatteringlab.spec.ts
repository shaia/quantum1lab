import { expect, test, type Locator, type Page } from '@playwright/test';
import { hydrated, inked, progress } from './helpers';

/** ScatteringLab on the test-only page /dev/fig-scatteringlab/ (ids fig-dev-sl-<key>). */

const KEYS = ['step', 'step-above', 'barrier', 'barrier-wkb', 'well', 'delta', 'double-delta', 'double-barrier', 'double-barrier-log', 'density', 're'];

const open = async (page: Page, id: string, steps = false) => {
  await page.goto(steps ? '/dev/fig-scatteringlab/?steps' : '/dev/fig-scatteringlab/');
  const fig = page.locator(`#fig-dev-sl-${id}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas'));
  if (steps) await page.waitForTimeout(400);
  return fig;
};

const ro = (fig: Locator, name: string) => fig.locator(`[data-readout="${name}"]`);
const num = async (fig: Locator, name: string) => Number(await ro(fig, name).locator('[data-num]').first().getAttribute('data-num'));
const tasks = async (page: Page) => Object.keys((await progress(page))?.tasks ?? {});
/** the slider whose label starts with `key:` (E, V₀, a, α, d) */
const slider = (fig: Locator, key: string) => fig.locator('label.slider').filter({ hasText: new RegExp(`^${key}:`) }).locator('input[type=range]');

test.describe('ScatteringLab', () => {
  test('every figure renders without console errors, draws, and every read-out has a number; R + T shows 1.000', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    page.on('pageerror', (e) => errors.push(String(e)));
    await page.goto('/dev/fig-scatteringlab/');
    for (const key of KEYS) {
      const fig = page.locator(`#fig-dev-sl-${key}`);
      await fig.scrollIntoViewIfNeeded();
      await hydrated(fig.locator('canvas'));
      await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(50);
      for (const name of ['E', 'R', 'T', 'RT', 'k']) {
        const v = await num(fig, name);
        expect(Number.isFinite(v), `${key} ${name}`).toBe(true);
      }
      await expect(ro(fig, 'RT').locator('[data-value]')).toHaveText('1.000');
      expect(Math.abs((await num(fig, 'R')) + (await num(fig, 'T')) - 1)).toBeLessThan(1e-9);
    }
    expect(errors).toEqual([]);
  });

  test('step below the step reflects everything; above it R is the Fresnel-like ratio; the E slider and the keys move E', async ({ page }) => {
    const fig = await open(page, 'step');
    expect(await num(fig, 'R')).toBe(1);
    expect(await num(fig, 'T')).toBe(0);
    await expect(ro(fig, 'kappa')).toBeVisible();
    await slider(fig, 'E').fill('2');
    await expect.poll(() => num(fig, 'E')).toBe(2);
    const k1 = Math.sqrt(2 * 2 * 2);
    const k2 = Math.sqrt(2 * (2 * 2 - 2));
    expect(await num(fig, 'R')).toBeCloseTo(((k1 - k2) / (k1 + k2)) ** 2, 6);
    await expect(ro(fig, 'q')).toBeVisible();
    await fig.locator('canvas').focus();
    await page.keyboard.press('ArrowRight');
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(2.005, 6);
    await page.keyboard.press('Shift+ArrowLeft');
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(1.955, 6);
  });

  test('barrier: T matches the closed form; WKB and the log toggle', async ({ page }) => {
    const fig = await open(page, 'barrier');
    const E = 1;
    const kappa = Math.sqrt(2 * (2 - E));
    expect(await num(fig, 'T')).toBeCloseTo(1 / (1 + (4 * Math.sinh(kappa) ** 2) / (4 * E * (2 - E))), 6);
    await expect(ro(fig, 'Twkb')).toHaveCount(0);
    await fig.getByRole('button', { name: 'WKB' }).click();
    expect(await num(fig, 'Twkb')).toBeCloseTo(Math.exp(-2 * kappa), 6);
    const log = fig.getByRole('button', { name: 'סולם לוגריתמי' });
    await log.click();
    await expect(log).toHaveAttribute('aria-pressed', 'true');
    await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(50);
  });

  test('the thick barrier reads T of order 1e-12 and R + T stays 1.000', async ({ page }) => {
    const fig = await open(page, 'barrier-wkb');
    await slider(fig, 'E').fill('0.01');
    await slider(fig, 'V₀').fill('8');
    await slider(fig, 'a').fill('4');
    await expect.poll(() => num(fig, 'T')).toBeLessThan(1e-12);
    await expect(ro(fig, 'RT').locator('[data-value]')).toHaveText('1.000');
  });

  test('tunnel-small ticks from the learner changing a, not from a step', async ({ page }) => {
    const fig = await open(page, 'barrier', true);
    await fig.scrollIntoViewIfNeeded();
    await page.locator('#fig-dev-sl-barrier').locator('xpath=ancestor::div[contains(@class,"spread")]').locator('.step').click();
    await expect.poll(() => num(fig, 'T')).toBeLessThan(1e-3);
    expect(await tasks(page)).not.toContain('fig-dev-sl-barrier:tunnel-small');
    await slider(fig, 'a').fill('3.25');
    await expect.poll(() => tasks(page)).toContain('fig-dev-sl-barrier:tunnel-small');
  });

  test('delta-half ticks when the learner sets E to 1 (units α²/2), not before', async ({ page }) => {
    const fig = await open(page, 'delta');
    expect(await num(fig, 'T')).toBeCloseTo(1 / 3, 6);
    expect(await tasks(page)).not.toContain('fig-dev-sl-delta:delta-half');
    await slider(fig, 'E').fill('1');
    await expect.poll(() => num(fig, 'T')).toBeCloseTo(0.5, 6);
    await expect.poll(() => tasks(page)).toContain('fig-dev-sl-delta:delta-half');
  });

  test('resonance ticks at the well peak (T > 0.999) and not at the high-energy tail', async ({ page }) => {
    const fig = await open(page, 'well');
    await slider(fig, 'E').fill('3');
    expect(await num(fig, 'T')).toBeLessThan(0.999);
    expect(await tasks(page)).not.toContain('fig-dev-sl-well:resonance');
    await slider(fig, 'E').fill('0.715');
    await expect.poll(() => num(fig, 'T')).toBeGreaterThan(0.999);
    await expect.poll(() => tasks(page)).toContain('fig-dev-sl-well:resonance');
  });

  test('above-reflect ticks for the step with E just above V0', async ({ page }) => {
    const fig = await open(page, 'step');
    await slider(fig, 'E').fill('2');
    expect(await tasks(page)).not.toContain('fig-dev-sl-step:above-reflect');
    await slider(fig, 'E').fill('1.1');
    await expect.poll(() => tasks(page)).toContain('fig-dev-sl-step:above-reflect');
  });

  test('no sideways overflow at 390 px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/dev/fig-scatteringlab/');
    for (const key of ['step', 'double-barrier', 'double-delta']) {
      const fig = page.locator(`#fig-dev-sl-${key}`);
      await fig.scrollIntoViewIfNeeded();
      await hydrated(fig.locator('canvas'));
    }
    const w = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
    expect(w[0]).toBeLessThanOrEqual(w[1]);
  });
});
