import { expect, test, type Locator, type Page } from '@playwright/test';
import { hydrated, inked, progress } from './helpers';

/** GraphicalQuantization on the test-only page /dev/fig-graphicalquantization/ (ids fig-dev-gq-<key>). */

const KEYS = ['default', 'shallow', 'deep', 'odd', 'threshold'];

const open = async (page: Page, key: string, steps = false) => {
  await page.goto(steps ? '/dev/fig-graphicalquantization/?steps' : '/dev/fig-graphicalquantization/');
  const fig = page.locator(`#fig-dev-gq-${key}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas'));
  if (steps) await page.waitForTimeout(400);
  return fig;
};

const ro = (fig: Locator, name: string) => fig.locator(`[data-readout="${name}"]`);
const num = async (fig: Locator, name: string) => Number(await ro(fig, name).locator('[data-num]').first().getAttribute('data-num'));
const tasks = async (page: Page) => Object.keys((await progress(page))?.tasks ?? {});
const z0Slider = (fig: Locator) => fig.locator('label.slider', { hasText: 'z₀' }).locator('input[type=range]');

test.describe('GraphicalQuantization', () => {
  test('every figure renders with no console errors, draws, and every read-out has a number', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto('/dev/fig-graphicalquantization/');
    for (const key of KEYS) {
      const fig = page.locator(`#fig-dev-gq-${key}`);
      const canvas = fig.locator('canvas');
      await canvas.scrollIntoViewIfNeeded();
      await hydrated(canvas);
      await expect.poll(() => inked(canvas), { message: key }).toBeGreaterThan(50);
      await expect(fig.locator('.sim-stage')).toHaveCSS('direction', 'ltr');
      const nums = await fig.locator('[data-readout] [data-num]').evaluateAll((els) => els.map((e) => Number(e.getAttribute('data-num'))));
      expect(nums.length, key).toBeGreaterThanOrEqual(6);
      for (const v of nums) expect(Number.isFinite(v), `${key}: ${v}`).toBe(true);
    }
    expect(errors).toEqual([]);
  });

  test('the read-outs: z₀ = 4 gives ⌈2z₀/π⌉ = 3 states, even then odd, E/V₀ in (−1, 0), next threshold 3π/2', async ({ page }) => {
    const fig = await open(page, 'default');
    await expect(z0Slider(fig)).toHaveAttribute('dir', 'ltr');
    expect(await num(fig, 'z0')).toBe(4);
    expect(await num(fig, 'count')).toBe(3);
    const xi = (await ro(fig, 'roots').getAttribute('data-values'))!.split(',').map(Number);
    expect(xi).toHaveLength(3);
    for (const x of xi) expect(x).toBeLessThan(4);
    expect(xi).toEqual([...xi].sort((p, q) => p - q));
    const E = (await ro(fig, 'energies').getAttribute('data-values'))!.split(',').map(Number);
    for (const e of E) {
      expect(e).toBeLessThan(0);
      expect(e).toBeGreaterThan(-1);
    }
    expect(await num(fig, 'next')).toBeCloseTo((3 * Math.PI) / 2, 8);
    await expect(ro(fig, 'root')).toHaveAttribute('data-parity', 'even');
  });

  test('the z₀ slider and the arrow keys change the count', async ({ page }) => {
    const fig = await open(page, 'default');
    await z0Slider(fig).fill('1.2');
    await expect.poll(() => num(fig, 'count')).toBe(1);
    await expect.poll(() => num(fig, 'z0')).toBeCloseTo(1.2, 8);
    await fig.locator('canvas').focus();
    await page.keyboard.press('Shift+ArrowRight');
    await expect.poll(() => num(fig, 'z0')).toBeCloseTo(1.7, 8);
    await expect.poll(() => num(fig, 'count')).toBe(2);
  });

  test('V₀ and a give z₀ = a√(2V₀)', async ({ page }) => {
    const fig = await open(page, 'threshold');
    expect(await num(fig, 'z0')).toBeCloseTo(3.17, 8);
    const alt = await open(page, 'shallow');
    expect(await num(alt, 'z0')).toBeCloseTo(1.2, 8);
  });

  test('tasks tick from the learner moving z₀, not at the start, not from a chip, not from a step', async ({ page }) => {
    const fig = await open(page, 'default');
    expect(await tasks(page)).toEqual([]);
    // z₀ = 4 already holds three states: it must not tick before the learner moves
    await fig.getByRole('button', { name: 'n = 2' }).click();
    await expect.poll(() => num(fig, 'root')).toBe(2);
    expect(await tasks(page)).toEqual([]);
    await z0Slider(fig).fill('4.1');
    await expect.poll(() => tasks(page)).toContain('fig-dev-gq-default:three-states');
    await z0Slider(fig).fill('1.2');
    await expect.poll(() => tasks(page)).toContain('fig-dev-gq-default:one-state');
    expect(await tasks(page)).not.toContain('fig-dev-gq-default:threshold');
    // just above π/2 = 1.5708: 1.58 is within 1 %
    await z0Slider(fig).fill('1.58');
    await expect.poll(() => tasks(page)).toContain('fig-dev-gq-default:threshold');
  });

  test('a Step sets z₀ and ticks nothing', async ({ page }) => {
    const fig = await open(page, 'default', true);
    await page.locator('.step[data-fig="fig-dev-gq-default"]').first().evaluate((el) => (el as HTMLElement).click());
    await expect.poll(() => num(fig, 'z0')).toBe(2.2);
    expect(await num(fig, 'count')).toBe(2);
    expect(await tasks(page)).toEqual([]);
  });

  test('every figure draws, and nothing widens the page at 390 px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/dev/fig-graphicalquantization/');
    for (const key of KEYS) {
      const canvas = page.locator(`#fig-dev-gq-${key} canvas`);
      await canvas.scrollIntoViewIfNeeded();
      await hydrated(canvas);
      await expect.poll(() => inked(canvas), { message: key }).toBeGreaterThan(50);
    }
    const { sw, cw } = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth }));
    expect(sw).toBeLessThanOrEqual(cw);
  });
});
