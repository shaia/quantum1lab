import { expect, test, type Locator, type Page } from '@playwright/test';
import { hydrated, inked, progress } from './helpers';

/** WellExplorer on the test-only page /dev/fig-wellexplorer/ (ids fig-dev-we-<key>). */

const KEYS = [
  'infinite',
  'infinite-evolve',
  'finite',
  'finite-shallow',
  'finite-evolve',
  'delta',
  'double-closed',
  'double-open',
  'oscillator',
  'oscillator-evolve',
];

const open = async (page: Page, key: string, steps = false) => {
  await page.goto(steps ? '/dev/fig-wellexplorer/?steps' : '/dev/fig-wellexplorer/');
  const fig = page.locator(`#fig-dev-we-${key}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas'));
  if (steps) await page.waitForTimeout(400);
  return fig;
};

const ro = (fig: Locator, name: string) => fig.locator(`[data-readout="${name}"]`);
const num = async (fig: Locator, name: string) => Number(await ro(fig, name).locator('[data-num]').first().getAttribute('data-num'));
const tasks = async (page: Page) => Object.keys((await progress(page))?.tasks ?? {});
const slider = (fig: Locator, label: string) => fig.locator('label.slider', { hasText: label }).locator('input[type=range]');

test.describe('WellExplorer', () => {
  test('every figure renders with no console errors, draws, and every read-out has a number', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto('/dev/fig-wellexplorer/');
    for (const key of KEYS) {
      const fig = page.locator(`#fig-dev-we-${key}`);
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

  test('infinite well: the arrow keys move n, E = n²π²/2L² exactly, the drawn nodes number n − 1', async ({ page }) => {
    const fig = await open(page, 'infinite');
    await expect(fig.locator('input[type=range]').first()).toHaveAttribute('dir', 'ltr');
    expect(await num(fig, 'n')).toBe(2);
    expect(await num(fig, 'E')).toBeCloseTo((4 * Math.PI ** 2) / 2, 8);
    await expect(ro(fig, 'E')).toHaveAttribute('data-exact', 'true');
    expect(await num(fig, 'nodes')).toBe(1);
    await fig.locator('canvas').focus();
    await page.keyboard.press('ArrowUp');
    await expect.poll(() => num(fig, 'n')).toBe(3);
    expect(await num(fig, 'E')).toBeCloseTo((9 * Math.PI ** 2) / 2, 8);
    expect(await num(fig, 'nodes')).toBe(2);
    expect(await num(fig, 'Pin')).toBeCloseTo(1, 3);
    await page.keyboard.press('ArrowDown');
    await page.keyboard.press('ArrowDown');
    await expect.poll(() => num(fig, 'n')).toBe(1);
    expect(await num(fig, 'nodes')).toBe(0);
  });

  test('nodes-3 ticks from the learner moving to n = 4, not at the start and not from a step', async ({ page }) => {
    const fig = await open(page, 'infinite');
    expect(await tasks(page)).toEqual([]);
    await fig.locator('canvas').focus();
    await page.keyboard.press('ArrowUp');
    await expect.poll(() => num(fig, 'nodes')).toBe(2);
    expect(await tasks(page)).toEqual([]);
    await page.keyboard.press('ArrowUp');
    await expect.poll(() => num(fig, 'nodes')).toBe(3);
    await expect.poll(() => tasks(page)).toContain('fig-dev-we-infinite:nodes-3');
  });

  test('a Step sets n and ticks nothing', async ({ page }) => {
    const fig = await open(page, 'infinite', true);
    await page.locator('.step[data-fig="fig-dev-we-infinite"]').first().evaluate((el) => (el as HTMLElement).click());
    await expect.poll(() => num(fig, 'n')).toBe(4);
    expect(await num(fig, 'nodes')).toBe(3);
    expect(await tasks(page)).toEqual([]);
  });

  test('finite well: ⌈2z₀/π⌉ bound states; the z₀ slider reaches 3 states and one state, both tick', async ({ page }) => {
    const fig = await open(page, 'finite');
    expect(await num(fig, 'count')).toBe(6);
    await expect(ro(fig, 'E')).toHaveAttribute('data-exact', 'false');
    expect(await num(fig, 'E')).toBeLessThan(0);
    expect(await num(fig, 'nodes')).toBe(2);
    expect(await num(fig, 'decay')).toBeGreaterThan(0);
    expect(await tasks(page)).toEqual([]);
    await slider(fig, 'z₀').fill('4');
    await expect.poll(() => num(fig, 'count')).toBe(3);
    await expect.poll(() => tasks(page)).toContain('fig-dev-we-finite:finite-three');
    await slider(fig, 'z₀').fill('1.2');
    await expect.poll(() => num(fig, 'count')).toBe(1);
    await expect.poll(() => tasks(page)).toContain('fig-dev-we-finite:shallow-one');
  });

  test('finite well: a level with Pout > 0.2 appears just above a threshold of z₀, and ticks forbidden-prob', async ({ page }) => {
    const fig = await open(page, 'finite');
    expect(await num(fig, 'Pout')).toBeLessThan(0.2);
    await slider(fig, 'z₀').fill('4.8');
    await expect.poll(() => num(fig, 'count')).toBe(4);
    await fig.locator('canvas').focus();
    await page.keyboard.press('ArrowUp');
    await expect.poll(() => num(fig, 'n')).toBe(4);
    expect(await num(fig, 'Pout')).toBeGreaterThan(0.2);
    expect(await num(fig, 'Pin')).toBeCloseTo(1 - (await num(fig, 'Pout')), 3);
    await expect.poll(() => tasks(page)).toContain('fig-dev-we-finite:forbidden-prob');
  });

  test('double δ: the odd state appears when αd passes 1, and double-odd ticks', async ({ page }) => {
    const fig = await open(page, 'double-closed');
    expect(await num(fig, 'count')).toBe(1);
    expect(await tasks(page)).toEqual([]);
    await slider(fig, 'd:').fill('1.5');
    await expect.poll(() => num(fig, 'count')).toBe(2);
    await expect.poll(() => tasks(page)).toContain('fig-dev-we-double-closed:double-odd');
  });

  test('δ well and oscillator: exact levels and the node count', async ({ page }) => {
    const d = await open(page, 'delta');
    expect(await num(d, 'E')).toBeCloseTo(-(1.5 * 1.5) / 2, 10);
    await expect(ro(d, 'E')).toHaveAttribute('data-exact', 'true');
    expect(await num(d, 'count')).toBe(1);
    expect(await num(d, 'Pin')).toBeCloseTo(1 - Math.exp(-2), 6);
    const o = await open(page, 'oscillator');
    expect(await num(o, 'n')).toBe(4);
    expect(await num(o, 'E')).toBeCloseTo(4.5, 10);
    expect(await num(o, 'nodes')).toBe(4);
  });

  test('evolve, infinite well: T = 4L²/π, the t slider reaches it, revival ticks only by the learner, the norm stays 1', async ({ page }) => {
    const fig = await open(page, 'infinite-evolve');
    const T = 4 / Math.PI;
    expect(await num(fig, 'T')).toBeCloseTo(T, 8);
    expect(await num(fig, 't')).toBe(0);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
    await expect(ro(fig, 'norm').locator('[data-value]')).toHaveText('1.000');
    await slider(fig, 't:').fill('100');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(T / 2, 6);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
    expect(await tasks(page)).toEqual([]);
    await slider(fig, 't:').fill('200');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(T, 6);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
    await expect.poll(() => tasks(page)).toContain('fig-dev-we-infinite-evolve:revival');
  });

  test('evolve: the norm reads 1.000 and ⟨H⟩ is constant while time runs (play, then pause)', async ({ page }) => {
    const fig = await open(page, 'oscillator-evolve');
    const eh0 = await num(fig, 'Eh');
    expect(eh0).toBeCloseTo(1, 10);
    expect(await num(fig, 'T')).toBeCloseTo(2 * Math.PI, 8);
    await fig.getByRole('button', { name: 'הפעלה' }).click();
    await expect.poll(() => num(fig, 't')).toBeGreaterThan(0.2);
    await fig.getByRole('button', { name: 'עצירה' }).click();
    // the click is applied on the next render: wait for the button to say "play" again, then t must not move
    await expect(fig.getByRole('button', { name: 'הפעלה' })).toBeVisible();
    const t1 = await num(fig, 't');
    await page.waitForTimeout(400);
    expect(await num(fig, 't')).toBe(t1);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
    expect(await num(fig, 'Eh')).toBe(eh0);
    // Δx² = 1 − cos²(t)/2 for (ψ₀ + ψ₁)/√2; |c|² = ½ each
    expect(await num(fig, 'dx')).toBeCloseTo(Math.sqrt(1 - Math.cos(t1) ** 2 / 2), 3);
    await expect(ro(fig, 'c2')).toHaveAttribute('data-probs', '0.500000,0.500000');
    await expect(ro(fig, 'c2').locator('[data-value]')).toContainText('|c₀|² = 0.50, |c₁|² = 0.50');
    // ⟨x⟩ of (ψ₀ + ψ₁)/√2 is cos(t)/√2
    expect(await num(fig, 'Ex')).toBeCloseTo(Math.SQRT1_2 * Math.cos(t1), 3);
    const f = await open(page, 'finite-evolve');
    await slider(f, 't:').fill('120');
    expect(await num(f, 'norm')).toBeCloseTo(1, 3);
  });

  test('every figure draws, and nothing widens the page at 390 px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/dev/fig-wellexplorer/');
    for (const key of KEYS) {
      const canvas = page.locator(`#fig-dev-we-${key} canvas`);
      await canvas.scrollIntoViewIfNeeded();
      await hydrated(canvas);
      await expect.poll(() => inked(canvas), { message: key }).toBeGreaterThan(50);
    }
    const { sw, cw } = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth }));
    expect(sw).toBeLessThanOrEqual(cw);
  });
});
