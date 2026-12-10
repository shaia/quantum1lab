import { expect, test, type Locator, type Page } from '@playwright/test';
import { hydrated, inked, progress } from './helpers';

/** PhasorClock on the test-only page /dev/fig-phasorclock/ (ids fig-dev-pc-<key>). */

const KEYS = ['two', 'two-diag', 'three', 'single', 'shift'];

const open = async (page: Page, key: string, steps = false) => {
  await page.goto(steps ? '/dev/fig-phasorclock/?steps' : '/dev/fig-phasorclock/');
  const fig = page.locator(`#fig-dev-pc-${key}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas'));
  if (steps) await page.waitForTimeout(400);
  return fig;
};

const ro = (fig: Locator, name: string) => fig.locator(`[data-readout="${name}"]`);
const num = async (fig: Locator, name: string) => Number(await ro(fig, name).locator('[data-num]').first().getAttribute('data-num'));
const tasks = async (page: Page) => Object.keys((await progress(page))?.tasks ?? {});
const slider = (fig: Locator, label: string) => fig.locator('label.slider', { hasText: label }).locator('input[type=range]');

test.describe('PhasorClock', () => {
  test('every figure renders with no console errors, draws, and every read-out has a number', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto('/dev/fig-phasorclock/');
    for (const key of KEYS) {
      const fig = page.locator(`#fig-dev-pc-${key}`);
      const canvas = fig.locator('canvas');
      await canvas.scrollIntoViewIfNeeded();
      await hydrated(canvas);
      await expect.poll(() => inked(canvas), { message: key }).toBeGreaterThan(50);
      await expect(fig.locator('.sim-stage')).toHaveCSS('direction', 'ltr');
      for (const name of ['t', 'probs', 'expect', 'period', 'relPhase', 'norm'])
        expect(Number.isFinite(await num(fig, name)), `${key}: ${name}`).toBe(true);
    }
    expect(errors).toEqual([]);
  });

  test('read-outs: probabilities and norm are constant, the period is 2π/(E₂−E₁), ⟨A⟩ starts at 1', async ({ page }) => {
    const fig = await open(page, 'two');
    await expect(fig.locator('input[type=range]').first()).toHaveAttribute('dir', 'ltr');
    expect(await num(fig, 'period')).toBeCloseTo(Math.PI, 3);
    expect(await num(fig, 'expect')).toBeCloseTo(1, 3);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
    await expect(ro(fig, 'probs')).toHaveAttribute('data-probs', '0.500000,0.500000');
    await slider(fig, 't:').fill('100');
    await expect.poll(() => num(fig, 't')).toBeGreaterThan(1);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
    await expect(ro(fig, 'probs')).toHaveAttribute('data-probs', '0.500000,0.500000');
  });

  test('a key moves t and ⟨A⟩ follows cos(2t); a diagonal observable stays constant', async ({ page }) => {
    const fig = await open(page, 'two');
    await fig.locator('canvas').focus();
    await page.keyboard.press('Shift+ArrowRight');
    await expect.poll(() => num(fig, 't')).toBeGreaterThan(0.1);
    const t = await num(fig, 't');
    expect(await num(fig, 'expect')).toBeCloseTo(Math.cos(2 * t), 3);
    const d = await open(page, 'two-diag');
    const e0 = await num(d, 'expect');
    await slider(d, 't:').fill('120');
    await expect.poll(() => num(d, 't')).toBeGreaterThan(1);
    expect(await num(d, 'expect')).toBeCloseTo(e0, 6);
  });

  test('play and pause: t advances while playing and stops when paused', async ({ page }) => {
    const fig = await open(page, 'two');
    await fig.getByRole('button', { name: 'הפעלה' }).click();
    await expect.poll(() => num(fig, 't')).toBeGreaterThan(0.2);
    await fig.getByRole('button', { name: 'עצירה' }).click();
    await page.waitForTimeout(150);
    const t = await num(fig, 't');
    await page.waitForTimeout(500);
    expect(await num(fig, 't')).toBe(t);
  });

  test('stationary ticks when the learner chooses a single level, not at the start', async ({ page }) => {
    const fig = await open(page, 'two');
    expect(await tasks(page)).toEqual([]);
    await fig.getByRole('button', { name: 'רמה 1 בלבד' }).click();
    await expect.poll(() => tasks(page)).toContain('fig-dev-pc-two:stationary');
  });

  test('beat-period ticks when t is moved to 2π/(E₂−E₁) within 2%', async ({ page }) => {
    const fig = await open(page, 'two');
    // the slider has 300 positions over 2.5 periods: position 120 is t = 0.4 of the axis = exactly one period
    await slider(fig, 't:').fill('120');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(await num(fig, 'period'), 2);
    await expect.poll(() => tasks(page)).toContain('fig-dev-pc-two:beat-period');
  });

  test('shift-invariant: the global shift leaves ⟨A⟩(t) unchanged and ticks; probs unchanged', async ({ page }) => {
    const fig = await open(page, 'shift');
    const e0 = await num(fig, 'expect');
    expect(await tasks(page)).toEqual([]);
    await slider(fig, 'הזזה כללית').fill('2');
    await expect.poll(() => tasks(page)).toContain('fig-dev-pc-shift:shift-invariant');
    expect(await num(fig, 'expect')).toBeCloseTo(e0, 6);
    expect(await num(fig, 'norm')).toBeCloseTo(1, 3);
  });

  test('a Step sets the shift and the time and ticks nothing', async ({ page }) => {
    const fig = await open(page, 'two', true);
    await page.locator('.step[data-fig="fig-dev-pc-two"]').first().evaluate((el) => (el as HTMLElement).click());
    await expect.poll(() => num(fig, 't')).toBeCloseTo(1.5, 3);
    expect(await tasks(page)).toEqual([]);
  });

  test('3 levels: an energy slider changes the period; no sideways overflow at 390 px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    const fig = await open(page, 'three');
    expect(await num(fig, 'period')).toBeCloseTo((2 * Math.PI) / 1.5, 3);
    await slider(fig, 'E₂:').fill('3');
    await expect.poll(() => num(fig, 'period')).toBeCloseTo((2 * Math.PI) / 2.5, 3);
    expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(0);
  });
});
