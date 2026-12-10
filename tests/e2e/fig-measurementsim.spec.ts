import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** MeasurementSim on the test-only page /dev/fig-measurementsim/ (ids fig-dev-ms-<key>). */

const KEYS = ['single', 'sequence', 'stats', 'degenerate', 'nondiag'];

const open = async (page: Page, id: string, steps = false) => {
  const errors: string[] = [];
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto(steps ? '/dev/fig-measurementsim/?steps' : '/dev/fig-measurementsim/');
  if (!steps) await freezeSteps(page);
  const fig = page.locator(`#fig-dev-ms-${id}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas'));
  if (steps) await page.waitForTimeout(400);
  return { fig, errors };
};

const ro = (fig: Locator, name: string) => fig.locator(`[data-readout="${name}"]`);
const num = async (fig: Locator, name: string) => Number(await ro(fig, name).locator('[data-num]').first().getAttribute('data-num'));
const probs = async (fig: Locator, name: string) => ((await ro(fig, name).getAttribute('data-probs')) ?? '').split(',').map(Number);
const tasks = async (page: Page) => Object.keys((await progress(page))?.tasks ?? {});
const btn = (fig: Locator, label: string) => fig.locator('button', { hasText: label }).first();

test.describe('MeasurementSim', () => {
  test('every figure draws with no console errors and every read-out carries a number', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    page.on('pageerror', (e) => errors.push(String(e)));
    await page.goto('/dev/fig-measurementsim/');
    for (const k of KEYS) {
      const fig = page.locator(`#fig-dev-ms-${k}`);
      await fig.scrollIntoViewIfNeeded();
      await hydrated(fig.locator('canvas'));
      await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(50);
      const names = ['N'];
      if (k === 'sequence') names.push('Pchain', 'fracChain');
      else names.push('freq', 'born', 'dev', 'stateAfter');
      if (k === 'stats' || k === 'nondiag') names.push('mean', 'std', 'expect', 'uncert');
      for (const n of names) expect(Number.isFinite(await num(fig, n)), `${k}:${n}`).toBe(true);
      await expect(fig.locator('.sim-stage')).toHaveCSS('direction', 'ltr');
    }
    expect(errors).toEqual([]);
  });

  test('the buttons add 1, 10 and 1000 measurements; reset-counts returns to N = 0', async ({ page }) => {
    const { fig } = await open(page, 'single');
    expect(await num(fig, 'N')).toBe(0);
    await btn(fig, 'מדידה אחת').click();
    await expect.poll(() => num(fig, 'N')).toBe(1);
    await btn(fig, '×10').click();
    await expect.poll(() => num(fig, 'N')).toBe(11);
    await btn(fig, '×1000').click();
    await expect.poll(() => num(fig, 'N')).toBe(1011);
    await btn(fig, 'איפוס ספירה').click();
    await expect.poll(() => num(fig, 'N')).toBe(0);
  });

  test('born is exact: cos²(θ/2) for the state 69° from the analyser; frequencies approach it; converge ticks from the learner', async ({ page }) => {
    const { fig } = await open(page, 'single');
    const b = await probs(fig, 'born');
    expect(b[0]).toBeCloseTo(Math.cos(1.2 / 2) ** 2, 4);
    expect(b[0]! + b[1]!).toBeCloseTo(1, 5);
    expect(await tasks(page)).not.toContain('fig-dev-ms-single:converge');
    await btn(fig, '×1000').click();
    await btn(fig, '×1000').click();
    await btn(fig, '×1000').click();
    await expect.poll(() => num(fig, 'N')).toBe(3000);
    expect(await num(fig, 'dev')).toBeLessThan(0.03);
    await expect.poll(() => tasks(page)).toContain('fig-dev-ms-single:converge');
  });

  test('a change of the state starts a new experiment (N = 0); the same seed repeats the same counts', async ({ page }) => {
    const { fig } = await open(page, 'single');
    await btn(fig, '×1000').click();
    const first = await probs(fig, 'freq');
    await btn(fig, 'איפוס ספירה').click();
    await btn(fig, '×1000').click();
    expect(await probs(fig, 'freq')).toEqual(first);
    await fig.locator('input[type=range]').first().fill('90');
    await expect.poll(() => num(fig, 'N')).toBe(0);
  });

  test('chain z, x, z: Pchain = 1/4, fracChain near it, and chain-revival ticks only after the learner inserts x', async ({ page }) => {
    const { fig } = await open(page, 'sequence');
    expect(await num(fig, 'Pchain')).toBeCloseTo(0, 9);
    await btn(fig, '×1000').click();
    await expect.poll(() => num(fig, 'fracChain')).toBe(0);
    expect(await tasks(page)).not.toContain('fig-dev-ms-sequence:chain-revival');
    await fig.locator('button[aria-label="הוספת מנתח x אחרי מנתח 1"]').click();
    await expect.poll(() => num(fig, 'Pchain')).toBeCloseTo(0.25, 6);
    await btn(fig, '×1000').click();
    await btn(fig, '×1000').click();
    await expect.poll(() => num(fig, 'N')).toBe(2000);
    expect(await num(fig, 'fracChain')).toBeGreaterThan(0.2);
    await expect.poll(() => tasks(page)).toContain('fig-dev-ms-sequence:chain-revival');
  });

  test('stats: ⟨A⟩ and ΔA are exact; the running mean and std approach them', async ({ page }) => {
    const { fig } = await open(page, 'stats');
    const e = await num(fig, 'expect');
    const u = await num(fig, 'uncert');
    for (let i = 0; i < 10; i++) await btn(fig, '×1000').click();
    await expect.poll(() => num(fig, 'N')).toBe(10000);
    expect(Math.abs((await num(fig, 'mean')) - e)).toBeLessThan(0.05);
    expect(Math.abs((await num(fig, 'std')) - u)).toBeLessThan(0.05);
  });

  test('degenerate three-level: born(1) = 2/3; the collapse onto the eigenspace ticks the task from a measurement', async ({ page }) => {
    const { fig } = await open(page, 'degenerate');
    const b = await probs(fig, 'born');
    expect(b[0]).toBeCloseTo(2 / 3, 5);
    expect(await tasks(page)).not.toContain('fig-dev-ms-degenerate:degenerate-collapse');
    for (let i = 0; i < 10; i++) await btn(fig, 'מדידה אחת').click();
    await expect.poll(() => tasks(page)).toContain('fig-dev-ms-degenerate:degenerate-collapse');
    await expect(ro(fig, 'stateAfter')).toContainText('|3⟩: 0.00');
  });

  test('a step with runs does not tick a task', async ({ page }) => {
    const { fig } = await open(page, 'single', true);
    await page.locator('[data-fig="fig-dev-ms-single"]').first().click();
    await expect.poll(() => num(fig, 'N')).toBe(200);
    expect(await tasks(page)).toEqual([]);
  });

  test('Enter on the canvas measures once', async ({ page }) => {
    const { fig } = await open(page, 'single');
    await fig.locator('canvas').focus();
    await page.keyboard.press('Enter');
    await expect.poll(() => num(fig, 'N')).toBe(1);
  });

  test('no sideways overflow at 390 px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 800 });
    await open(page, 'sequence');
    const w = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
    expect(w[0]).toBeLessThanOrEqual(w[1]);
  });
});
