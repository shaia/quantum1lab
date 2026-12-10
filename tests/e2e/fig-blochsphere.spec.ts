import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** BlochSphere on the test-only page /dev/fig-blochsphere/ (ids fig-dev-bs-<key>). */

const KEYS = ['state', 'axis', 'robertson', 'precess-z', 'precess-tilt', 'mixed'];

const open = async (page: Page, id: string, steps = false) => {
  const errors: string[] = [];
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto(steps ? '/dev/fig-blochsphere/?steps' : '/dev/fig-blochsphere/');
  if (!steps) await freezeSteps(page);
  const fig = page.locator(`#fig-dev-bs-${id}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas'));
  if (steps) await page.waitForTimeout(400);
  return { fig, errors };
};

const ro = (fig: Locator, name: string) => fig.locator(`[data-readout="${name}"]`);
const num = async (fig: Locator, name: string) => Number(await ro(fig, name).locator('[data-num]').first().getAttribute('data-num'));
const tasks = async (page: Page) => Object.keys((await progress(page))?.tasks ?? {});
const slider = (fig: Locator, i: number) => fig.locator('input[type=range]').nth(i);

test.describe('BlochSphere', () => {
  test('every figure draws with no console errors and every read-out carries a number', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    page.on('pageerror', (e) => errors.push(String(e)));
    await page.goto('/dev/fig-blochsphere/');
    for (const k of KEYS) {
      const fig = page.locator(`#fig-dev-bs-${k}`);
      await fig.scrollIntoViewIfNeeded();
      await hydrated(fig.locator('canvas'));
      await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(50);
      const names = ['theta', 'phi', 'Pplus', 'Pminus', 'Sx', 'Sy', 'Sz', 'uncert', 'bound'];
      if (k.startsWith('precess')) names.push('t', 'Pflip');
      if (k === 'mixed') names.push('purity', 'r');
      for (const n of names) expect(Number.isFinite(await num(fig, n)), `${k}:${n}`).toBe(true);
      await expect(fig.locator('.sim-stage')).toHaveCSS('direction', 'ltr');
    }
    expect(errors).toEqual([]);
  });

  test('the θ slider moves the vector: Sz = cos θ, P(+z) = (1 + cos θ)/2; the equator task ticks only from the learner', async ({ page }) => {
    // no steps here: the page's step sets θ = π/2, φ = 0, and the exact state a step produced never ticks a task
    const { fig } = await open(page, 'state');
    expect(await tasks(page)).not.toContain('fig-dev-bs-state:equator');
    await slider(fig, 0).fill('30');
    await expect.poll(() => num(fig, 'Sz')).toBeCloseTo(Math.cos(Math.PI / 6), 3);
    expect(await num(fig, 'Pplus')).toBeCloseTo((1 + Math.cos(Math.PI / 6)) / 2, 3);
    expect(await tasks(page)).not.toContain('fig-dev-bs-state:equator');
    await slider(fig, 0).fill('90');
    await expect.poll(() => num(fig, 'Pplus')).toBeCloseTo(0.5, 3);
    await expect.poll(() => tasks(page)).toContain('fig-dev-bs-state:equator');
  });

  test('a step that lands on the equator does not tick the task', async ({ page }) => {
    const { fig } = await open(page, 'state', true);
    // the step sets θ = π/2, φ = 0: the equator and |+x⟩ at once
    await page.locator('[data-fig="fig-dev-bs-state"]').first().click();
    await expect.poll(() => num(fig, 'Sx')).toBeCloseTo(1, 6);
    expect(await tasks(page)).toEqual([]);
  });

  test('the arrow keys move θ and φ', async ({ page }) => {
    const { fig } = await open(page, 'state');
    const t0 = await num(fig, 'theta');
    await fig.locator('canvas').focus();
    await page.keyboard.press('ArrowDown');
    await expect.poll(() => num(fig, 'theta')).toBeCloseTo(t0 + 5, 0);
    const p0 = await num(fig, 'phi');
    await page.keyboard.press('ArrowRight');
    await expect.poll(() => num(fig, 'phi')).toBeCloseTo(p0 + 5, 0);
  });

  test('Robertson: ΔSx·ΔSy is never below the bound, equal on the xz-plane, and the task ticks from the learner', async ({ page }) => {
    const { fig } = await open(page, 'robertson');
    for (const [th, ph] of [[10, 20], [90, 45], [120, 200], [57, 130], [170, 300]]) {
      await slider(fig, 0).fill(String(th));
      await slider(fig, 1).fill(String(ph));
      await expect.poll(() => num(fig, 'theta')).toBeCloseTo(th, 0);
      expect(await num(fig, 'uncert')).toBeGreaterThanOrEqual(await num(fig, 'bound'));
    }
    expect(await tasks(page)).not.toContain('fig-dev-bs-robertson:robertson-equal');
    await slider(fig, 1).fill('0');
    await slider(fig, 0).fill('60');
    await expect.poll(() => num(fig, 'uncert')).toBeCloseTo(Math.abs(Math.cos(Math.PI / 3)), 3);
    await expect.poll(() => tasks(page)).toContain('fig-dev-bs-robertson:robertson-equal');
  });

  test('the measurement axis changes P(±n̂): along the state it is 1 and 0', async ({ page }) => {
    const { fig } = await open(page, 'axis');
    const th = await num(fig, 'theta');
    const ph = await num(fig, 'phi');
    await slider(fig, 2).fill(String(Math.round(th)));
    await slider(fig, 3).fill(String(Math.round(ph)));
    await expect.poll(() => num(fig, 'Pplus')).toBeGreaterThan(0.999);
  });

  test('precession about +z with ω > 0 goes x → y: Sx = cos t, Sy = sin t', async ({ page }) => {
    const { fig } = await open(page, 'precess-z');
    expect(await num(fig, 'Sx')).toBeCloseTo(1, 6);
    await slider(fig, 4).fill('1.5');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(1.5, 3);
    expect(await num(fig, 'Sx')).toBeCloseTo(Math.cos(1.5), 3);
    expect(await num(fig, 'Sy')).toBeCloseTo(Math.sin(1.5), 3);
    expect(await num(fig, 'Sz')).toBeCloseTo(0, 6);
  });

  test('tilted field: P(−z) = sin²(ωt/2); full-flip ticks at t = π from the learner and not from a step', async ({ page }) => {
    const { fig } = await open(page, 'precess-tilt', true);
    expect(await tasks(page)).not.toContain('fig-dev-bs-precess-tilt:full-flip');
    await slider(fig, 4).fill('1.5');
    await expect.poll(() => num(fig, 'Pflip')).toBeCloseTo(Math.sin(0.75) ** 2, 3);
    expect(await tasks(page)).not.toContain('fig-dev-bs-precess-tilt:full-flip');
    await slider(fig, 4).fill('3.14');
    await expect.poll(() => num(fig, 'Pflip')).toBeGreaterThan(0.99);
    // the flip is reached, but the learner has not touched the field yet (t alone is not the task)
    expect(await tasks(page)).not.toContain('fig-dev-bs-precess-tilt:full-flip');
    await slider(fig, 2).fill('88');
    await expect.poll(() => tasks(page)).toContain('fig-dev-bs-precess-tilt:full-flip');
  });

  test('mixed: purity = (1 + r²)/2, and r = 0 ticks maximally-mixed', async ({ page }) => {
    const { fig } = await open(page, 'mixed');
    expect(await num(fig, 'purity')).toBeCloseTo((1 + 0.36) / 2, 4);
    await slider(fig, 2).fill('0');
    await expect.poll(() => num(fig, 'purity')).toBeCloseTo(0.5, 6);
    await expect.poll(() => tasks(page)).toContain('fig-dev-bs-mixed:maximally-mixed');
  });

  test('dragging the background turns the view without changing the state', async ({ page }) => {
    const { fig } = await open(page, 'state');
    const before = await num(fig, 'Sz');
    const box = (await fig.locator('canvas').boundingBox())!;
    await page.mouse.move(box.x + 12, box.y + box.height * 0.45);
    await page.mouse.down();
    await page.mouse.move(box.x + 80, box.y + box.height * 0.5, { steps: 4 });
    await page.mouse.up();
    expect(await num(fig, 'Sz')).toBeCloseTo(before, 9);
  });

  test('no sideways overflow at 390 px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 800 });
    await open(page, 'precess-tilt');
    const w = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
    expect(w[0]).toBeLessThanOrEqual(w[1]);
  });
});
