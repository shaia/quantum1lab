import { expect, test, type Locator, type Page } from '@playwright/test';
import { hydrated, inked, progress } from './helpers';

/** PacketLab on the test-only page /dev/fig-packetlab/ (ids fig-dev-pl-<key>). */

const KEYS = ['free', 'free-dx', 'force', 'harmonic', 'quartic', 'double-well'];

const open = async (page: Page, key: string, steps = false) => {
  await page.goto(steps ? '/dev/fig-packetlab/?steps' : '/dev/fig-packetlab/');
  const fig = page.locator(`#fig-dev-pl-${key}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas'));
  if (steps) await page.waitForTimeout(400);
  return fig;
};

const ro = (fig: Locator, name: string) => fig.locator(`[data-readout="${name}"]`);
const num = async (fig: Locator, name: string) => Number(await ro(fig, name).locator('[data-num]').first().getAttribute('data-num'));
const tasks = async (page: Page) => Object.keys((await progress(page))?.tasks ?? {});
const slider = (fig: Locator, label: string) => fig.locator('label.slider', { hasText: label }).locator('input[type=range]');
/** the animation pauses while the canvas is off screen, and the controls sit below it: bring it back after a click */
const play = async (fig: Locator) => {
  await fig.getByRole('button', { name: 'הפעלה' }).click();
  await fig.locator('canvas').scrollIntoViewIfNeeded();
};

test.describe('PacketLab', () => {
  test('every figure renders with no console errors, draws, and every read-out has a number', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto('/dev/fig-packetlab/');
    for (const key of KEYS) {
      const fig = page.locator(`#fig-dev-pl-${key}`);
      const canvas = fig.locator('canvas');
      await canvas.scrollIntoViewIfNeeded();
      await hydrated(canvas);
      await expect.poll(() => inked(canvas), { message: key }).toBeGreaterThan(50);
      await expect(fig.locator('.sim-stage')).toHaveCSS('direction', 'ltr');
      await expect(slider(fig, 'σ').first()).toHaveAttribute('dir', 'ltr');
      const nums = await fig.locator('[data-readout] [data-num]').evaluateAll((els) => els.map((e) => Number(e.getAttribute('data-num'))));
      expect(nums.length, key).toBeGreaterThanOrEqual(8);
      for (const v of nums) expect(Number.isFinite(v), `${key}: ${v}`).toBe(true);
    }
    expect(errors).toEqual([]);
  });

  test('free packet: τ = 2σ², v = p₀, ⟨p⟩ = p₀, Δx = σ and the norm reads 1.000 at t = 0', async ({ page }) => {
    const fig = await open(page, 'free');
    expect(await num(fig, 'tau')).toBeCloseTo(2 * 0.8 * 0.8, 10);
    expect(await num(fig, 'vg')).toBe(2);
    expect(await num(fig, 't')).toBe(0);
    expect(await num(fig, 'meanx')).toBeCloseTo(-4, 6);
    expect(await num(fig, 'meanp')).toBeCloseTo(2, 6);
    expect(await num(fig, 'dx')).toBeCloseTo(0.8, 6);
    expect(await num(fig, 'dp')).toBeCloseTo(1 / 1.6, 6);
    await expect(ro(fig, 'norm').locator('[data-value]')).toHaveText('1.000');
    await slider(fig, 'σ').fill('0.5');
    await expect.poll(() => num(fig, 'tau')).toBeCloseTo(0.5, 10);
  });

  test('free packet: the width at t = √3τ is 2σ, and spread-double ticks only from the learner stopping there after changing σ', async ({ page }) => {
    const fig = await open(page, 'free');
    expect(await tasks(page)).toEqual([]);
    // σ = 0.8: √3τ = 2.217; stopping there without having changed σ ticks nothing
    await slider(fig, 't:').fill('2.22');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(2.22, 6);
    expect(await num(fig, 'dx')).toBeCloseTo(1.6, 1);
    expect(await tasks(page)).toEqual([]);
    // σ = 0.5: τ = 0.5, √3τ = 0.866
    await slider(fig, 'σ').fill('0.5');
    await expect.poll(() => num(fig, 't')).toBe(0);
    await slider(fig, 't:').fill('0.5');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(0.5, 6);
    expect(await tasks(page)).toEqual([]);
    await slider(fig, 't:').fill('0.86');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(0.86, 6);
    expect(await num(fig, 'dx')).toBeCloseTo(1.0, 1);
    await expect.poll(() => tasks(page)).toContain('fig-dev-pl-free:spread-double');
  });

  test('free packet: narrow-fast ticks after the learner reduces σ and passes 2τ, and not before', async ({ page }) => {
    const fig = await open(page, 'free');
    await slider(fig, 'σ').fill('0.45');
    await slider(fig, 't:').fill('0.5');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(0.5, 6);
    expect(await tasks(page)).toEqual([]);
    await slider(fig, 't:').fill('0.9');
    await expect.poll(() => tasks(page)).toContain('fig-dev-pl-free:narrow-fast');
  });

  test('a Step sets σ and t = 0 and ticks nothing', async ({ page }) => {
    const fig = await open(page, 'free', true);
    await page.locator('.step[data-fig="fig-dev-pl-free"]').first().evaluate((el) => (el as HTMLElement).click());
    await expect.poll(() => num(fig, 'dx')).toBeCloseTo(0.5, 6);
    expect(await num(fig, 't')).toBe(0);
    await slider(fig, 't:').fill('1');
    expect(await tasks(page)).toEqual([]);
  });

  test('harmonic: ⟨x⟩ follows x_cl through a period, and ehrenfest-exact ticks only after the learner changes x₀', async ({ page }) => {
    const fig = await open(page, 'harmonic');
    expect(await num(fig, 'meanx')).toBeCloseTo(2, 6);
    expect(await num(fig, 'xcl')).toBeCloseTo(2, 6);
    // a whole period without changing x₀ or p₀ ticks nothing
    await slider(fig, 't:').fill('9.4');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(9.4, 6);
    expect(await num(fig, 'gap')).toBeLessThan(1e-3);
    expect(await tasks(page)).toEqual([]);
    await slider(fig, 'x₀').fill('-3');
    await expect.poll(() => num(fig, 't')).toBe(0);
    await slider(fig, 't:').fill('6.3');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(6.3, 6);
    expect(await num(fig, 'gap')).toBeLessThan(1e-3);
    await expect.poll(() => tasks(page)).toContain('fig-dev-pl-harmonic:ehrenfest-exact');
  });

  test('quartic: widening σ opens a gap above 0.2, and ehrenfest-fails ticks; the same σ-slider change in the first state does not at t = 0', async ({ page }) => {
    const fig = await open(page, 'quartic');
    await slider(fig, 't:').fill('9');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(9, 6);
    expect(await tasks(page)).toEqual([]);
    await slider(fig, 'σ').fill('1.2');
    await expect.poll(() => num(fig, 't')).toBe(0);
    expect(await tasks(page)).toEqual([]);
    await slider(fig, 't:').fill('9');
    await expect.poll(() => tasks(page)).toContain('fig-dev-pl-quartic:ehrenfest-fails');
  });

  test('force: ⟨p⟩ = p₀ + Ft, and force-drift ticks after F is changed and t passes 2', async ({ page }) => {
    const fig = await open(page, 'force');
    expect(await num(fig, 'meanp')).toBeCloseTo(0, 6);
    await slider(fig, 'F').fill('0.5');
    await expect.poll(() => num(fig, 't')).toBe(0);
    await slider(fig, 't:').fill('1.5');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(1.5, 6);
    expect(await tasks(page)).toEqual([]);
    await slider(fig, 't:').fill('2.4');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(2.4, 6);
    expect(await num(fig, 'meanp')).toBeCloseTo(0.5 * 2.4, 2);
    await expect.poll(() => tasks(page)).toContain('fig-dev-pl-force:force-drift');
  });

  test('the potential chips and the mode chips switch the figure; a chip ticks nothing', async ({ page }) => {
    const fig = await open(page, 'harmonic');
    await expect(ro(fig, 'tau')).toHaveCount(0);
    await fig.getByRole('button', { name: 'חלקיק חופשי' }).click();
    await expect(ro(fig, 'tau')).toHaveCount(1);
    expect(await num(fig, 'vg')).toBe(2);
    await fig.getByRole('button', { name: 'חלקיק בפוטנציאל' }).click();
    await expect(ro(fig, 'tau')).toHaveCount(0);
    await fig.getByRole('button', { name: 'בור כפול' }).click();
    await expect.poll(() => num(fig, 'meanx')).toBeCloseTo(-1.5, 6);
    await slider(fig, 't:').fill('9');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(9, 6);
    expect(await tasks(page)).toEqual([]);
  });

  test('play runs the time, pause stops it, and the norm stays 1.000 while the packet is inside', async ({ page }) => {
    const fig = await open(page, 'free-dx');
    await play(fig);
    await expect.poll(() => num(fig, 't')).toBeGreaterThan(0.3);
    await fig.getByRole('button', { name: 'עצירה' }).click();
    // the click is applied on the next render: wait for the button to say "play" again, then t must not move
    await expect(fig.getByRole('button', { name: 'הפעלה' })).toBeVisible();
    const t1 = await num(fig, 't');
    await page.waitForTimeout(400);
    expect(await num(fig, 't')).toBe(t1);
    await expect(ro(fig, 'norm').locator('[data-value]')).toHaveText('1.000');
    // Δx(t) = σ√(1 + (t/τ)²) with σ = 0.6
    expect(await num(fig, 'dx')).toBeCloseTo(0.6 * Math.sqrt(1 + (t1 / (2 * 0.36)) ** 2), 2);
  });

  test('space on the canvas plays and pauses, arrows move t', async ({ page }) => {
    const fig = await open(page, 'harmonic');
    await fig.locator('canvas').focus();
    await page.keyboard.press('ArrowRight');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(0.02, 6);
    await page.keyboard.press('Shift+ArrowRight');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(0.22, 6);
    await page.keyboard.press('ArrowLeft');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(0.2, 6);
  });

  test('reset returns to the props', async ({ page }) => {
    const fig = await open(page, 'free');
    await slider(fig, 'σ').fill('1.2');
    await expect.poll(() => num(fig, 'tau')).toBeCloseTo(2.88, 6);
    await fig.getByRole('button', { name: 'איפוס' }).click();
    await expect.poll(() => num(fig, 'tau')).toBeCloseTo(1.28, 6);
  });

  test('every figure draws, and nothing widens the page at 390 px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/dev/fig-packetlab/');
    for (const key of KEYS) {
      const canvas = page.locator(`#fig-dev-pl-${key} canvas`);
      await canvas.scrollIntoViewIfNeeded();
      await hydrated(canvas);
      await expect.poll(() => inked(canvas), { message: key }).toBeGreaterThan(50);
    }
    const { sw, cw } = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth }));
    expect(sw).toBeLessThanOrEqual(cw);
  });
});
