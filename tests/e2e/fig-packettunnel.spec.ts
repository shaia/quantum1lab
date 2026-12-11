import { expect, test, type Locator, type Page } from '@playwright/test';
import { hydrated, inked, progress } from './helpers';

/** PacketTunnel on the test-only page /dev/fig-packettunnel/ (ids fig-dev-pt-<key>). */

const KEYS = ['tunnel', 'thick', 'above', 're'];

const open = async (page: Page, key: string, steps = false) => {
  await page.goto(steps ? '/dev/fig-packettunnel/?steps' : '/dev/fig-packettunnel/');
  const fig = page.locator(`#fig-dev-pt-${key}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas'));
  if (steps) await page.waitForTimeout(400);
  return fig;
};

const ro = (fig: Locator, name: string) => fig.locator(`[data-readout="${name}"]`);
const num = async (fig: Locator, name: string) => Number(await ro(fig, name).locator('[data-num]').first().getAttribute('data-num'));
const tasks = async (page: Page) => Object.keys((await progress(page))?.tasks ?? {});
const slider = (fig: Locator, label: string) => fig.locator('label.slider', { hasText: label }).locator('input[type=range]');
const play = async (fig: Locator) => {
  await fig.getByRole('button', { name: 'הפעלה' }).click();
  await fig.locator('canvas').scrollIntoViewIfNeeded();
};

test.describe('PacketTunnel', () => {
  test('every figure renders with no console errors, draws, and every read-out has a finite number', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto('/dev/fig-packettunnel/');
    for (const key of KEYS) {
      const fig = page.locator(`#fig-dev-pt-${key}`);
      const canvas = fig.locator('canvas');
      await canvas.scrollIntoViewIfNeeded();
      await hydrated(canvas);
      await expect.poll(() => inked(canvas), { message: key }).toBeGreaterThan(50);
      await expect(fig.locator('.sim-stage')).toHaveCSS('direction', 'ltr');
      await expect(slider(fig, 'V₀').first()).toHaveAttribute('dir', 'ltr');
      const nums = await fig.locator('[data-readout] [data-num]').evaluateAll((els) => els.map((e) => Number(e.getAttribute('data-num'))));
      expect(nums.length, key).toBe(8);
      for (const v of nums) expect(Number.isFinite(v), `${key}: ${v}`).toBe(true);
    }
    expect(errors).toEqual([]);
  });

  test('default state starts at t = 0 with ⟨H⟩ < V₀, P_left ≈ 1, P_right ≈ 0, norm = 1.000', async ({ page }) => {
    const fig = await open(page, 'tunnel');
    expect(await num(fig, 't')).toBe(0);
    expect(await num(fig, 'E')).toBeLessThan(3.0);
    expect(await num(fig, 'Eratio')).toBeLessThan(1.0);
    expect(await num(fig, 'Pleft')).toBeGreaterThan(0.99);
    expect(await num(fig, 'Pright')).toBeLessThan(0.001);
    expect(await num(fig, 'Tmono')).toBeGreaterThan(0.1);
    await expect(ro(fig, 'norm').locator('[data-value]')).toHaveText('1.000');
  });

  test('tunnel-through ticks only after learner changes a/V0/p0 and scrubs past collision, not from scrubbing alone', async ({ page }) => {
    const fig = await open(page, 'tunnel');
    expect(await tasks(page)).toEqual([]);
    // Scrubbing t past collision without changing a/V0/p0 ticks nothing
    await slider(fig, 't:').fill('5');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(5.0, 5);
    expect(await num(fig, 'Pright')).toBeGreaterThan(0.05);
    expect(await tasks(page)).toEqual([]);

    // Changing a resets t to 0, then scrubbing past tCollide ticks tunnel-through
    await slider(fig, 'a:').fill('0.8');
    await expect.poll(() => num(fig, 't')).toBe(0);
    await slider(fig, 't:').fill('5');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(5.0, 5);
    await expect.poll(() => tasks(page)).toContain('fig-dev-pt-tunnel:tunnel-through');
  });

  test('suppress-tunnel ticks after increasing a or V₀ so P_right < 0.005 past collision', async ({ page }) => {
    const fig = await open(page, 'tunnel');
    await slider(fig, 'V₀:').fill('7');
    await expect.poll(() => num(fig, 't')).toBe(0);
    await slider(fig, 'a:').fill('2.2');
    await expect.poll(() => num(fig, 't')).toBe(0);
    await slider(fig, 't:').fill('5.6');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(5.6, 5);
    expect(await num(fig, 'Pright')).toBeLessThan(0.005);
    await expect.poll(() => tasks(page)).toContain('fig-dev-pt-tunnel:suppress-tunnel');
  });

  test('above-barrier-reflect ticks after raising p₀ so ⟨H⟩ > V₀ and scrubbing past collision', async ({ page }) => {
    const fig = await open(page, 'tunnel');
    await slider(fig, 'p₀:').fill('2.6');
    await expect.poll(() => num(fig, 't')).toBe(0);
    expect(await num(fig, 'Eratio')).toBeGreaterThan(1.0);
    await slider(fig, 't:').fill('4.2');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(4.2, 5);
    expect(await num(fig, 'Pleft')).toBeGreaterThan(0.02);
    await expect.poll(() => tasks(page)).toContain('fig-dev-pt-tunnel:above-barrier-reflect');
  });

  test('a Step sets parameters and time and ticks nothing', async ({ page }) => {
    const fig = await open(page, 'tunnel', true);
    await page.locator('.step[data-fig="fig-dev-pt-tunnel"]').first().evaluate((el) => (el as HTMLElement).click());
    await expect.poll(() => num(fig, 't')).toBeCloseTo(4.8, 5);
    expect(await num(fig, 'Pright')).toBeGreaterThan(0.05);
    expect(await tasks(page)).toEqual([]);
  });

  test('play runs the time and pause stops it cleanly', async ({ page }) => {
    const fig = await open(page, 'tunnel');
    await play(fig);
    await expect.poll(() => num(fig, 't')).toBeGreaterThan(0.2);
    await fig.getByRole('button', { name: 'עצירה' }).click();
    await expect(fig.getByRole('button', { name: 'הפעלה' })).toBeVisible();
    const t1 = await num(fig, 't');
    await page.waitForTimeout(350);
    expect(await num(fig, 't')).toBe(t1);
  });

  test('keyboard arrows move t and reset returns to initial props', async ({ page }) => {
    const fig = await open(page, 'tunnel');
    await fig.locator('canvas').focus();
    await page.keyboard.press('ArrowRight');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(0.02, 6);
    await page.keyboard.press('Shift+ArrowRight');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(0.22, 6);
    await slider(fig, 'V₀:').fill('5');
    await expect.poll(() => num(fig, 'Eratio')).toBeLessThan(0.5);
    await fig.getByRole('button', { name: 'איפוס' }).click();
    await expect.poll(() => num(fig, 'Eratio')).toBeGreaterThan(0.6);
    expect(await num(fig, 't')).toBe(0);
  });

  test('every figure draws and nothing widens the page at 390 px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/dev/fig-packettunnel/');
    for (const key of KEYS) {
      const canvas = page.locator(`#fig-dev-pt-${key} canvas`);
      await canvas.scrollIntoViewIfNeeded();
      await hydrated(canvas);
      await expect.poll(() => inked(canvas), { message: key }).toBeGreaterThan(50);
    }
    const { sw, cw } = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth }));
    expect(sw).toBeLessThanOrEqual(cw);
  });
});
