import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** KetPlane on the test-only page /dev/fig-ketplane/ (ids fig-dev-kp-<key>). */

const KEYS = ['state', 'parallel', 'basis'];

const open = async (page: Page, id: string, steps = false) => {
  const errors: string[] = [];
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto(steps ? '/dev/fig-ketplane/?steps' : '/dev/fig-ketplane/');
  if (!steps) await freezeSteps(page);
  const fig = page.locator(`#fig-dev-kp-${id}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas'));
  if (steps) await page.waitForTimeout(400);
  return { fig, errors };
};

const ro = (fig: Locator, name: string) => fig.locator(`[data-readout="${name}"]`);
const num = async (fig: Locator, name: string) => Number(await ro(fig, name).locator('[data-num]').first().getAttribute('data-num'));
const tasks = async (page: Page) => Object.keys((await progress(page))?.tasks ?? {});
const slider = (fig: Locator, i: number) => fig.locator('input[type=range]').nth(i);

// state mode sliders: 0-3 ψ (|c1|, arg c1, |c2|, arg c2), 4-7 φ (same), 8 α, 9 δ.  basis mode: 0-3 ψ, 4 β, 5 γ.

test.describe('KetPlane', () => {
  test('every figure draws with no console errors and every read-out carries a number', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    page.on('pageerror', (e) => errors.push(String(e)));
    await page.goto('/dev/fig-ketplane/');
    for (const k of KEYS) {
      const fig = page.locator(`#fig-dev-kp-${k}`);
      await fig.scrollIntoViewIfNeeded();
      await hydrated(fig.locator('canvas'));
      await expect.poll(() => inked(fig.locator('canvas'))).toBeGreaterThan(50);
      const names = k === 'basis' ? ['c1', 'c2', 'c1p', 'c2p', 'sumSq', 'orthoCheck'] : ['normPsi', 'normPhi', 'ipRe', 'ipIm', 'ipAbs', 'csBound', 'globalPhase', 'relPhase'];
      for (const n of names) expect(Number.isFinite(await num(fig, n)), `${k}:${n}`).toBe(true);
      await expect(fig.locator('.sim-stage')).toHaveCSS('direction', 'ltr');
    }
    expect(errors).toEqual([]);
  });

  test('a dial slider changes the read-outs: |c₂| = 0 leaves ‖ψ‖ = |c₁|', async ({ page }) => {
    const { fig } = await open(page, 'state');
    await slider(fig, 2).fill('0');
    await expect.poll(() => num(fig, 'normPsi')).toBeCloseTo(0.6, 2);
  });

  test('the global phase leaves |⟨φ|ψ⟩| unchanged, the relative phase does not; phase-invariant ticks only from the learner', async ({ page }) => {
    const { fig } = await open(page, 'state');
    const before = await num(fig, 'ipAbs');
    expect(await tasks(page)).not.toContain('fig-dev-kp-state:phase-invariant');
    await slider(fig, 8).fill('120');
    await expect.poll(() => num(fig, 'globalPhase')).toBeCloseTo(120, 0);
    expect(await num(fig, 'ipAbs')).toBeCloseTo(before, 6);
    await expect.poll(() => tasks(page)).toContain('fig-dev-kp-state:phase-invariant');
    await slider(fig, 9).fill('90');
    await expect.poll(async () => Math.abs((await num(fig, 'ipAbs')) - before)).toBeGreaterThan(0.05);
  });

  test('orthogonal ticks from the learner: ψ along |1⟩ and φ along |2⟩', async ({ page }) => {
    const { fig } = await open(page, 'state');
    expect(await tasks(page)).not.toContain('fig-dev-kp-state:orthogonal');
    await slider(fig, 2).fill('0');
    await slider(fig, 4).fill('0');
    await expect.poll(() => num(fig, 'ipAbs')).toBeLessThan(0.01);
    await expect.poll(() => tasks(page)).toContain('fig-dev-kp-state:orthogonal');
  });

  test('Cauchy–Schwarz: |⟨φ|ψ⟩| ≤ ‖φ‖‖ψ‖, equal for parallel kets, and cs-equality ticks from the learner', async ({ page }) => {
    const { fig } = await open(page, 'parallel');
    expect(await num(fig, 'ipAbs')).toBeLessThan(await num(fig, 'csBound'));
    expect(await tasks(page)).not.toContain('fig-dev-kp-parallel:cs-equality');
    await slider(fig, 6).fill('0.4');
    await slider(fig, 7).fill('90');
    await expect.poll(async () => (await num(fig, 'ipAbs')) / (await num(fig, 'csBound'))).toBeGreaterThan(0.99);
    await expect.poll(() => tasks(page)).toContain('fig-dev-kp-parallel:cs-equality');
  });

  test('a step that makes the kets parallel does not tick the task', async ({ page }) => {
    const { fig } = await open(page, 'parallel', true);
    await page.locator('[data-fig="fig-dev-kp-parallel"]').first().click();
    await expect.poll(async () => (await num(fig, 'ipAbs')) / (await num(fig, 'csBound'))).toBeGreaterThan(0.999);
    expect(await tasks(page)).toEqual([]);
  });

  test('the arrow keys turn the selected dial: phase +5° per → on ψ₁', async ({ page }) => {
    const { fig } = await open(page, 'state');
    await fig.locator('canvas').focus();
    const before = await num(fig, 'ipIm');
    await page.keyboard.press('ArrowRight');
    await expect.poll(() => num(fig, 'ipIm')).not.toBeCloseTo(before, 4);
  });

  test('normalise gives both kets unit length', async ({ page }) => {
    const { fig } = await open(page, 'state');
    await slider(fig, 0).fill('0.3');
    await fig.getByRole('button', { name: 'נרמול' }).click();
    await expect.poll(() => num(fig, 'normPsi')).toBeCloseTo(1, 3);
    expect(await num(fig, 'normPhi')).toBeCloseTo(1, 3);
  });

  test('basis: Σ|c|² is the same in both bases for every β, γ, and the primed basis is orthonormal', async ({ page }) => {
    const { fig } = await open(page, 'basis');
    for (const [b, g] of [[10, 0], [45, 60], [80, -120]]) {
      await slider(fig, 4).fill(String(b));
      await slider(fig, 5).fill(String(g));
      await expect.poll(() => num(fig, 'beta')).toBeCloseTo(b, 0);
      const sum = await num(fig, 'sumSq');
      expect(Number(await ro(fig, 'sumSq').getAttribute('data-primed'))).toBeCloseTo(sum, 9);
      expect(await num(fig, 'orthoCheck')).toBeLessThan(1e-9);
    }
  });

  test('basis-zero ticks from the learner at β = 45°, γ = 60° and not from the initial props', async ({ page }) => {
    const { fig } = await open(page, 'basis');
    expect(await tasks(page)).not.toContain('fig-dev-kp-basis:basis-zero');
    await slider(fig, 4).fill('45');
    await slider(fig, 5).fill('60');
    await expect.poll(() => num(fig, 'c2p')).toBeLessThan(0.02);
    await expect.poll(() => tasks(page)).toContain('fig-dev-kp-basis:basis-zero');
  });

  test('no sideways overflow at 390 px', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 800 });
    await open(page, 'basis');
    const w = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
    expect(w[0]).toBeLessThanOrEqual(w[1]);
  });
});
