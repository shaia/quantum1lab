import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 3.1, the postulates: MeasurementSim in single and sequence modes (fig-3-1a). */

const LESSON = '/lessons/3-1/';
const FIG = 'fig-3-1a';

const ro = (fig: Locator, key: string) => fig.locator(`[data-readout="${key}"]`).first();
/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) => ro(fig, key).locator('[data-num]').first().getAttribute('data-num').then(Number);
const probs = async (fig: Locator, key: string) => ((await ro(fig, key).getAttribute('data-probs')) ?? '').split(',').map(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
const btn = (fig: Locator, label: string) => fig.locator('button', { hasText: label }).first();

/** Bring the figure into view, wait for its island, stop text steps from driving it, and reset it. */
async function ready(page: Page) {
  const f = page.locator(`#${FIG}`);
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס' }).first().click();
  return f;
}

/** Click a text step (it drives the figure) and wait for the figure to show its state. */
async function step(page: Page, id: string) {
  const fig = page.locator(`#${FIG}`);
  await fig.scrollIntoViewIfNeeded();
  await hydrated(fig.locator('canvas').first());
  const s = page.locator(`#${id}`);
  await s.scrollIntoViewIfNeeded();
  await s.click();
  return fig;
}

test.describe('lesson 3.1: the postulates', () => {
  test('the figure draws, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    const c = page.locator(`#${FIG} canvas`).first();
    await c.scrollIntoViewIfNeeded();
    await hydrated(c);
    await expect(page.locator(`#${FIG} .sim-stage`)).toHaveCSS('direction', 'ltr');
    await expect.poll(() => inked(c)).toBeGreaterThan(50);
    expect(errors).toEqual([]);
  });

  test('single: θ = 120° gives Born 1/4, 3/4 for S_z, and converge ticks from the learner’s measurements', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    const b = await probs(fig, 'born');
    expect(b[0]).toBeCloseTo(0.25, 6);
    expect(b[1]).toBeCloseTo(0.75, 6);
    expect((await tasks(page))[`${FIG}:converge`]).toBeFalsy();
    for (let k = 0; k < 3; k++) await btn(fig, '×1000').click();
    await expect.poll(() => num(fig, 'N')).toBe(3000);
    expect(await num(fig, 'dev')).toBeLessThan(0.03);
    await expect.poll(async () => (await tasks(page))[`${FIG}:converge`]).toBeTruthy();
  });

  test('the Born step performs 1000 runs and ticks nothing', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'born');
    await expect.poll(() => num(fig, 'N')).toBe(1000);
    await page.waitForTimeout(400);
    expect((await tasks(page))[`${FIG}:converge`]).toBeFalsy();
  });

  test('repeat step: |+⟩ measured 200 times gives +1 every time, and sharp does not tick from the step', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'repeat');
    await expect.poll(() => num(fig, 'N')).toBe(200);
    const f = await probs(fig, 'freq');
    expect(f[0]).toBe(1);
    expect(f[1]).toBe(0);
    await page.waitForTimeout(400);
    expect((await tasks(page))[`${FIG}:sharp`]).toBeFalsy();
  });

  test('degenerate step: P(1) = 5/9, P(−1) = 4/9; a learner measurement giving 1 ticks degenerate-collapse', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'degenerate');
    await expect.poll(async () => (await probs(fig, 'born'))[0]).toBeCloseTo(5 / 9, 6);
    expect((await probs(fig, 'born'))[1]).toBeCloseTo(4 / 9, 6);
    await freezeSteps(page);
    expect((await tasks(page))[`${FIG}:degenerate-collapse`]).toBeFalsy();
    for (let k = 0; k < 15; k++) await btn(fig, 'מדידה אחת').click();
    await expect.poll(async () => (await tasks(page))[`${FIG}:degenerate-collapse`]).toBeTruthy();
  });

  test('sequence step: z+, x+, z− passes 1/4 (Pchain exact, fracChain near it) and does not tick chain-revival', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'sequence');
    await expect.poll(() => num(fig, 'N')).toBe(2000);
    expect(await num(fig, 'Pchain')).toBeCloseTo(0.25, 6);
    expect(Math.abs((await num(fig, 'fracChain')) - 0.25)).toBeLessThan(0.04);
    await page.waitForTimeout(400);
    expect((await tasks(page))[`${FIG}:chain-revival`]).toBeFalsy();
  });

  test('explore chain: z+, z− passes nothing; the learner inserts x and chain-revival ticks', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await step(page, 'explore-chain');
    await expect.poll(() => num(fig, 'Pchain')).toBeCloseTo(0, 9);
    await freezeSteps(page);
    await fig.locator('button[aria-label="הוספת מנתח x אחרי מנתח 1"]').click();
    await expect.poll(() => num(fig, 'Pchain')).toBeCloseTo(0.25, 6);
    await btn(fig, '×1000').click();
    await expect.poll(() => num(fig, 'N')).toBe(1000);
    expect(await num(fig, 'fracChain')).toBeGreaterThan(0.2);
    await expect.poll(async () => (await tasks(page))[`${FIG}:chain-revival`]).toBeTruthy();
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-3.1-which-observable', 'Q-3.1-born-basic', 'Q-3.1-degenerate-prob', 'Q-3.1-collapse-repeat', 'Q-3.1-sg-chain']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-3-1-"]');
    await expect(examples).toHaveCount(6);
    await expect(examples.first().locator('details').first()).not.toHaveAttribute('open', '');
  });

  test('no sideways scroll at 390 px, with every solution open', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(LESSON);
    await page.evaluate(() => document.querySelectorAll('details').forEach((d) => d.setAttribute('open', '')));
    const { sw, cw } = await page.evaluate(() => ({
      sw: document.documentElement.scrollWidth,
      cw: document.documentElement.clientWidth,
    }));
    expect(sw).toBeLessThanOrEqual(cw);
  });
});
