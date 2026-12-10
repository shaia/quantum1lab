import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 2.1, state vectors and Dirac notation: KetPlane in state mode (fig-2-1a). */

const LESSON = '/lessons/2-1/';
const FIG = 'fig-2-1a';
// |<φ|ψ>| for the figure's initial kets ψ = (0.6, 0.8 e^{iπ/3}), φ = (0.8, 0.6): 12√3/25
const IP0 = (12 * Math.sqrt(3)) / 25;

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
// state-mode sliders: 0-3 ψ (|c₁|, arg c₁, |c₂|, arg c₂), 4-7 φ (|d₁|, arg d₁, |d₂|, arg d₂), 8 α, 9 δ
const slider = (fig: Locator, i: number) => fig.locator('input[type=range]').nth(i);

/** Bring the figure into view, wait for its island, stop text steps from driving it, and reset it. */
async function ready(page: Page) {
  const f = page.locator(`#${FIG}`);
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס' }).click();
  return f;
}

test.describe('lesson 2.1: kets and Dirac notation', () => {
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

  test('initial kets: unit norms and |⟨φ|ψ⟩| = 12√3/25 below the Cauchy–Schwarz bound', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect(await num(fig, 'normPsi')).toBeCloseTo(1, 6);
    expect(await num(fig, 'normPhi')).toBeCloseTo(1, 6);
    expect(await num(fig, 'ipRe')).toBeCloseTo(0.72, 6);
    expect(await num(fig, 'ipIm')).toBeCloseTo((6 * Math.sqrt(3)) / 25, 6);
    expect(await num(fig, 'ipAbs')).toBeCloseTo(IP0, 6);
    expect(await num(fig, 'csBound')).toBeCloseTo(1, 6);
  });

  test('global phase leaves |⟨φ|ψ⟩| unchanged and ticks phase-invariant; δ = 120° then makes the kets orthogonal (example 6)', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect((await tasks(page))[`${FIG}:phase-invariant`]).toBeFalsy();
    await slider(fig, 8).fill('120');
    await expect.poll(() => num(fig, 'globalPhase')).toBeCloseTo(120, 6);
    expect(await num(fig, 'ipAbs')).toBeCloseTo(IP0, 6);
    await expect.poll(async () => (await tasks(page))[`${FIG}:phase-invariant`]).toBeTruthy();
    await slider(fig, 9).fill('120');
    await expect.poll(() => num(fig, 'ipAbs')).toBeLessThan(1e-6);
    await expect.poll(async () => (await tasks(page))[`${FIG}:orthogonal`]).toBeTruthy();
  });

  test('arg d₂ = −120° makes ⟨φ|ψ⟩ vanish (definition 2.1.6) and ticks orthogonal', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect((await tasks(page))[`${FIG}:orthogonal`]).toBeFalsy();
    await slider(fig, 7).fill('-120');
    await expect.poll(() => num(fig, 'ipAbs')).toBeLessThan(1e-6);
    await expect.poll(async () => (await tasks(page))[`${FIG}:orthogonal`]).toBeTruthy();
  });

  test('making φ a copy of ψ reaches the Cauchy–Schwarz bound and ticks cs-equality', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page);
    expect((await tasks(page))[`${FIG}:cs-equality`]).toBeFalsy();
    await slider(fig, 4).fill('0.6');
    await slider(fig, 6).fill('0.8');
    await slider(fig, 7).fill('60');
    await expect.poll(async () => (await num(fig, 'ipAbs')) / (await num(fig, 'csBound'))).toBeGreaterThan(0.999);
    await expect.poll(async () => (await tasks(page))[`${FIG}:cs-equality`]).toBeTruthy();
  });

  test('text steps set the figure (global phase 90°, then an orthogonal pair) and never tick a task', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator(`#${FIG}`);
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    const phases = page.locator('#phases');
    await phases.scrollIntoViewIfNeeded();
    await phases.click();
    await expect.poll(() => num(fig, 'globalPhase')).toBeCloseTo(90, 4);
    expect(await num(fig, 'ipAbs')).toBeCloseTo(1, 5);
    expect(await num(fig, 'ipRe')).toBeCloseTo(0, 5);
    expect(await num(fig, 'ipIm')).toBeCloseTo(1, 5);
    const orth = page.locator('#orthogonality');
    await orth.scrollIntoViewIfNeeded();
    await orth.click();
    await expect.poll(() => num(fig, 'ipAbs')).toBeLessThan(1e-6);
    await page.waitForTimeout(400);
    const t = await tasks(page);
    for (const id of ['phase-invariant', 'orthogonal', 'cs-equality']) expect(t[`${FIG}:${id}`]).toBeFalsy();
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-2.1-bra-row', 'Q-2.1-inner-product', 'Q-2.1-normalise-numeric', 'Q-2.1-same-state', 'Q-2.1-orthogonal-pairs']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-2-1-"]');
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
