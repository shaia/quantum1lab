import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 2.3, linear operators: Matrix2 in action mode (fig-2-3a: matrix, adjoint, commutator; fig-2-3b: the families). */

const LESSON = '/lessons/2-3/';

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
/** A badge (herm, unit, proj) is lit. */
const on = async (fig: Locator, key: string) => (await fig.locator(`[data-readout="${key}"]`).getAttribute('data-on')) === '1';
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
/** Action-mode sliders in order: θ, φ, then (modulus, phase) of A11, A12, A21, A22. */
const slider = (fig: Locator, i: number) => fig.locator('input[type=range]').nth(i);
const chip = (fig: Locator, name: string) => fig.getByRole('button', { name, exact: true });

/** Bring a figure into view, wait for its island, stop text steps from driving it, and reset it. */
async function ready(page: Page, fig: string) {
  const f = page.locator(`#${fig}`);
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס' }).click();
  return f;
}

/** Click a text step and wait for its figure to react. */
async function step(page: Page, id: string) {
  const s = page.locator(`#${id}`);
  await s.scrollIntoViewIfNeeded();
  await s.click();
}

test.describe('lesson 2.3: linear operators', () => {
  test('both figures draw, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    for (const id of ['fig-2-3a', 'fig-2-3b']) {
      const c = page.locator(`#${id} canvas`).first();
      await c.scrollIntoViewIfNeeded();
      await hydrated(c);
      await expect(page.locator(`#${id} .sim-stage`)).toHaveCSS('direction', 'ltr');
      await expect.poll(() => inked(c), { message: id }).toBeGreaterThan(50);
    }
    expect(errors).toEqual([]);
  });

  test('the running operator: |1⟩ goes to the first column, and make-hermitian ticks when the learner fixes A₁₂', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-2-3a');
    // A = [[1, -i], [1, 2]], input |1⟩: output (1, 1), norm √2; not Hermitian, not unitary
    expect(await num(fig, 'normIn')).toBeCloseTo(1, 9);
    expect(await num(fig, 'normOut')).toBeCloseTo(Math.SQRT2, 6);
    expect(await num(fig, 'tr')).toBeCloseTo(3, 9);
    expect(await on(fig, 'herm')).toBe(false);
    expect(await on(fig, 'unit')).toBe(false);
    expect((await tasks(page))['fig-2-3a:make-hermitian']).toBeFalsy();
    // the phase of A12 from 270° to 0°: A12 = 1 = A21*, so A = [[1, 1], [1, 2]] is Hermitian
    await slider(fig, 5).fill('0');
    await expect.poll(() => on(fig, 'herm')).toBe(true);
    await expect.poll(async () => (await tasks(page))['fig-2-3a:make-hermitian']).toBeTruthy();
  });

  test('the action step: (|1⟩ + |2⟩)/√2 goes to (1 − i, 3)/√2, of norm √5.5', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-2-3a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await step(page, 'action');
    await expect.poll(() => num(fig, 'normOut')).toBeCloseTo(Math.sqrt(5.5), 6);
  });

  test('the commutator steps: P₁K|2⟩ = i|1⟩, K P₁|2⟩ = 0, and [P₁, K] is not Hermitian; no step ticks a task', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-2-3a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await step(page, 'commutator');
    await expect.poll(() => num(fig, 'normOut')).toBeCloseTo(1, 6);
    await step(page, 'commutator-order');
    await expect.poll(() => num(fig, 'normOut')).toBeCloseTo(0, 9);
    await step(page, 'commutator-identities');
    await expect.poll(() => num(fig, 'tr')).toBeCloseTo(0, 9);
    expect(await on(fig, 'herm')).toBe(false);
    await expect(fig.locator('[data-readout="herm"] [data-fail]')).toContainText('A₁₂');
    await step(page, 'families');
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-2-3a:make-hermitian']).toBeFalsy();
  });

  test('the families: H is Hermitian and unitary, the projector chip is a projector', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-2-3b');
    expect([await on(fig, 'herm'), await on(fig, 'unit'), await on(fig, 'proj')]).toEqual([true, true, false]);
    expect(await num(fig, 'normOut')).toBeCloseTo(1, 9);
    await slider(fig, 0).fill('70');
    await expect.poll(() => num(fig, 'normOut')).toBeCloseTo(1, 9);
    await chip(fig, 'היטל').click();
    await expect.poll(() => on(fig, 'proj')).toBe(true);
    expect(await on(fig, 'unit')).toBe(false);
  });

  test('the counterexample steps: M stretches by √2, diag(2, ½) has det 1 and is not unitary, the projector kills |1⟩ − |2⟩', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-2-3b');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await step(page, 'hermitian-real');
    await expect.poll(() => num(fig, 'normOut')).toBeCloseTo(Math.SQRT2, 6);
    expect(await on(fig, 'herm')).toBe(false);
    await step(page, 'unitary-props');
    await expect.poll(() => num(fig, 'normOut')).toBeCloseTo(2, 6);
    expect(await num(fig, 'det')).toBeCloseTo(1, 9);
    expect(await on(fig, 'unit')).toBe(false);
    await step(page, 'projector-props');
    await expect.poll(() => num(fig, 'normOut')).toBeCloseTo(0, 9);
    expect(await on(fig, 'proj')).toBe(true);
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-2.3-columns-meaning', 'Q-2.3-adjoint-matrix', 'Q-2.3-commutator-element', 'Q-2.3-hermitian-which', 'Q-2.3-projector-constant']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-2-3-"]');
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
