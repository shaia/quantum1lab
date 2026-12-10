import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 2.4, eigenvalues and the spectral theorem: Matrix2 in eigen mode (fig-2-4a, fig-2-4b). */

const LESSON = '/lessons/2-4/';

const ro = (fig: Locator, key: string) => fig.locator(`[data-readout="${key}"]`);
/** The raw number behind a read-out ([data-num]; for a complex value the real part). */
const num = (fig: Locator, key: string) => ro(fig, key).locator('[data-num]').first().getAttribute('data-num').then(Number);
/** The imaginary part of a complex read-out. */
const im = (fig: Locator, key: string) => ro(fig, key).getAttribute('data-im').then(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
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

/** Click a text step and wait for the figure to take its state. */
async function step(page: Page, id: string) {
  const s = page.locator(`#${id}`);
  await s.scrollIntoViewIfNeeded();
  await s.click();
}

test.describe('lesson 2.4: eigenvalues and the spectral theorem', () => {
  test('both figures draw, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    for (const id of ['fig-2-4a', 'fig-2-4b']) {
      const c = page.locator(`#${id} canvas`).first();
      await c.scrollIntoViewIfNeeded();
      await hydrated(c);
      await expect(page.locator(`#${id} .sim-stage`)).toHaveCSS('direction', 'ltr');
      await expect.poll(() => inked(c), { message: id }).toBeGreaterThan(50);
    }
    expect(errors).toEqual([]);
  });

  test('the starting matrix is the rotation: complex eigenvalues e^{±iπ/3}', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-2-4a');
    expect(await num(fig, 'lam1')).toBeCloseTo(0.5, 6);
    expect(Math.abs(await im(fig, 'lam1'))).toBeCloseTo(Math.sin(Math.PI / 3), 6);
  });

  test('the step of definition 2.4.1 loads A = [[1, 1+i], [1-i, 0]]: eigenvalues -1 and 2, orthogonal eigenvectors', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-2-4a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await step(page, 'def-eigen');
    await expect.poll(() => num(fig, 'lam1')).toBeCloseTo(-1, 6);
    expect(await num(fig, 'lam2')).toBeCloseTo(2, 6);
    expect(await num(fig, 'overlap')).toBeCloseTo(0, 9);
    expect(await num(fig, 'trSum')).toBeCloseTo(1, 6);
    expect(await num(fig, 'detProd')).toBeCloseTo(-2, 6);
  });

  test('the counterexample step: N = [[1,1],[0,2]] has real eigenvalues and |<v1|v2>| = 1/√2', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-2-4a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await step(page, 'real-orthogonal');
    await expect.poll(() => num(fig, 'overlap')).toBeCloseTo(Math.SQRT1_2, 6);
    expect(await num(fig, 'lam1')).toBeCloseTo(1, 6);
    expect(await im(fig, 'lam1')).toBeCloseTo(0, 9);
  });

  test('real-eigen ticks when the learner builds eigenvalues 1 and 3, never from a step', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-2-4a');
    expect((await tasks(page))['fig-2-4a:real-eigen']).toBeFalsy();
    await chip(fig, 'הרמיטית חופשית').click();
    // sliders of custom-hermitian in the eigen mode: a, bx, by, bz, then θ of exp(iθA)
    await slider(fig, 0).fill('2');
    await slider(fig, 1).fill('1');
    await slider(fig, 2).fill('0');
    await slider(fig, 3).fill('0');
    await expect.poll(() => num(fig, 'lam1')).toBeCloseTo(1, 6);
    expect(await num(fig, 'lam2')).toBeCloseTo(3, 6);
    expect(await num(fig, 'overlap')).toBeCloseTo(0, 9);
    await expect.poll(async () => (await tasks(page))['fig-2-4a:real-eigen']).toBeTruthy();
  });

  test('degenerate ticks when the learner sets s = 0, and the degeneracy step does not tick it', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-2-4a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await step(page, 'degeneracy');
    await expect.poll(() => num(fig, 'lam2')).toBeCloseTo(2, 6);
    expect(await num(fig, 'lam1')).toBeCloseTo(2, 6);
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-2-4a:degenerate']).toBeFalsy();
    await freezeSteps(page);
    await fig.getByRole('button', { name: 'איפוס' }).click();
    await chip(fig, 'מנוון').click();
    await expect.poll(() => num(fig, 'lam2')).toBeCloseTo(3, 6);
    await slider(fig, 0).fill('0');
    await expect.poll(() => num(fig, 'lam1')).toBeCloseTo(2, 6);
    await expect.poll(async () => (await tasks(page))['fig-2-4a:degenerate']).toBeTruthy();
  });

  test('the Explore task step loads a Hermitian matrix and ticks no task', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-2-4a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await step(page, 'explore-task-real');
    await expect.poll(() => num(fig, 'overlap')).toBeCloseTo(0, 9);
    await page.waitForTimeout(400);
    const t = await tasks(page);
    expect(t['fig-2-4a:real-eigen']).toBeFalsy();
    expect(t['fig-2-4a:degenerate']).toBeFalsy();
  });

  test('functions: A² from the spectrum is not the entry-wise square, and the involution step gives a unitary exp(iX)', async ({ page }) => {
    await page.goto(LESSON);
    // not ready(): it freezes text steps, and this test needs the "involution" step to drive the figure
    const fig = page.locator('#fig-2-4b');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    await expect(ro(fig, 'fA')).toContainText('A²');
    expect(await num(fig, 'fDiff')).toBeGreaterThan(0.1);
    expect(await num(fig, 'lam1')).toBeCloseTo(-1, 6);
    await step(page, 'involution');
    await expect.poll(() => num(fig, 'lam2')).toBeCloseTo(1, 6);
    expect(await num(fig, 'lam1')).toBeCloseTo(-1, 6);
    await expect(ro(fig, 'fA')).toContainText('exp');
    expect(await num(fig, 'fDiff')).toBeGreaterThan(0.1);
  });

  test('the Check has its five bank questions, and worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-2.4-spectral-form', 'Q-2.4-why-real', 'Q-2.4-eigen-largest', 'Q-2.4-degenerate-orthogonal', 'Q-2.4-sqrt-element']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-2-4-"]');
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
