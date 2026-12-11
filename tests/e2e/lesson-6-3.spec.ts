import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 6.3, potential barrier and tunnelling: ScatteringLab (fig-6-3a) and PacketTunnel (fig-6-3b). */

const LESSON = '/lessons/6-3/';

const ro = (fig: Locator, key: string) => fig.locator(`[data-readout="${key}"]`);
const num = (fig: Locator, key: string) =>
  ro(fig, key).locator('[data-num]').first().getAttribute('data-num').then(Number);
const tasks = async (page: Page) => (await progress(page))?.tasks ?? {};
const slider = (fig: Locator, key: string) =>
  fig.locator('label.slider').filter({ hasText: new RegExp(`^${key}:`) }).locator('input[type=range]');

/** Bring a figure into view, wait for its island, stop text steps from driving it, and reset it. */
async function ready(page: Page, fig: string) {
  const f = page.locator(`#${fig}`);
  await f.scrollIntoViewIfNeeded();
  await hydrated(f.locator('canvas').first());
  await freezeSteps(page);
  await f.getByRole('button', { name: 'איפוס' }).click();
  return f;
}

test.describe('lesson 6.3: potential barrier and tunnelling', () => {
  test('both figures draw, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    for (const id of ['fig-6-3a', 'fig-6-3b']) {
      const c = page.locator(`#${id} canvas`).first();
      await c.scrollIntoViewIfNeeded();
      await hydrated(c);
      await expect(page.locator(`#${id} .sim-stage`)).toHaveCSS('direction', 'ltr');
      await expect.poll(() => inked(c), { message: id }).toBeGreaterThan(200);
    }
    expect(errors).toEqual([]);
  });

  test('ScatteringLab: barrier T matches closed form, R+T=1.000, WKB is off, and widening ticks tunnel-small', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-6-3a');
    // Default props: V0 = 2, a = 1, E = 0.5 (in units of V0 => E_abs = 1, kappa = sqrt(2))
    const kappa = Math.sqrt(2);
    const T0 = 1 / Math.cosh(kappa) ** 2;
    expect(await num(fig, 'E')).toBeCloseTo(0.5, 6);
    expect(await num(fig, 'T')).toBeCloseTo(T0, 6);
    expect(await num(fig, 'R')).toBeCloseTo(1 - T0, 6);
    await expect(ro(fig, 'RT').locator('[data-value]')).toHaveText('1.000');
    await expect(ro(fig, 'Twkb')).toHaveCount(0);
    expect((await tasks(page))['fig-6-3a:tunnel-small']).toBeFalsy();

    await slider(fig, 'a').fill('3.25');
    await expect.poll(() => num(fig, 'T')).toBeLessThan(1e-3);
    await expect.poll(async () => (await tasks(page))['fig-6-3a:tunnel-small']).toBeTruthy();
  });

  test('ScatteringLab: text steps drive the figure (wide barrier and resonance) and never tick tunnel-small', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-6-3a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());

    const wideStep = page.locator('#wide-barrier');
    await wideStep.scrollIntoViewIfNeeded();
    await wideStep.click();
    await expect.poll(() => num(fig, 'T')).toBeLessThan(1e-3);
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-6-3a:tunnel-small']).toBeFalsy();

    const aboveStep = page.locator('#above-barrier');
    await aboveStep.scrollIntoViewIfNeeded();
    await aboveStep.click();
    await expect.poll(() => num(fig, 'E')).toBeCloseTo(1.31, 2);
    expect(await num(fig, 'T')).toBeGreaterThan(0.99);
  });

  test('PacketTunnel: starts at t=0 with norm=1.000; text step splits packet without ticking tasks', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-6-3b');
    expect(await num(fig, 't')).toBe(0);
    expect(await num(fig, 'Eratio')).toBeLessThan(1);
    expect(await num(fig, 'Pleft')).toBeGreaterThan(0.99);
    await expect(ro(fig, 'norm').locator('[data-value]')).toHaveText('1.000');

    // Click the step without freezing so it drives fig-6-3b
    await page.goto(LESSON);
    const fig2 = page.locator('#fig-6-3b');
    await fig2.scrollIntoViewIfNeeded();
    await hydrated(fig2.locator('canvas').first());
    const step = page.locator('#packet-tunnel');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    await expect.poll(() => num(fig2, 't')).toBeCloseTo(5.1, 4);
    expect(await num(fig2, 'Pright')).toBeGreaterThan(0.2);
    expect(await num(fig2, 'Pleft')).toBeGreaterThan(0.7);
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-6-3b:tunnel-through']).toBeFalsy();
  });

  test('PacketTunnel: learner actions tick tunnel-through and above-barrier-reflect', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-6-3b');

    await slider(fig, 'a').fill('0.8');
    await expect.poll(() => num(fig, 't')).toBe(0);
    await slider(fig, 't').fill('5');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(5.0, 4);
    expect(await num(fig, 'Pright')).toBeGreaterThan(0.02);
    await expect.poll(async () => (await tasks(page))['fig-6-3b:tunnel-through']).toBeTruthy();

    await slider(fig, 'p₀').fill('2.6');
    await expect.poll(() => num(fig, 'Eratio')).toBeGreaterThan(1);
    await slider(fig, 't').fill('4.2');
    await expect.poll(() => num(fig, 't')).toBeCloseTo(4.2, 4);
    expect(await num(fig, 'Pleft')).toBeGreaterThan(0.02);
    await expect.poll(async () => (await tasks(page))['fig-6-3b:above-barrier-reflect']).toBeTruthy();
  });

  test('the Check has its five bank questions, and six worked solutions stay closed until opened', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of ['Q-6.3-energy-after', 'Q-6.3-cosh', 'Q-6.3-above-barrier', 'Q-6.3-what-increases-T', 'Q-6.3-stm-principle']) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-6-3-"]');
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
