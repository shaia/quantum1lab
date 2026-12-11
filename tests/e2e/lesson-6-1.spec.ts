import { expect, test, type Locator, type Page } from '@playwright/test';
import { freezeSteps, hydrated, inked, progress } from './helpers';

/** Lesson 6.1, probability current and the continuity equation: CurrentView (fig-6-1a) and Check. */

const LESSON = '/lessons/6-1/';

/** The raw number behind a read-out ([data-num]). */
const num = (fig: Locator, key: string) =>
  fig.locator(`[data-readout="${key}"] [data-num]`).first().getAttribute('data-num').then(Number);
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

test.describe('lesson 6.1: probability current and continuity equation', () => {
  test('CurrentView draws, in LTR math space, with no console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(LESSON);
    const c = page.locator('#fig-6-1a canvas').first();
    await c.scrollIntoViewIfNeeded();
    await hydrated(c);
    await expect(page.locator('#fig-6-1a .sim-stage')).toHaveCSS('direction', 'ltr');
    await expect.poll(() => inked(c)).toBeGreaterThan(200);
    expect(errors).toEqual([]);
  });

  test('plane wave read-outs show j = kA², v_g = 2 v_ph, and reversing k ticks reverse-current', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-6-1a');
    expect(await num(fig, 'j')).toBeCloseTo(2, 8);
    expect(await num(fig, 'rho')).toBeCloseTo(1, 8);
    expect(await num(fig, 'vg')).toBeCloseTo(2, 8);
    expect(await num(fig, 'vph')).toBeCloseTo(1, 8);
    expect((await tasks(page))['fig-6-1a:reverse-current']).toBeFalsy();

    // slider 0 is k (-4..4)
    await slider(fig, 0).fill('-1.5');
    await expect.poll(() => num(fig, 'j')).toBeCloseTo(-1.5, 6);
    await expect.poll(async () => (await tasks(page))['fig-6-1a:reverse-current']).toBeTruthy();
  });

  test('standing, counter and evanescent presets tick their tasks on learner moves', async ({ page }) => {
    await page.goto(LESSON);
    const fig = await ready(page, 'fig-6-1a');

    // standing: global phase phi (slider 2, 0..360 deg) keeps j = 0 and ticks global-phase
    await chip(fig, 'גל עומד').click();
    expect(await num(fig, 'j')).toBe(0);
    expect((await tasks(page))['fig-6-1a:global-phase']).toBeFalsy();
    await slider(fig, 2).fill('90');
    await expect.poll(() => num(fig, 'j')).toBe(0);
    await expect.poll(async () => (await tasks(page))['fig-6-1a:global-phase']).toBeTruthy();

    // counter: default k=2, A=1, B=0.5 -> j=1.5, R=0.25; setting B=1 cancels current
    await chip(fig, 'צירוף גלים נגדיים').click();
    expect(await num(fig, 'j')).toBeCloseTo(1.5, 6);
    expect(await num(fig, 'R')).toBeCloseTo(0.25, 6);
    await slider(fig, 2).fill('1');
    await expect.poll(() => num(fig, 'j')).toBeCloseTo(0, 6);
    expect(await num(fig, 'R')).toBeCloseTo(1, 6);
    await expect.poll(async () => (await tasks(page))['fig-6-1a:cancel-current']).toBeTruthy();

    // evanescent: static (play disabled), D=0 -> j=0; raising D to 0.6 creates j = 0.96
    await chip(fig, 'גל דועך').click();
    await expect(fig.getByRole('button', { name: 'הפעלה' })).toBeDisabled();
    expect(await num(fig, 'j')).toBe(0);
    await slider(fig, 2).fill('0.6');
    await expect.poll(() => num(fig, 'j')).toBeCloseTo(0.96, 6);
    await expect.poll(async () => (await tasks(page))['fig-6-1a:evanescent-flow']).toBeTruthy();
  });

  test('a text step sets the evanescent current state and never ticks evanescent-flow', async ({ page }) => {
    await page.goto(LESSON);
    const fig = page.locator('#fig-6-1a');
    await fig.scrollIntoViewIfNeeded();
    await hydrated(fig.locator('canvas').first());
    const step = page.locator('#evanescent-current');
    await step.scrollIntoViewIfNeeded();
    await step.click();
    // step sets kappa=0.8, C=1, D=0.5, theta=pi/2 -> j = 0.8 >= 0.5, yet task must stay unticked
    await expect.poll(() => num(fig, 'j')).toBeCloseTo(0.8, 5);
    await page.waitForTimeout(400);
    expect((await tasks(page))['fig-6-1a:evanescent-flow']).toBeFalsy();
  });

  test('the Check has its five bank questions, and 6 worked examples start closed', async ({ page }) => {
    await page.goto(LESSON);
    for (const id of [
      'Q-6.1-current-forms',
      'Q-6.1-plane-wave',
      'Q-6.1-standing-wave',
      'Q-6.1-RT-amplitudes',
      'Q-6.1-continuity-derive',
    ]) {
      await expect(page.locator(`[data-qid="${id}"]`)).toHaveCount(1);
    }
    const examples = page.locator('[id^="ex-6-1-"]');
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
