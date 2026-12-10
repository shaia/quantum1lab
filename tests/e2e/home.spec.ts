import { expect, test } from '@playwright/test';
import { chapters } from '../../src/course';

test.describe('the home page', () => {
  test('lists every chapter and lesson of the course map, in Hebrew RTL', async ({ page }) => {
    await page.goto('/');
    await expect(page.locator('html')).toHaveAttribute('dir', 'rtl');
    await expect(page.locator('h1')).toHaveText('תורת הקוונטים 1');
    await expect(page.locator('.chapters > li.chapter')).toHaveCount(chapters.length);
    await expect(page.locator('[data-lesson-id]')).toHaveCount(chapters.flatMap((c) => c.lessons).length);
    await expect(page.locator('.chapter').filter({ hasText: 'מעבר לסילבוס' })).toHaveCount(chapters.filter((c) => c.beyondSyllabus).length);
  });

  test('the cover: a finite well, four dashed levels, the third eigenfunction with two nodes and the forbidden region hatched', async ({ page }) => {
    await page.goto('/');
    const svg = page.locator('svg.cover-art');
    await expect(svg).toBeVisible();
    await expect(svg).toHaveAttribute('data-n', '3');
    await expect(svg).toHaveAttribute('data-levels', '4');
    // the nodes were counted on the drawn curve: n - 1 of them, drawn as circles on the third level
    await expect(svg).toHaveAttribute('data-nodes', '2');
    await expect(svg.locator('line.level')).toHaveCount(4);
    await expect(svg.locator('line.level.selected')).toHaveCount(1);
    await expect(svg.locator('circle.node')).toHaveCount(2);
    await expect(svg.locator('polyline.well')).toHaveCount(1);
    await expect(svg.locator('polyline.psi')).toHaveCount(1);
    await expect(svg.locator('polygon.density')).toHaveCount(1);
    // the hatching sits outside the well, on both sides, and is drawn with the pattern
    await expect(svg.locator('rect.forbidden-hatch')).toHaveCount(2);
    const geo = await svg.evaluate((el) => {
      const sel = el.querySelector<SVGLineElement>('line.level.selected')!;
      const yE = sel.y1.baseVal.value;
      const levels = [...el.querySelectorAll<SVGLineElement>('line.level')].map((l) => l.y1.baseVal.value);
      const nodes = [...el.querySelectorAll<SVGCircleElement>('circle.node')].map((c) => c.cy.baseVal.value);
      const hatch = [...el.querySelectorAll<SVGRectElement>('rect.forbidden-hatch')].map((r) => ({ x: r.x.baseVal.value, w: r.width.baseVal.value }));
      const wellPts = el.querySelector<SVGPolylineElement>('polyline.well')!.points;
      const xs = [...Array(wellPts.numberOfItems).keys()].map((k) => wellPts.getItem(k).x);
      return { yE, levels, nodes, hatch, wellLeft: xs[1]!, wellRight: xs[4]! };
    });
    // the levels rise from the bottom of the well: the third has two levels below it (larger y on screen)
    expect(geo.levels.filter((y) => y > geo.yE)).toHaveLength(2);
    for (const y of geo.nodes) expect(y).toBeCloseTo(geo.yE, 3);
    // forbidden regions end at the edges of the well, to within half a pixel: the SVG writes coordinates to two
    // decimals, so x + w can differ from the edge by a rounding step (228.75 vs 228.80)
    expect(Math.abs(geo.hatch[0]!.x + geo.hatch[0]!.w - geo.wellLeft)).toBeLessThan(0.5);
    expect(Math.abs(geo.hatch[1]!.x - geo.wellRight)).toBeLessThan(0.5);
  });

  test('no sideways scroll', async ({ page }) => {
    await page.goto('/');
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth)).toBe(true);
  });
});
