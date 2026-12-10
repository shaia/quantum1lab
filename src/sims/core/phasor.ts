/**
 * Phasor dials: the course's picture of a complex amplitude c = |c| e^{iφ} (CLAUDE.md, ch2-3-figures-api.md).
 *
 * A dial is a unit circle (the largest possible modulus of a normalised component) with an arrow of length |c| at the
 * angle φ, measured counter-clockwise from the positive real axis to the right; the canvas is LTR math space. The
 * label underneath gives |c| and φ. Pure drawing plus pure formatting: the formatting functions are unit-tested.
 */
import type { Palette } from './canvas';
import { arrow, withAlpha } from './ink';

export interface PhasorStyle {
  /** arrow colour (default: palette.psiRe) */
  color?: string;
  /** dial radius in CSS px (the length of an arrow of modulus 1) */
  radius: number;
  /** a caption under the dial, e.g. the basis ket in plain text: "|1⟩" */
  caption?: string;
  /** draw the modulus and phase text under the dial (default true) */
  showText?: boolean;
  /** highlight the dial (selected for dragging) */
  active?: boolean;
}

/** The phase of (re, im) in (−π, π]; 0 for the zero amplitude. */
export function phaseOf(re: number, im: number): number {
  if (re === 0 && im === 0) return 0;
  return Math.atan2(im, re);
}

/** A phase as a multiple of π when it is a simple one (0, ±π/4, ±π/2, ±3π/4, π), else in degrees: "π/2", "−37°". */
export function formatPhase(phi: number): string {
  const q = phi / (Math.PI / 4);
  const k = Math.round(q);
  if (Math.abs(q - k) < 1e-6) {
    const table: Record<number, string> = { 0: '0', 1: 'π/4', 2: 'π/2', 3: '3π/4', 4: 'π', [-1]: '−π/4', [-2]: '−π/2', [-3]: '−3π/4', [-4]: 'π' };
    return table[k] ?? `${Math.round((phi * 180) / Math.PI)}°`;
  }
  const deg = Math.round((phi * 180) / Math.PI);
  return `${deg < 0 ? '−' : ''}${Math.abs(deg)}°`;
}

/** "0.71, π/2": modulus to two decimals and the phase; the phase is omitted for a zero modulus. */
export function formatPhasor(re: number, im: number): string {
  const m = Math.hypot(re, im);
  const mod = m.toFixed(2);
  return m < 5e-3 ? mod : `${mod}, ${formatPhase(phaseOf(re, im))}`;
}

/** Draws one dial centred at (cx, cy). Returns the arrow tip in CSS px (for hit-testing a drag). */
export function drawPhasor(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  re: number,
  im: number,
  p: Palette,
  s: PhasorStyle,
): { x: number; y: number } {
  const r = s.radius;
  ctx.save();
  // the unit circle and the real axis
  ctx.lineWidth = s.active ? 1.6 : 1;
  ctx.strokeStyle = s.active ? p.ink2 : withAlpha(p.ink3, 0.9);
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.strokeStyle = withAlpha(p.ink3, 0.6);
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(cx - r, cy);
  ctx.lineTo(cx + r, cy);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.restore();
  // the arrow: screen y grows downwards, so the imaginary part is subtracted
  const tip = { x: cx + re * r, y: cy - im * r };
  if (Math.hypot(re, im) > 1e-3) arrow(ctx, cx, cy, tip.x, tip.y, { color: s.color ?? p.psiRe, width: 2.2, head: 8 });
  else {
    ctx.save();
    ctx.fillStyle = s.color ?? p.psiRe;
    ctx.beginPath();
    ctx.arc(cx, cy, 2.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.restore();
  }
  // text under the dial (LTR, numbers only; the Hebrew labels live outside the canvas)
  ctx.save();
  ctx.fillStyle = p.ink2;
  ctx.font = `12px ${p.fontUi || 'sans-serif'}`;
  ctx.textAlign = 'center';
  ctx.direction = 'ltr';
  let y = cy + r + 15;
  if (s.caption) {
    ctx.fillText(s.caption, cx, y);
    y += 14;
  }
  if (s.showText !== false) ctx.fillText(formatPhasor(re, im), cx, y);
  ctx.restore();
  return tip;
}
