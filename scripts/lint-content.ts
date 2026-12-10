/**
 * Content lint: the rules a schema cannot express, checked across lessons, question banks,
 * the misconception register, the glossary and the video list. Reports every problem, then
 * exits 1 if there were any.
 *
 *   npm run lint:content                       # the whole course (CI)
 *   npx tsx scripts/lint-content.ts --file <p> # problems in one file only (the edit hook)
 *
 * --file skips completeness checks ("≥ 3 questions per objective", "every misconception is
 * detected", "every template part is present", "10 + 2 workbook problems"): a lesson being written
 * is incomplete by design, and the hook must not block each save. CI runs the full lint.
 *
 * A chapter counts as finished once its summary (src/content/summaries/ch<N>.mdx) exists: from then
 * on every lesson in it must have 6 worked examples and a workbook. Unfinished chapters are listed.
 *
 * Objectives come from the course map (src/course.ts), so a chapter's question banks are checked in full
 * as soon as the chapter has any bank, whether or not its lessons are written: every planned objective
 * needs ≥ 3 understanding questions (one qualitative), every lesson a basic and a mid question, and the
 * chapter ≥ 10 review questions over all its lessons and ≥ 3 exam questions.
 */

import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { parse } from 'yaml';
import { allObjectives, chapters, lessonOrder } from '../src/course.ts';
import { parseNumber } from '../src/assessment/check.ts';
import { compileExpr, sameFunction, samplePoints } from '../src/assessment/expr.ts';
import { tex } from '../src/lib/tex.ts';
import { bankSchema, glossarySchema, misconceptionSchema, videoSchema, workbookSchema } from '../src/lib/schemas.ts';

const ROOT = join(import.meta.dirname, '..');
const CONTENT = join(ROOT, 'src/content');
const fileArg = process.argv.indexOf('--file');
const onlyFile = fileArg > 0 ? process.argv[fileArg + 1]?.replaceAll('\\', '/') : null;
const problems: string[] = [];
const fail = (where: string, msg: string, completeness = false) => {
  if (onlyFile && (completeness || !where.startsWith(onlyFile))) return;
  problems.push(`${where}: ${msg}`);
};

const walk = (dir: string): string[] =>
  readdirSync(dir).flatMap((f) => {
    const p = join(dir, f);
    return statSync(p).isDirectory() ? walk(p) : [p];
  });
const rel = (p: string) => relative(ROOT, p).replaceAll('\\', '/');
/** A YAML file that does not parse is a finding, not a crash: one broken file must not hide every other problem. */
const yamlFile = <T>(p: string): T => {
  try {
    return parse(readFileSync(p, 'utf8')) as T;
  } catch (e) {
    fail(rel(p), `YAML does not parse: ${(e as Error).message.split('\n')[0]}`);
    return null as T;
  }
};

/* ------------------------------------------------------------------ schemas */

/** Validate a YAML file against its zod schema (the build does the same; checking here lets the edit hook catch it). */
const schemaCheck = (file: string, schema: { safeParse: (x: unknown) => { success: boolean; error?: { issues: { path: PropertyKey[]; message: string }[] } } }, data: unknown) => {
  const r = schema.safeParse(data);
  if (!r.success) for (const i of r.error!.issues.slice(0, 8)) fail(file, `schema: ${i.path.join('.')}: ${i.message}`);
};

/* ------------------------------------------------------------------ load */

interface Choice {
  text: string;
  correct?: boolean;
  feedback: string;
  misconception?: string;
}
interface Question {
  id: string;
  type: string;
  objectives: string[];
  qualitative?: boolean;
  level?: string;
  hints?: string[];
  prompt: string;
  choices?: Choice[];
  reasons?: Choice[];
  commonWrong?: { misconception?: string; feedback: string; expr?: string }[];
  /** expr questions */
  answer?: unknown;
  variables?: string[];
  domain?: [number, number];
  upToConstant?: boolean;
  wrong?: { misconception?: string; feedback: string }[];
  /** Exam questions: lettered parts, each a question-like object */
  parts?: Part[];
  diagram?: string;
  diagramAlt?: string;
  [k: string]: unknown;
}
interface Part extends Omit<Question, 'id' | 'parts' | 'prompt'> {
  label: string;
  prompt: string;
  points: number;
  pendingObjectives?: string[];
  rubric?: { text: string; weight?: number }[];
  solution?: { kind: string; text: string }[];
}
interface Lesson {
  file: string;
  id: string;
  objectives: string[];
  objectiveTexts: string[];
  videos: string[];
  figures: string[];
  minutes: number;
  order: number;
  body: string;
  raw: string;
}

const lessons: Lesson[] = walk(join(CONTENT, 'lessons'))
  .filter((f) => f.endsWith('.mdx'))
  .map((file) => {
    const raw = readFileSync(file, 'utf8');
    const m = raw.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n([\s\S]*)$/);
    if (!m) {
      fail(rel(file), 'no frontmatter');
      return null;
    }
    const fm = parse(m[1]) as { id: string; objectives: { id: string; text: string }[]; videos?: string[]; figures?: string[]; minutes: number; order: number };
    return {
      file: rel(file),
      id: fm.id,
      objectives: fm.objectives.map((o) => o.id),
      objectiveTexts: fm.objectives.map((o) => o.text),
      videos: fm.videos ?? [],
      figures: fm.figures ?? [],
      minutes: fm.minutes,
      order: fm.order,
      body: m[2],
      raw,
    };
  })
  .filter((l): l is Lesson => l !== null);

const banks = walk(join(CONTENT, 'questions'))
  .filter((f) => f.endsWith('.yaml'))
  .map((f) => ({ file: rel(f), data: yamlFile<{ chapter: number; questions: Question[] }>(f) }));
for (const b of banks) schemaCheck(b.file, bankSchema, b.data);
const questions = banks.flatMap((b) => (b.data?.questions ?? []).map((q) => ({ q, file: b.file })));

/** A per-lesson YAML folder (`misconceptions/1-5.yaml`, …): every entry, tagged with its file. */
const yamlDir = <T>(name: string): (T & { file: string })[] =>
  readdirSync(join(CONTENT, name))
    .filter((f) => f.endsWith('.yaml'))
    .flatMap((f) => (yamlFile<T[]>(join(CONTENT, name, f)) ?? []).map((e) => ({ ...e, file: `src/content/${name}/${f}` })));

interface WorkbookItem {
  id: string;
  objectives?: string[];
  qualitative?: boolean;
  level?: string;
  prompt: string;
  diagram?: string;
  diagramAlt?: string;
  answer: string;
  solution?: { kind: string; text: string }[];
  source?: { name: string; year: number; problem: string; url: string };
}
const workbookDir = join(CONTENT, 'workbook');
const workbooks = (statSync(workbookDir, { throwIfNoEntry: false }) ? walk(workbookDir) : [])
  .filter((f) => f.endsWith('.yaml'))
  .map((f) => ({ file: rel(f), data: yamlFile<{ lesson: string; practice?: WorkbookItem[]; challenge?: WorkbookItem[] }>(f) }));
const summaryDir = join(CONTENT, 'summaries');
const summaries = (statSync(summaryDir, { throwIfNoEntry: false }) ? readdirSync(summaryDir) : [])
  .filter((f) => /^ch\d+\.mdx$/.test(f))
  .map((f) => ({ file: `src/content/summaries/${f}`, chapter: Number(f.match(/\d+/)![0]), body: readFileSync(join(summaryDir, f), 'utf8') }));

const misconceptions = yamlDir<{ id: string; remedy: { lesson: string; anchor?: string } }>('misconceptions');
const glossary = yamlDir<{ id: string; term: string; reject?: string[] }>('glossary');
const videos = yamlDir<{ id: string }>('videos');
for (const [list, schema] of [[misconceptions, misconceptionSchema], [glossary, glossarySchema], [videos, videoSchema]] as const) {
  for (const { file, ...e } of list as { file: string }[]) schemaCheck(`${file} ${(e as { id?: string }).id ?? ''}`, schema, e);
}
for (const w of workbooks) schemaCheck(w.file, workbookSchema, w.data);
// student-facing text outside the banks: the build renders it with the same strictness
const texCheck = (where: string, text: unknown, field: string) => {
  if (typeof text !== 'string') return;
  try {
    tex(text, field);
  } catch (e) {
    fail(where, (e as Error).message);
  }
};
for (const m of misconceptions as unknown as { file: string; id: string; title: string; belief: string; truth: string }[]) {
  // the title is shown as plain text (lists, the test report), so it carries no TeX
  if (m.title?.includes('$')) fail(`${m.file} ${m.id}`, 'a misconception title is plain text: say the formula in words');
  texCheck(`${m.file} ${m.id}`, m.belief, `${m.id}.belief`);
  texCheck(`${m.file} ${m.id}`, m.truth, `${m.id}.truth`);
}
for (const g of glossary as unknown as { file: string; id: string; definition: string; symbol?: string }[]) {
  texCheck(`${g.file} ${g.id}`, g.definition, `${g.id}.definition`);
  if (g.symbol) texCheck(`${g.file} ${g.id}`, `$${g.symbol}$`, `${g.id}.symbol`);
}
/**
 * A control character in a parsed YAML string is a TeX command that lost its backslash: "\to" in a double-quoted
 * string becomes a tab and "o". Lessons are checked on their raw text below; YAML must be checked after parsing.
 */
const controlChars = (where: string, x: unknown, path = ''): void => {
  if (typeof x === 'string') {
    const m = x.match(/[\x00-\x09\x0b-\x1f]/);
    if (m) fail(where, `${path || 'a string'}: control character U+${m[0].charCodeAt(0).toString(16).padStart(4, '0')} (a TeX backslash lost to an escape? use '…' or >- for TeX)`);
  } else if (Array.isArray(x)) x.forEach((v, i) => controlChars(where, v, `${path}[${i}]`));
  else if (x && typeof x === 'object') for (const [k, v] of Object.entries(x)) controlChars(where, v, path ? `${path}.${k}` : k);
};
for (const e of [...misconceptions, ...glossary, ...videos] as unknown as { file: string; id: string }[]) controlChars(`${e.file} ${e.id}`, e);
for (const b of banks) controlChars(b.file, b.data);
for (const w of workbooks) controlChars(w.file, w.data);
for (const [name, list] of [['misconceptions', misconceptions], ['glossary', glossary], ['videos', videos]] as const) {
  const seen = new Map<string, string>();
  for (const e of list) {
    if (seen.has(e.id)) fail(e.file, `${name} id ${e.id} is also defined in ${seen.get(e.id)}`);
    seen.set(e.id, e.file);
  }
}

const lessonById = new Map(lessons.map((l) => [l.id, l]));
const planned = new Map(lessonOrder.map((l) => [l.id, l]));
/** the course map declares every objective, written or not */
const objectiveIds = new Set(allObjectives.map((o) => o.id));
const chapterOfObjective = (o: string) => Number(o.match(/^OBJ-(\d+)\./)?.[1] ?? -1);
const mcIds = new Set(misconceptions.map((m) => m.id));
const videoIds = new Set(videos.map((v) => v.id));
const glossaryIds = new Set(glossary.map((g) => g.id));

/* ------------------------------------------------------------- questions */

const seenQ = new Set<string>();
const detected = new Set<string>();
const pending: string[] = [];
/** Every gradable unit: a question, or one part of an exam question. */
const units = questions.flatMap(({ q, file }) =>
  q.type === 'exam'
    ? (q.parts ?? []).map((p) => ({ q: { ...p, id: `${q.id}/${p.label}`, type: p.type } as unknown as Question, file, part: p, parent: q }))
    : [{ q, file, part: null as Part | null, parent: null as Question | null }],
);
/** Every student-facing string of a question or part, for the TeX check (the build renders them all). */
const TEXT_KEYS = new Set(['prompt', 'text', 'feedback', 'explanation', 'correctFeedback', 'wrongFeedback', 'reasonPrompt', 'title', 'help', 'label', 'answerTex']);
const texStrings = (x: unknown, path: string, out: [string, string][] = []): [string, string][] => {
  if (Array.isArray(x)) x.forEach((v, i) => texStrings(v, `${path}[${i}]`, out));
  else if (x && typeof x === 'object') {
    for (const [k, v] of Object.entries(x)) {
      if (typeof v === 'string' && TEXT_KEYS.has(k)) out.push([`${path}.${k}`, v]);
      else if (k === 'hints' && Array.isArray(v)) v.forEach((h, i) => out.push([`${path}.hints[${i}]`, String(h)]));
      else if (typeof v === 'object') texStrings(v, `${path}.${k}`, out);
    }
  }
  return out;
};
for (const { file, data } of banks) {
  const ch = data?.chapter;
  if (!file.startsWith(`src/content/questions/ch${ch}/`)) fail(file, `a bank of chapter ${ch} belongs in src/content/questions/ch${ch}/`);
  for (const q of data?.questions ?? []) {
    const w = `${file} ${q.id}`;
    // one file per lesson (parallel writing), plus review.yaml and exam.yaml per chapter
    const lesson = q.id.match(/^Q-(\d+\.\d+)-/)?.[1];
    const want = lesson ? `${lesson.replace('.', '-')}.yaml` : /-review-/.test(q.id) ? 'review.yaml' : /-exam-/.test(q.id) ? 'exam.yaml' : null;
    if (want && !file.endsWith(`/${want}`)) fail(w, `this question belongs in src/content/questions/ch${ch}/${want}`);
    if (lesson && !planned.has(lesson)) fail(w, `lesson ${lesson} is not in the course map (src/course.ts)`);
    const qch = Number(q.id.match(/^Q-(\d+)/)?.[1]);
    if (qch !== ch) fail(w, `the id says chapter ${qch} but the bank is chapter ${ch}`);
    for (const [where, text] of texStrings(q, q.id)) {
      try {
        tex(text, where);
      } catch (e) {
        fail(w, (e as Error).message);
      }
    }
  }
}
for (const { q, file } of questions) {
  if (seenQ.has(q.id)) fail(`${file} ${q.id}`, 'duplicate question id');
  seenQ.add(q.id);
}
for (const { q: bq, file } of questions.filter(({ q }) => q.type === 'exam')) {
  const w = `${file} ${bq.id}`;
  const parts = bq.parts ?? [];
  if (parts.length < 2) fail(w, 'an exam question needs at least 2 parts');
  const labels = parts.map((p) => p.label);
  if (new Set(labels).size !== labels.length) fail(w, 'two parts share a label');
  if (bq.diagram && !bq.diagramAlt?.trim()) fail(w, 'a diagram needs diagramAlt (its accessible description)');
  if (bq.diagram && /<script|on\w+=/i.test(bq.diagram)) fail(w, 'the diagram SVG must not contain scripts or event handlers');
  if (parts.length && !parts.some((p) => p.type === 'open')) fail(w, 'an exam question should have an open part (full written solution)', true);
  const total = parts.reduce((n, p) => n + (p.points ?? 0), 0);
  // every exam question is worth 25 points, as on a 77318 final of four questions
  if (total !== 25) fail(w, `parts add up to ${total} points; an exam question is worth 25`, true);
}
for (const { q, file, part, parent } of units) {
  const w = `${file} ${q.id}`;
  const lessonOfId = q.id.match(/^Q-(\d+\.\d+)-/)?.[1];
  const chapterOfId = Number(q.id.match(/^Q-(\d+)/)?.[1]);
  for (const o of q.objectives ?? []) {
    if (!objectiveIds.has(o)) fail(w, `objective ${o} is not in the course map (src/course.ts)`);
    if (lessonOfId && !o.startsWith(`OBJ-${lessonOfId}-`)) fail(w, `objective ${o} belongs to another lesson than the id prefix ${lessonOfId}`);
    // a review or exam question may mix lessons, and reach back to earlier chapters, never forward
    if (!lessonOfId && chapterOfObjective(o) > chapterOfId) fail(w, `objective ${o} is from a later chapter than ${chapterOfId}`);
  }
  if (part) {
    const waiting = part.pendingObjectives ?? [];
    if ((q.objectives ?? []).length === 0 && waiting.length === 0) fail(w, 'a part needs objectives, or pendingObjectives naming the lesson it waits for');
    for (const x of waiting) pending.push(`${parent?.id}/${part.label}: ${x}`);
    if (part.type === 'open') {
      if (!part.solution?.length) fail(w, 'an open part needs a model solution');
      else if (!part.solution.some((s) => s.kind === 'result')) fail(w, 'the model solution must end in a result step (value or conclusion, with units)');
      if ((part.rubric ?? []).length < 2) fail(w, 'an open part needs a rubric of at least 2 lines');
    }
  } else if ((q.objectives ?? []).length === 0) {
    fail(w, 'no objectives');
  }
  const tags = [
    ...(q.choices ?? []),
    ...(q.reasons ?? []),
    ...(q.commonWrong ?? []),
    ...(q.wrong ?? []),
  ].flatMap((c) => (c.misconception ? [c.misconception] : []));
  for (const t of tags) {
    if (!mcIds.has(t)) fail(w, `misconception ${t} is not in the misconception register (src/content/misconceptions/)`);
    detected.add(t);
  }
  const correctCount = (cs?: Choice[]) => (cs ?? []).filter((c) => c.correct).length;
  if ((q.type === 'mc' || q.type === 'twotier') && correctCount(q.choices) !== 1) fail(w, 'needs exactly one correct choice');
  if (q.type === 'twotier' && correctCount(q.reasons) !== 1) fail(w, 'needs exactly one correct reason');
  if (q.type === 'multi' && correctCount(q.choices) < 1) fail(w, 'needs at least one correct choice');
  if (q.type === 'expr') {
    // the key must parse and be finite somewhere on the box; a commonWrong equal to the key could never fire
    const spec = { variables: q.variables ?? ['x'], domain: q.domain ?? [-2, 2], upToConstant: q.upToConstant ?? false, seed: q.id };
    try {
      if (!sameFunction(String(q.answer), String(q.answer), spec)) fail(w, `the key ${q.answer} is not finite on the box [${spec.domain}]`);
      for (const cw of q.commonWrong ?? []) {
        const cwc = compileExpr(cw.expr ?? '', spec.variables, spec.upToConstant);
        if (!cwc.ok) fail(w, `commonWrong ${cw.expr} does not parse`);
        else if (samplePoints(cwc.f, spec).length === 0) fail(w, `commonWrong ${cw.expr} is not finite anywhere on the box [${spec.domain}]: it could never be recognised`);
        else if (sameFunction(cw.expr ?? '', String(q.answer), spec)) fail(w, `commonWrong ${cw.expr} is the same function as the key`);
      }
    } catch (e) {
      fail(w, (e as Error).message);
    }
  }
  const key = q.answer;
  if (q.type === 'numeric' && typeof key === 'number') {
    const relTol = (q as { tolerance?: unknown }).tolerance;
    // "תשובה מדויקת (למשל …)" shows the format; in chapter 2's bank (2026-11-28) 33 such examples were the key itself.
    // Every candidate in the example must differ from the key by more than the grading tolerance.
    const prompt = String(q.prompt ?? '');
    for (let k = prompt.indexOf('(למשל '); k >= 0; k = prompt.indexOf('(למשל ', k + 1)) {
      let depth = 0;
      let j = k;
      for (; j < prompt.length; j++) if (prompt[j] === '(') depth++; else if (prompt[j] === ')' && --depth === 0) break;
      const candidates = prompt.slice(k + 6, j).replace(/^בכתיב\s+/, '').split(/,|\sאו\s/).map((s) => s.trim());
      const tol = (typeof relTol === 'number' ? relTol : 0.001) * Math.max(1, Math.abs(key));
      for (const c of candidates) {
        const v = parseNumber(c);
        if (v !== null && Math.abs(v - key) <= tol) fail(w, `the format example "${c}" in the prompt is the answer itself`);
      }
    }
  }
  for (const c of [...(q.choices ?? []), ...(q.reasons ?? [])]) {
    if (!c.feedback?.trim()) fail(w, `choice "${c.text}" has no feedback`);
  }
}

/* ------------------------------------------------- objectives coverage */

const bankChapters = new Set(banks.map((b) => b.data?.chapter));
for (const c of chapters.filter((c) => bankChapters.has(c.n))) {
  const where = `src/content/questions/ch${c.n}`;
  for (const l of c.lessons) {
    const own = questions.filter(({ q }) => q.id.startsWith(`Q-${l.id}-`)).map(({ q }) => q);
    for (const { id: o } of l.objectives) {
      const qs = own.filter((q) => q.objectives.includes(o));
      if (qs.length < 3) fail(where, `objective ${o} has ${qs.length} understanding questions (needs ≥ 3)`, true);
      else if (!qs.some((q) => q.qualitative)) fail(where, `objective ${o} has no qualitative question`, true);
    }
    for (const level of ['basic', 'mid']) {
      if (!own.some((q) => (q.level ?? 'basic') === level)) fail(where, `lesson ${l.id} has no ${level} understanding question (the path is graded)`, true);
    }
  }
  const review = questions.filter(({ q }) => q.id.startsWith(`Q-${c.n}-review-`)).map(({ q }) => q);
  if (review.length < 10) fail(where, `chapter ${c.n} has ${review.length} review questions (needs ≥ 10)`, true);
  for (const level of ['basic', 'mid', 'exam']) {
    if (review.length && !review.some((q) => (q.level ?? 'basic') === level)) fail(where, `chapter ${c.n} has no ${level} review question`, true);
  }
  // the core review leaves enrichment lessons out (a core question never relies on one), except in a beyondSyllabus
  // chapter, whose lessons are all outside the core anyway
  for (const l of c.lessons.filter((l) => c.beyondSyllabus || !l.enrichment)) {
    if (review.length && !review.some((q) => q.objectives.some((o) => o.startsWith(`OBJ-${l.id}-`)))) fail(where, `no review question of chapter ${c.n} touches lesson ${l.id}`, true);
  }
  if (review.length && !review.some((q) => new Set(q.objectives.map((o) => o.match(/^OBJ-(\d+\.\d+)-/)?.[1])).size > 1)) {
    fail(where, `no review question of chapter ${c.n} combines two lessons`, true);
  }
  const exams = questions.filter(({ q }) => q.type === 'exam' && q.id.startsWith(`Q-${c.n}-exam-`));
  if (exams.length < 3) fail(where, `chapter ${c.n} has ${exams.length} exam questions (needs ≥ 3)`, true);
}

/* ------------------------------------------------------- misconceptions */

/** remedies that point at a planned lesson not written yet: the link goes to its practice group meanwhile */
const waitingRemedy: string[] = [];

for (const m of misconceptions) {
  if (!detected.has(m.id)) fail(m.file, `${m.id} is not detected by any distractor`, true);
  const target = lessonById.get(m.remedy.lesson);
  if (!planned.has(m.remedy.lesson)) fail(m.file, `${m.id} remedy points at lesson ${m.remedy.lesson}, which is not in the course map`);
  else if (!target) waitingRemedy.push(`${m.id} → ${m.remedy.lesson}`);
  else if (m.remedy.anchor && !target.figures.includes(m.remedy.anchor) && !target.body.includes(`id="${m.remedy.anchor}"`)) {
    fail(m.file, `${m.id} remedy anchor #${m.remedy.anchor} is not in lesson ${m.remedy.lesson}`, true);
  }
}

/* -------------------------------------------------------------- lessons */

/**
 * KaTeX errors in an MDX body, found without a build: `$$` blocks and `$…$` on prose lines and in "…" attributes
 * (captions). Only the build is final, but the edit hook runs this on every save. JSX expression props (`={…}`) are
 * skipped: their strings double each backslash, and the build checks them.
 */
function mdxMathProblems(body: string): string[] {
  const out: string[] = [];
  const check = (src: string, line: number) => {
    try {
      tex(src, `body line ${line}`);
    } catch (e) {
      out.push((e as Error).message);
    }
  };
  let block: string[] | null = null;
  let start = 0;
  body.split('\n').forEach((raw, i) => {
    const line = raw.trimEnd();
    if (block) {
      if (line.trim() === '$$') {
        check(`$$${block.join('\n')}$$`, start);
        block = null;
      } else block.push(raw);
      return;
    }
    if (line.trim() === '$$') {
      block = [];
      start = i + 1;
      return;
    }
    // a <Formula tex="…"> card: display math with literal backslashes (the ch3 summary reached the build with a bad row)
    for (const m of line.matchAll(/\btex="([^"]*)"/g)) check(`$$${m[1]}$$`, i + 1);
    // drop JSX expression props, including nested braces one level deep
    const text = line.replace(/=\{(?:[^{}]|\{[^{}]*\})*\}/g, '').replace(/\btex="[^"]*"/g, '');
    if (/\$\$/.test(text) && !/^\s*\$\$.*\$\$\s*$/.test(text)) return; // a display block opened mid-line: build-only
    if (/\$/.test(text)) check(text.replace(/\*\*/g, ''), i + 1);
  });
  return out;
}

// No time cap on a lesson (inherited from the sister platform): a derivation is never cut to fit a sitting. `minutes` is the honest estimate; the schema bounds it (≤ 180).
/**
 * A numbered result: **משפט 3.3.1 (אי-הוודאות).**, **טענה 2.4.2.**, **תוצאה 5.3.1.**, **הנחה 3.1.1.**
 * A postulate (הנחה) is stated, not proved; every other kind is proved (**הוכחה**) or derived (**גזירה**).
 */
const NUMBERED = /\*\*(למה|טענה|משפט|מסקנה|תוצאה|הנחה)\s+(\d+\.\d+\.\d+[א-ת]?)/g;
/** Chapters whose lessons need no numbered results: the mathematical toolbox (0) and the historical experiments (1). */
const NO_RESULT_MINIMUM = new Set([0, 1]);
/** Words that stand in for an argument. */
const HAND_WAVE = /ברור ש|קל לראות|באופן דומה|מובן מאליו/;
/** A proof task in a worked example or a workbook problem. */
const PROOF_TASK = /הוכיחו|הפריכו|גזרו|הראו/;
const TEMPLATE = ['Hook', 'Predict', 'Explore', 'Explain', 'Example', 'Check', 'Watch', 'Summary'];
/** A prose line of MDX: Markdown joins it with its neighbours into one paragraph. */
const prose = (s: string) => s.trim() !== '' && !/^\s*(<|\$\$|\||-|\*|#)/.test(s) && !s.includes('="') && !s.includes('$$');
for (const l of lessons) {
  const plan = planned.get(l.id);
  if (!plan) fail(l.file, `lesson ${l.id} is not in the course map (src/course.ts)`);
  else {
    const want = plan.objectives.map((o) => `${o.id} ${o.text}`).join('\n');
    const have = l.objectives.map((o, i) => `${o} ${l.objectiveTexts[i]}`).join('\n');
    if (want !== have) fail(l.file, `the objectives must be exactly the course map's (src/course.ts), ids and texts:\n${want}`);
  }
  // A control character in the source is a TeX command that lost its backslash ("\f" written as a form feed by a
  // shell that collapses "\\"): rehype-katex renders it as a red katex-error instead of failing the build.
  // A lone CR is "\right" that lost its backslash; a CR before LF is only a Windows line ending.
  for (const m of l.raw.matchAll(/[\x00-\x08\x0b\x0c\x0e-\x1f]|\r(?!\n)/g)) {
    const line = l.raw.slice(0, m.index).split('\n').length;
    fail(l.file, `line ${line}: control character U+${m[0].charCodeAt(0).toString(16).padStart(4, '0')} (a TeX backslash lost to an escape?)`);
  }
  for (const problem of mdxMathProblems(l.body)) fail(l.file, problem);
  // Markdown joins consecutive lines, so a part "(ב)" right after a text line, or after a sentence on the same line,
  // renders inside the previous paragraph. Twenty lessons shipped that way before this check.
  let inMath = false;
  l.body.split('\n').forEach((line, i, all) => {
    if (line.trim() === '$$') inMath = !inMath;
    if (inMath || !prose(line)) return;
    const joined = /^\s*(\([א-ח]\)|[א-ח]\.)\s/.test(line) && i > 0 && prose(all[i - 1]);
    if (joined || /[.?!:]\s+\([א-ח]\)\s/.test(line)) fail(l.file, `body line ${i + 1}: a part (א)/(ב) joins the previous paragraph; start it on its own line after a blank line`);
  });
  const blocks =[...l.body.matchAll(/<(Hook|Predict|Explore|Explain|Example|Check|Watch|Summary)\b/g)].map((m) => m[1]);
  for (const b of TEMPLATE) if (!blocks.includes(b)) fail(l.file, `lesson template: missing <${b}>`, true);
  let last = -1;
  for (const b of blocks) {
    const i = TEMPLATE.indexOf(b);
    if (i < last) fail(l.file, `lesson template: <${b}> comes after <${TEMPLATE[last]}>`);
    last = Math.max(last, i);
  }

  const spreadFigs = [...l.body.matchAll(/<Spread[\s\S]*?\bfig="([^"]+)"/g)].map((m) => m[1]);
  for (const f of spreadFigs) if (!l.figures.includes(f)) fail(l.file, `figure ${f} is not listed in frontmatter figures`);
  for (const f of l.figures) if (!spreadFigs.includes(f)) fail(l.file, `frontmatter figure ${f} has no <Spread>`, true);
  for (const m of l.body.matchAll(/<Step\s+fig="([^"]+)"/g)) {
    if (!spreadFigs.includes(m[1])) fail(l.file, `<Step fig="${m[1]}"> drives a figure that is not in this lesson`);
  }

  for (const m of l.body.matchAll(/<Watch\s+id="([^"]+)"/g)) {
    if (!videoIds.has(m[1])) fail(l.file, `<Watch id="${m[1]}">: not in videos.yaml`);
    if (!l.videos.includes(m[1])) fail(l.file, `<Watch id="${m[1]}"> is not listed in frontmatter videos`);
  }
  for (const v of l.videos) if (!videoIds.has(v)) fail(l.file, `frontmatter video ${v} is not in videos.yaml`);

  for (const m of l.body.matchAll(/<Check[\s\S]*?ids=\{\[([^\]]*)\]\}/g)) {
    for (const id of m[1].match(/'([^']+)'/g) ?? []) {
      const qid = id.slice(1, -1);
      if (!seenQ.has(qid)) fail(l.file, `<Check> asks for unknown question ${qid}`, true);
    }
  }
  const n = Number(l.id.split('.')[1]);

  // Rigor (CLAUDE.md, "Rigor"): the lesson's theory, before the worked examples, is a formal text of numbered
  // results, each proved in full where it is stated. A result proved elsewhere says so in its own line
  // ("מוכח בשיעור …", or "(ללא הוכחה" with the user's agreement).
  const theory = l.body.split(/<Example\b/)[0];
  const results = [...theory.matchAll(NUMBERED)];
  const seenNo = new Set<string>();
  results.forEach((m, i) => {
    const [, kind, no] = m;
    if (!no.startsWith(`${l.id}.`)) fail(l.file, `${kind} ${no}: a result of lesson ${l.id} is numbered ${l.id}.k`);
    if (seenNo.has(no)) fail(l.file, `${kind} ${no} is numbered twice`);
    seenNo.add(no);
    const line = theory.slice(m.index, theory.indexOf('\n', m.index));
    const span = theory.slice(m.index, results[i + 1]?.index ?? theory.length);
    if (kind === 'הנחה') return;
    if (!/\*\*(הוכחה|גזירה)/.test(span) && !/מוכח בשיעור|נגזר בשיעור|\(ללא הוכחה/.test(line)) fail(l.file, `${kind} ${no} is stated without a **הוכחה** or **גזירה** before the next numbered result`);
  });
  const chapterNo = Number(l.id.split('.')[0]);
  const proved = results.filter((m) => m[1] !== 'הנחה').length;
  if (!NO_RESULT_MINIMUM.has(chapterNo) && proved < 2) fail(l.file, `${proved} proved or derived results (משפט / טענה / תוצאה ${l.id}.k): a lesson proves or derives at least 2`, true);
  for (const m of theory.matchAll(/\*\*(למה|טענה|משפט|תוצאה)\s*[.:(]/g)) fail(l.file, `an unnumbered **${m[1]}**: number every result (${m[1]} ${l.id}.k)`);
  for (const [i, line] of l.body.split('\n').entries()) if (HAND_WAVE.test(line)) fail(l.file, `body line ${i + 1}: "${line.match(HAND_WAVE)![0]}" stands in for an argument`);
  // Derivation-first practice: at least 2 of the worked examples ask to prove, derive or show.
  const examplePrompts = [...l.body.matchAll(/<Example\s+id="[^"]+"[^>]*>([\s\S]*?)<Solution>/g)].map((m) => m[1]);
  const proofExamples = examplePrompts.filter((t) => PROOF_TASK.test(t)).length;
  if (examplePrompts.length >= 6 && proofExamples < 2) fail(l.file, `${proofExamples} of the worked examples ask to prove or derive (הוכיחו / הפריכו / גזרו / הראו); at least 2`, true);
  // Lessons sort by `order`; a renumbering once changed ids and left the old orders behind.
  if (l.order !== n) fail(l.file, `order: ${l.order} does not match the lesson number ${l.id}`);
  // Every worked example states its idea before the proof or the computation: the habit the course exists to build.
  for (const m of l.body.matchAll(/<Example\s+id="([^"]+)"[\s\S]*?<\/Example>/g)) {
    if (!/\*\*רעיון:?\*\*/.test(m[0])) fail(l.file, `${m[1]}: a worked example states its **רעיון** before the solution`);
  }
  // An anchor (a remedy, a LessonLink, a Step) must name one element: 2.6 once had a Step and an Explain both id="forms".
  const ids = new Map<string, number>();
  for (const m of l.body.matchAll(/<(?!Term\b|Watch\b|Predict\b|Revisit\b)[A-Z]\w*\b[^>]*?\sid="([^"]+)"/g)) ids.set(m[1], (ids.get(m[1]) ?? 0) + 1);
  for (const [id, k] of ids) if (k > 1) fail(l.file, `id="${id}" is used ${k} times: an anchor must name one element`);
  for (const m of l.body.matchAll(/<Term\s+id="([^"]+)"/g)) {
    if (!glossaryIds.has(m[1])) fail(l.file, `<Term id="${m[1]}"> is not in glossary.yaml`);
  }

  // JS strings in MDX props turn "\f", "\v", "\t"… into control characters: TeX there must be doubled.
  // Only an unescaped backslash before a letter is a problem; "\\sqrt" is the doubled form.
  for (const m of l.body.matchAll(/=\{[\s\S]*?\}\}?/g)) {
    if (/'[^']*?(?<!\\)\\[a-z][^']*'/.test(m[0])) fail(l.file, `TeX backslash inside a JS string prop (${m[0].slice(0, 40)}…): use a "..." attribute or \\\\`);
  }
}

/* ------------------------------------------------------------- workbooks */

const seenW = new Set<string>();
const seenSource = new Map<string, string>(); // "<url> <problem number>" or "@<page url>" -> the challenge id that uses it
const workbookOf = new Map<string, string>();
for (const { file, data } of workbooks) {
  const lesson = lessonById.get(data.lesson);
  if (!lesson) {
    fail(file, `lesson ${data.lesson} is not written`);
    continue;
  }
  if (!file.endsWith(`/${data.lesson.replace('.', '-')}.yaml`)) fail(file, `the workbook of lesson ${data.lesson} belongs in a file named ${data.lesson.replace('.', '-')}.yaml`);
  workbookOf.set(data.lesson, file);
  const practice = data.practice ?? [];
  const challenge = data.challenge ?? [];
  if (practice.length !== 10) fail(file, `${practice.length} practice problems (a workbook has 10)`, true);
  if (challenge.length !== 2) fail(file, `${challenge.length} challenge problems (a workbook has 2)`, true);
  for (const level of ['basic', 'mid', 'exam']) {
    const k = practice.filter((p) => p.level === level).length;
    if (k < 2) fail(file, `only ${k} practice problem(s) at level ${level} (aim for 3 basic, 4 mid, 3 exam)`, true);
  }
  if (practice.filter((p) => p.qualitative).length < 3) fail(file, 'fewer than 3 qualitative practice problems', true);
  // Derivation-first practice: at least 3 of the 10 practice problems ask to prove, derive or show.
  const proofProblems = practice.filter((p) => PROOF_TASK.test(p.prompt)).length;
  if (practice.length && proofProblems < 3) fail(file, `${proofProblems} practice problems ask to prove or derive (הוכיחו / הפריכו / גזרו / הראו); at least 3`, true);
  for (const item of [...practice, ...challenge]) {
    const text = [item.prompt, ...(item.solution ?? []).map((s) => s.text)].join('\n');
    if (HAND_WAVE.test(text)) fail(`${file} ${item.id}`, `"${text.match(HAND_WAVE)![0]}" stands in for an argument`);
  }
  for (const o of lesson.objectives) {
    if (!practice.some((p) => p.objectives?.includes(o))) fail(file, `objective ${o} has no practice problem`, true);
  }
  for (const item of [...practice, ...challenge]) {
    const w = `${file} ${item.id}`;
    if (seenW.has(item.id)) fail(w, 'duplicate workbook id');
    seenW.add(item.id);
    if (!item.id.startsWith(`W-${data.lesson}-`)) fail(w, `the id does not match lesson ${data.lesson}`);
    for (const o of item.objectives ?? []) {
      if (!lesson.objectives.includes(o)) fail(w, `objective ${o} is not an objective of lesson ${data.lesson}`);
    }
    if (item.solution?.at(-1)?.kind !== 'result') fail(w, 'the full solution must end in a result step');
    // the build renders these with the same strictness; checking here lets the edit hook catch a bad formula
    const fields: [string, unknown][] = [['prompt', item.prompt], ['answer', item.answer], ...(item.solution ?? []).map((st, i): [string, unknown] => [`solution step ${i + 1}`, st.text])];
    for (const [k, v] of fields) {
      try {
        tex(String(v ?? ''), k);
      } catch (e) {
        fail(w, (e as Error).message);
      }
    }
    if (item.source) {
      // two agents writing lessons in parallel once picked the same olympiad problem
      // In one paper, "Q27", "Question 27" and "Section 2, Q.9 and Q.10" are compared by their question numbers; a book's
      // "Problem 2.1" and "Problem 2.45" are different problems (lesson 5.1 cites both), so the number keeps its dots
      const bare = /^\s*\d+[a-z]?\s*$/i.test(item.source.problem) ? [item.source.problem.trim().toLowerCase()] : [];
      const numbers = [
        ...bare,
        ...[...item.source.problem.matchAll(/\b(?:question|problem|q)\.?\s*(\d+(?:\.\d+)*[a-z]?(?:\([a-z0-9]+\))*)/gi)].map((m) => m[1].toLowerCase()),
      ];
      // the same PDF is linked with and without "www." (lessons 4.2 and 4.3 both used MIT 8.04 PS5 Problem 2): compare
      // URLs without the scheme and the www. prefix
      const url = item.source.url.replace(/^https?:\/\/(www\.)?/i, '').toLowerCase();
      const keys = (numbers.length ? numbers : [item.source.problem.toLowerCase().replace(/[^a-z0-9()]/g, '')]).map((n) => `${url} ${n}`);
      // one exam is often hosted at several URLs (a sibling course once cited two PDFs of PhysicsBowl 2018 for Q37):
      // also key on the competition, the year and the question number
      const exam = item.source.name.toLowerCase().replace(/[^a-z0-9]/g, '');
      for (const n of numbers) keys.push(`#${exam} ${item.source.year} ${n}`);
      // a book is cited as its PDF and as its HTML edition, under longer or shorter names (lessons 2.3 and 2.4 once
      // both used Lebl's Exercise 2.2.7): a dotted exercise number names one exercise of one book, so key it on the
      // author (the name up to its first comma) and the year
      const author = item.source.name.split(',')[0].toLowerCase().replace(/[^a-z0-9]/g, '');
      const dotted = [...item.source.problem.matchAll(/\bexercises?\s+(\d+(?:\.\d+)+(?::\d+)?[a-z]?)/gi)];
      for (const m of dotted) keys.push(`%${author} ${item.source.year} ${m[1].toLowerCase()}`);
      // a web page usually holds one problem, so a shared page URL is the same problem; a PDF holds a whole paper, and so
      // does a book's section page (Lebl, Trench): when the problem names a dotted exercise, the key above already
      // identifies it, and the page URL would wrongly merge two exercises of one section (lessons 1.2 and 1.3)
      if (!/\.pdf$/i.test(item.source.url) && !dotted.length) keys.push(`@${item.source.url.replace(/^https?:\/\/(www\.)?/i, '')}`);
      const other = keys.map((k) => seenSource.get(k)).find(Boolean);
      if (other) fail(w, `the same source problem as ${other}; a challenge problem is used once in the course`);
      for (const k of keys) seenSource.set(k, item.id);
    }
    if (item.diagram && !item.diagramAlt?.trim()) fail(w, 'a diagram needs diagramAlt (its accessible description)');
    if (item.diagram && /<script|on\w+=/i.test(item.diagram)) fail(w, 'the diagram SVG must not contain scripts or event handlers');
  }
}

/* ------------------------------------------------------------- chapter summaries */

const SUMMARY_SECTIONS = ['הרעיון הגדול', 'מה חייבים לזכור', 'טעויות נפוצות', 'איך פותרים', 'רשימת בדיקה לפני מבחן'];
const unfinished: string[] = [];
const chaptersWithLessons = [...new Set(lessons.map((l) => Number(l.id.split('.')[0])))].sort((a, b) => a - b);
for (const sm of summaries) {
  if (!chaptersWithLessons.includes(sm.chapter)) fail(sm.file, `chapter ${sm.chapter} has no written lessons`);
  const headings = [...sm.body.matchAll(/^## (.+)$/gm)].map((m) => m[1].trim());
  SUMMARY_SECTIONS.forEach((h, i) => {
    const at = headings.indexOf(h);
    if (at < 0) fail(sm.file, `missing the section "## ${h}"`);
    else if (at < headings.indexOf(SUMMARY_SECTIONS[i - 1] ?? h)) fail(sm.file, `"## ${h}" is out of order`);
  });
  for (const problem of mdxMathProblems(sm.body)) fail(sm.file, problem);
  for (const m of sm.body.matchAll(/<LessonLink\s+id="([^"]+)"(?:\s+anchor="([^"]+)")?/g)) {
    const target = lessonById.get(m[1]);
    if (!target) fail(sm.file, `<LessonLink id="${m[1]}">: lesson not written`);
    else if (m[2] && !target.body.includes(`id="${m[2]}"`)) fail(sm.file, `<LessonLink id="${m[1]}" anchor="${m[2]}">: no such id in the lesson`);
  }
}
for (const ch of chaptersWithLessons) {
  const done = summaries.some((sm) => sm.chapter === ch);
  for (const l of lessons.filter((x) => x.id.startsWith(`${ch}.`))) {
    const examples = (l.body.match(/<Example\b/g) ?? []).length;
    const missing = [examples < 6 && `${examples}/6 worked examples`, !workbookOf.has(l.id) && 'no workbook'].filter(Boolean);
    if (!missing.length) continue;
    if (done) fail(l.file, `chapter ${ch} has a summary, so the lesson needs 6 worked examples and a workbook: ${missing.join(', ')}`, true);
    else unfinished.push(`${l.id}: ${missing.join(', ')}`);
  }
}

/* ------------------------------------------------------------- glossary */

const texts = [
  ...lessons.map((l) => ({ where: l.file, text: l.body })),
  ...questions.map(({ q, file }) => ({ where: `${file} ${q.id}`, text: JSON.stringify(q) })),
  ...workbooks.map(({ file, data }) => ({ where: file, text: JSON.stringify(data) })),
  ...summaries.map((sm) => ({ where: sm.file, text: sm.body })),
];
/** A rejected phrase also matches in the definite form, where every word may take ה ("המטען האלמנטרי"). */
const rejectPattern = (bad: string) =>
  new RegExp(bad.trim().split(/\s+/).map((w) => `ה?${w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`).join('\\s+'));
for (const g of glossary) {
  for (const bad of g.reject ?? []) {
    const re = rejectPattern(bad);
    for (const t of texts) if (re.test(t.text)) fail(t.where, `"${bad}": the course spells this "${g.term}"`);
  }
}

/* ------------------------------------------------------------------ bidi */

/**
 * Bidi (CLAUDE.md, "Hebrew & RTL"): a "-" or "=" at the edge of an inline formula is a neutral character, and in
 * right-to-left text the bidi algorithm can carry it to the wrong side of the formula: "$-2\ \mathrm{eV}$" next to
 * Hebrew can display as "2 eV-". Inline math ($…$, never $$…$$; split as tex() splits it) whose TeX, trimmed, starts
 * with "-" or ends with "-" or "=" is flagged when the nearest character outside it on either side, on the same line
 * and skipping spaces and the ** of bold, is a Hebrew letter. A formula with no Hebrew neighbour (a choice that is
 * only "$-V_0<E<0$") is left alone, and so is a final "-" that is a subscript, a superscript or a command's argument
 * ("$\lambda_-$", "$\ket-$"): it is drawn inside the formula, not at its edge.
 */
const HEBREW = /[֐-׿]/;
function bidiProblems(text: string): string[] {
  const out: string[] = [];
  const parts = text.split(/(\$\$[^$]+\$\$|\$[^$]+\$)/g);
  parts.forEach((part, i) => {
    if (i % 2 === 0 || part.startsWith('$$')) return;
    const src = part.slice(1, -1).trim();
    const before = (parts[i - 1] ?? '').split('\n').at(-1)!.replace(/[\s*]+$/, '').at(-1) ?? '';
    const after = (parts[i + 1] ?? '').split('\n')[0].replace(/^[\s*]+/, '')[0] ?? '';
    if (!HEBREW.test(before) && !HEBREW.test(after)) return;
    if (src.startsWith('-')) {
      out.push(`inline math "${part}" starts with "-" next to Hebrew: put the formula in a form that starts with a symbol (name the quantity: "$E=-2\\ \\mathrm{eV}$", not "$-2\\ \\mathrm{eV}$") or move it to display math`);
    }
    const end = src.at(-1);
    if (end === '=' || (end === '-' && !/(?:[_^]|\\[a-zA-Z]+)\s*-$/.test(src))) {
      out.push(`inline math "${part}" ends with "${end}" next to Hebrew: complete the equation, say the "${end}" in Hebrew words, or move it to display math`);
    }
  });
  return out;
}
/** An MDX body: prose lines and "…" attributes (captions); $$ blocks, tex="…" cards and JSX expression props are not inline math. */
function mdxBidiProblems(body: string): string[] {
  const out: string[] = [];
  let inMath = false;
  body.split('\n').forEach((raw, i) => {
    if (raw.trim() === '$$') inMath = !inMath;
    if (inMath) return;
    const line = raw.replace(/=\{(?:[^{}]|\{[^{}]*\})*\}/g, '').replace(/\btex="[^"]*"/g, '');
    for (const p of bidiProblems(line)) out.push(`body line ${i + 1}: ${p}`);
  });
  return out;
}
for (const { file, data } of banks) {
  for (const q of data?.questions ?? []) {
    for (const [where, text] of texStrings(q, q.id)) for (const p of bidiProblems(text)) fail(`${file} ${q.id}`, `${where}: ${p}`);
  }
}
for (const m of misconceptions as unknown as { file: string; id: string; belief?: string; truth?: string; remedy?: { label?: string } }[]) {
  for (const [k, v] of [['belief', m.belief], ['truth', m.truth], ['remedy.label', m.remedy?.label]] as const) {
    if (typeof v === 'string') for (const p of bidiProblems(v)) fail(`${m.file} ${m.id}`, `${m.id}.${k}: ${p}`);
  }
}
for (const g of glossary as unknown as { file: string; id: string; definition?: string }[]) {
  if (typeof g.definition === 'string') for (const p of bidiProblems(g.definition)) fail(`${g.file} ${g.id}`, `${g.id}.definition: ${p}`);
}
for (const { file, data } of workbooks) {
  for (const item of [...(data?.practice ?? []), ...(data?.challenge ?? [])]) {
    const fields: [string, unknown][] = [['prompt', item.prompt], ['answer', item.answer], ...(item.solution ?? []).map((st, i): [string, unknown] => [`solution step ${i + 1}`, st.text])];
    for (const [k, v] of fields) if (typeof v === 'string') for (const p of bidiProblems(v)) fail(`${file} ${item.id}`, `${k}: ${p}`);
  }
}
for (const { file, body } of [...lessons, ...summaries.map((sm) => ({ file: sm.file, body: sm.body }))]) {
  for (const p of mdxBidiProblems(body)) fail(file, p);
}

/* --------------------------------------------------------------- report */

if (pending.length) {
  console.log(`lint-content: ${pending.length} exam part(s) wait for objectives of lessons not written yet:
`);
  for (const p of pending) console.log(`  • ${p}`);
  console.log('');
}
if (waitingRemedy.length && !onlyFile) {
  console.log(`lint-content: ${waitingRemedy.length} misconception remedies wait for a lesson to be written (they link to its practice group meanwhile):
`);
  for (const p of waitingRemedy) console.log(`  • ${p}`);
  console.log('');
}
if (unfinished.length && !onlyFile) {
  console.log(`lint-content: ${unfinished.length} lesson(s) in chapters without a summary still lack worked examples or a workbook:
`);
  for (const u of unfinished) console.log(`  • ${u}`);
  console.log('');
}
if (problems.length) {
  console.error(`lint-content: ${problems.length} problem(s)\n`);
  for (const p of problems) console.error(`  ✗ ${p}`);
  process.exit(1);
}
console.log(`lint-content: ok${onlyFile ? ` for ${onlyFile}` : ''} (${lessons.length} lessons, ${questions.length} questions, ${misconceptions.length} misconceptions, ${glossary.length} terms, ${videos.length} videos, ${workbooks.length} workbooks, ${summaries.length} chapter summaries)`);
