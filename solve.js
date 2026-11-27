// Fast drop-in for makefun-diff 1.0.0: run(input) returns makefun-diff's own
// patch of { old, new }, byte for byte, faster.
//
// The answer is identical by construction, not by approximation:
//  * lines are cut after every "\n" exactly as the reference does, and
//    interned to integer ids (a line is its text plus whether it ends in
//    "\n", so "x\n" and a trailing "x" are different lines);
//  * the common prefix, then the common suffix of what is left, are kept;
//  * between them Myers's greedy search runs with the reference's exact
//    rules: on each diagonal the furthest-reaching path, deletion preferred
//    over insertion on a tie, never past either text's end, no edge pruning,
//    every run of equal lines followed to its end, diagonals scanned from
//    -d to d and the first path to reach both ends wins;
//  * the V rows are kept compactly (row d holds d+1 entries, index i for
//    diagonal k = 2i-d, so a step's two predecessors are the row above at
//    i-1 and i) and the path is rebuilt by walking them back down with the
//    same candidate rule, so the edit script is the same one the
//    reference's linked path objects record; a dead diagonal is stored as
//    DEAD, a value no live furthest point can reach, so the same tests that
//    reject a move past either text's end reject it too;
//  * each text's middle slice is copied once with a sentinel past its end
//    (a value no real line id takes, different for the two texts), so the
//    run of equal lines needs no bounds test: it stops at the sentinel;
//  * the patch is built with the reference's hunk rules (3 context lines,
//    runs at most 6 kept lines apart share a hunk, deletions before
//    insertions, "%" after a final line with no newline, identical texts
//    the first line alone).
// No work is shared between cases: every run() call interns afresh.

const KEEP = 0;
const DEL = 1;
const INS = 2;
/** A furthest point no live path reaches: past either text's end. */
const DEAD = 1 << 30;

/** Number of lines in a text, as the reference tokenizes it. */
function countLines(text) {
  let n = 0;
  let i = text.indexOf('\n');
  while (i !== -1) { n++; i = text.indexOf('\n', i + 1); }
  if (text.length > 0 && !text.endsWith('\n')) n++;
  return n;
}

/**
 * A text's lines: codes (integer ids of the line, text plus newline-ness),
 * parts (the text split on "\n") and nl (1 when the line ends in "\n").
 * Lines are interned through the map shared by both texts of one case.
 */
function tokenize(text, intern) {
  const parts = text.split('\n');
  const last = parts.length - 1;
  const hasLast = parts[last] !== '';
  const n = last + (hasLast ? 1 : 0);
  const codes = new Int32Array(n);
  const nl = new Uint8Array(n);
  for (let i = 0; i < last; i++) {
    let id = intern.get(parts[i]);
    if (id === undefined) { id = intern.size; intern.set(parts[i], id); }
    codes[i] = id * 2 + 1;
    nl[i] = 1;
  }
  if (hasLast) {
    let id = intern.get(parts[last]);
    if (id === undefined) { id = intern.size; intern.set(parts[last], id); }
    codes[last] = id * 2;
  }
  return { codes, parts, nl, n };
}

/**
 * Myers's greedy search over the middle slices a[ao..ao+n) into
 * b[bo..bo+m), after the reference's rule. Returns the edit runs as
 * [kind, count] pairs, kind KEEP/DEL/INS, in order, covering the middle
 * region exactly. sentA/sentB are the two sentinels, past the codes' range.
 */
function myers(a, b, ao, bo, n, m, sentA, sentB) {
  if (n === 0 && m === 0) return [];
  // The middle slices, each with its sentinel past its end.
  const am = new Int32Array(n + 1);
  am.set(a.subarray(ao, ao + n));
  am[n] = sentA;
  const bm = new Int32Array(m + 1);
  bm.set(b.subarray(bo, bo + m));
  bm[m] = sentB;

  const rows = [];
  // d = 0: the opening run of equal lines.
  let x = 0;
  let y = 0;
  while (am[x] === bm[y]) { x++; y++; }
  const row0 = new Int32Array(1);
  row0[0] = x;
  rows.push(row0);
  if (x === n && y === m) return [];

  let D = -1;
  let iStar = 0;
  const maxD = n + m;
  outer: for (let d = 1; d <= maxD; d++) {
    const pv = rows[d - 1];
    const cur = new Int32Array(d + 1);
    // i = 0, diagonal k = -d: an insertion only, from pv[0].
    {
      const k = -d;
      const v = pv[0];
      if (v - k <= m) {
        x = v;
        y = x - k;
        while (am[x] === bm[y]) { x++; y++; }
        cur[0] = x;
        if (x === n && y === m) { D = d; iStar = 0; break outer; }
      } else cur[0] = DEAD;
    }
    // i = 1..d-1: both predecessors, pv[i-1] (a deletion) and pv[i].
    for (let i = 1; i < d; i++) {
      const k = 2 * i - d;
      const v0 = pv[i - 1];
      const v1 = pv[i];
      const delX = v0 < n ? v0 + 1 : -1;
      const insX = v1 - k <= m ? v1 : -1;
      if (delX < 0 && insX < 0) { cur[i] = DEAD; continue; }
      x = delX >= insX ? delX : insX;
      y = x - k;
      while (am[x] === bm[y]) { x++; y++; }
      cur[i] = x;
      if (x === n && y === m) { D = d; iStar = i; break outer; }
    }
    // i = d, diagonal k = d: a deletion only, from pv[d-1].
    {
      const k = d;
      const v = pv[d - 1];
      if (v < n) {
        x = v + 1;
        y = x - k;
        while (am[x] === bm[y]) { x++; y++; }
        cur[d] = x;
        if (x === n && y === m) { D = d; iStar = d; break outer; }
      } else cur[d] = DEAD;
    }
    rows.push(cur);
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');

  // Walk the stored rows back down from (D, iStar): at each step the
  // edit's landing point comes from the same candidate rule, the run of
  // equal lines before it is the snake, and the step before the edit is
  // the previous row's furthest point on the diagonal it came from.
  const rk = [];
  const rc = [];
  x = n;
  y = m;
  let k = 2 * iStar - D;
  let i = iStar;
  for (let d = D; d >= 1; d--) {
    const pv = rows[d - 1];
    let delX = -1;
    if (i >= 1) {
      const v = pv[i - 1];
      if (v < n) delX = v + 1;
    }
    let insX = -1;
    if (i <= d - 1) {
      const v = pv[i];
      if (v - k <= m) insX = v;
    }
    const isDel = delX >= 0 && (insX < 0 || delX >= insX);
    const x0 = isDel ? delX : insX;
    const y0 = x0 - k;
    const snake = x - x0;
    if (snake > 0) { rk.push(KEEP); rc.push(snake); }
    rk.push(isDel ? DEL : INS);
    rc.push(1);
    if (isDel) { x = x0 - 1; y = y0; k = k - 1; i = i - 1; }
    else { x = x0; y = y0 - 1; k = k + 1; }
  }
  if (x > 0) { rk.push(KEEP); rc.push(x); }

  // Reverse, merging runs of one kind, as the reference's path does.
  const runs = [];
  for (let r = rk.length - 1; r >= 0; r--) {
    const kind = rk[r];
    const count = rc[r];
    const lastRun = runs[runs.length - 1];
    if (lastRun !== undefined && lastRun[0] === kind) lastRun[1] += count;
    else runs.push([kind, count]);
  }
  return runs;
}

/** A line as the patch writes it: op, the line, and "%" when it had no newline. */
function written(op, parts, nl, i) {
  return nl[i] ? op + parts[i] + '\n' : op + parts[i] + '\n%\n';
}

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const oldText = input.old;
  const newText = input.new;
  if (oldText === newText) {
    const n = countLines(oldText);
    return `makefun-diff/1 old=${n} new=${n} hunks=0 deleted=0 inserted=0\n`;
  }
  const intern = new Map();
  const A = tokenize(oldText, intern);
  const B = tokenize(newText, intern);
  const a = A.codes;
  const b = B.codes;
  const n = A.n;
  const m = B.n;

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  const preMax = n < m ? n : m;
  while (prefix < preMax && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  const sufMax = Math.min(n - prefix, m - prefix);
  while (suffix < sufMax && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;

  // Sentinels past every real line id, different for the two texts.
  const sentA = intern.size * 2 + 1;
  const sentB = intern.size * 2 + 2;
  const runs = [];
  if (prefix > 0) runs.push([KEEP, prefix]);
  runs.push(...myers(a, b, prefix, prefix, n - prefix - suffix, m - prefix - suffix, sentA, sentB));
  if (suffix > 0) runs.push([KEEP, suffix]);

  // The change runs: each a stretch of deletions and insertions between
  // two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    const kind = r[0];
    const count = r[1];
    if (kind === KEEP) { o += count; p += count; continue; }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (kind === DEL) { c.dels += count; o += count; deleted += count; }
    else { c.ins += count; p += count; inserted += count; }
  }

  // The hunks: change runs at most 2 * 3 kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 6) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  const Ap = A.parts;
  const An = A.nl;
  const Bp = B.parts;
  const Bn = B.nl;
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - 3);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(3, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', Ap, An, at));
      for (let i = 0; i < c.dels; i++) out.push(written('-', Ap, An, c.o + i));
      for (let i = 0; i < c.ins; i++) out.push(written('+', Bp, Bn, c.p + i));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', Ap, An, at));
  }
  return out.join('');
}
