// Rubik's Cube solver v1 for make.fun rubiks-cube-solver-01-run-20261206.
//
// Own implementation of Herbert Kociemba's two-phase algorithm (the public
// algorithm the competition's RULES name, as in min2phase / Cube Explorer /
// kociemba / cubejs). Written from the algorithm's published description and
// the kit's own cube model (generator/subject/cube.mjs: facelet order and the
// 18 moves). No code is copied from the kit's baseline or starter. Built on
// our own v1 from run 20261129 (same solver core, local practice 634,497,
// final 633,416), extended here with three-axis search.
//
// How it works
//   Phase 1: IDA* search to the subgroup G1 = <U, D, R2, F2, L2, B2>, i.e.
//   all corners/edges oriented and the four middle-slice edges in the slice.
//   Guided by two pruning tables (twist+slice, flip+slice).
//   Phase 2: IDA* inside G1, guided by two pruning tables
//   (corner-permutation+slice+parity, edge-permutation+slice+parity).
//   The search counts nodes, never the clock, so two runs are byte-identical.
//   Budgets are per cube and fixed, so the 60 s wall is met by work, not time.
//   Three axes: the same search runs with U/D, F/D and R/L as the phase-1
//   axis (whole-cube rotations); a solution of a rotated cube maps back to
//   a solution of the original cube, and the shortest of the three wins.
//
// Edge over the house baseline (two-phase 1.0.0, first solution <= 22 moves):
//   the baseline stops at its first solution; this solver first secures a
//   solution (phase A, maxLength 22) and then spends fixed node budgets
//   looking for shorter ones (phase B, then one pass per extra axis).
//   Shorter solutions score strictly more: 200 + 800 * min(1, par/moves)^2.
//
// Node budgets (v1 for run 20261206): phase A 3,000,000 nodes, phase B
// 4,000,000 nodes per cube on the U/D axis; each extra axis 5,000,000 +
// 3,000,000 nodes. Tables take ~1 s to build once.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cube model
// Corners URF UFL ULB UBR DFR DLF DBL DRB (0..7); edges UR UF UL UB DR DF DL
// DB FR FL BL BR (0..11). Facelet string: faces U R F D L B, nine facelets
// each, row by row as seen from outside (Kociemba's order).

const FACES = 'URFDLB';
const fl = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;

const CORNER_FACELET: number[][] = [
  [fl('U', 9), fl('R', 1), fl('F', 3)],
  [fl('U', 7), fl('F', 1), fl('L', 3)],
  [fl('U', 1), fl('L', 1), fl('B', 3)],
  [fl('U', 3), fl('B', 1), fl('R', 3)],
  [fl('D', 3), fl('F', 9), fl('R', 7)],
  [fl('D', 1), fl('L', 9), fl('F', 7)],
  [fl('D', 7), fl('B', 9), fl('L', 7)],
  [fl('D', 9), fl('R', 9), fl('B', 7)],
];
const EDGE_FACELET: number[][] = [
  [fl('U', 6), fl('R', 2)],
  [fl('U', 8), fl('F', 2)],
  [fl('U', 4), fl('L', 2)],
  [fl('U', 2), fl('B', 2)],
  [fl('D', 6), fl('R', 8)],
  [fl('D', 2), fl('F', 8)],
  [fl('D', 4), fl('L', 8)],
  [fl('D', 8), fl('B', 8)],
  [fl('F', 6), fl('R', 4)],
  [fl('F', 4), fl('L', 6)],
  [fl('B', 6), fl('L', 4)],
  [fl('B', 4), fl('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// The six face turns as cubie permutations and orientation deltas. A move
// number is face * 3 + power: power 0 a quarter turn clockwise, 1 a half
// turn, 2 a counter-clockwise quarter turn. turn(m) applies the face turn
// (power + 1) times.
interface Turn { cp: number[]; co: number[]; ep: number[]; eo: number[] }
const BASIC: Turn[] = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

class Cube {
  cp: number[]; co: number[]; ep: number[]; eo: number[];
  constructor() {
    this.cp = [0, 1, 2, 3, 4, 5, 6, 7];
    this.co = [0, 0, 0, 0, 0, 0, 0, 0];
    this.ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    this.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  }
  cornerMultiply(m: Turn): Cube {
    const cp = new Array(8); const co = new Array(8);
    for (let to = 0; to < 8; to++) {
      const from = m.cp[to];
      cp[to] = this.cp[from];
      co[to] = (this.co[from] + m.co[to]) % 3;
    }
    this.cp = cp; this.co = co;
    return this;
  }
  edgeMultiply(m: Turn): Cube {
    const ep = new Array(12); const eo = new Array(12);
    for (let to = 0; to < 12; to++) {
      const from = m.ep[to];
      ep[to] = this.ep[from];
      eo[to] = (this.eo[from] + m.eo[to]) % 2;
    }
    this.ep = ep; this.eo = eo;
    return this;
  }
  turn(m: number): Cube {
    const face = BASIC[(m / 3) | 0];
    for (let k = 0; k <= m % 3; k++) this.cornerMultiply(face).edgeMultiply(face);
    return this;
  }
  apply(moves: number[]): Cube {
    for (const m of moves) this.turn(m);
    return this;
  }
  isSolved(): boolean {
    for (let i = 0; i < 8; i++) if (this.cp[i] !== i || this.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (this.ep[i] !== i || this.eo[i] !== 0) return false;
    return true;
  }
  toFacelets(): string {
    const out = new Array(54);
    for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
    for (let i = 0; i < 8; i++)
      for (let n = 0; n < 3; n++)
        out[CORNER_FACELET[i][(n + this.co[i]) % 3]] = CORNER_COLOR[this.cp[i]][n];
    for (let i = 0; i < 12; i++)
      for (let n = 0; n < 2; n++)
        out[EDGE_FACELET[i][(n + this.eo[i]) % 2]] = EDGE_COLOR[this.ep[i]][n];
    return out.join('');
  }
  static fromFacelets(s: string): Cube | null {
    if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
    for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
    const c = new Cube();
    const seenC = new Set<number>();
    for (let i = 0; i < 8; i++) {
      let ori = 0;
      while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
      if (ori === 3) return null;
      const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
      const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
      const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
      if (j < 0 || seenC.has(j)) return null;
      seenC.add(j);
      c.cp[i] = j;
      c.co[i] = ori;
    }
    const seenE = new Set<number>();
    for (let i = 0; i < 12; i++) {
      const a = s[EDGE_FACELET[i][0]];
      const b = s[EDGE_FACELET[i][1]];
      let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
      let o = 0;
      if (j < 0) {
        j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
        o = 1;
      }
      if (j < 0 || seenE.has(j)) return null;
      seenE.add(j);
      c.ep[i] = j;
      c.eo[i] = o;
    }
    if (c.toFacelets() !== s) return null;
    return c;
  }
}

const moveName = (m: number): string => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ---------------------------------------------------------------- coordinates
// A coordinate is a bijection between a part of the cube state and an
// integer. Permutation coordinates combine a combination rank (which
// positions hold the tracked cubies, colex order) with a Lehmer rank (their
// order). Twist/flip are plain base-3 / base-2 numbers of orientations.

const factorial = (n: number): number => { let r = 1; for (let i = 2; i <= n; i++) r *= i; return r; };
const cnk = (n: number, k: number): number => {
  if (n < k || k < 0) return 0;
  if (k > n / 2) k = n - k;
  let s = 1;
  for (let i = n, j = 1; i !== n - k; i--, j++) { s *= i; s /= j; }
  return s;
};

// Colex rank of the sorted positions p[0] < ... < p[k-1] chosen from 0..n-1.
const combRank = (p: number[]): number => {
  let r = 0;
  for (let i = 0; i < p.length; i++) r += cnk(p[i], i + 1);
  return r;
};
// Inverse: the k positions of colex rank r.
const combUnrank = (r: number, k: number, n: number): number[] => {
  const p = new Array(k);
  let rest = r;
  let top = n - 1;
  for (let i = k - 1; i >= 0; i--) {
    let c = top;
    while (cnk(c, i + 1) > rest) c--;
    p[i] = c;
    rest -= cnk(c, i + 1);
    top = c - 1;
  }
  return p;
};

// Lehmer rank of order[] (a permutation of k distinct values).
const lehmerRank = (order: number[]): number => {
  const k = order.length;
  const sorted = [...order].sort((a, b) => a - b);
  let r = 0;
  for (let i = 0; i < k; i++) {
    const idx = sorted.indexOf(order[i]);
    r += idx * factorial(k - 1 - i);
    sorted.splice(idx, 1);
  }
  return r;
};
// Inverse: the permutation of `values` with Lehmer rank r.
const lehmerUnrank = (r: number, values: number[]): number[] => {
  const pool = [...values].sort((a, b) => a - b);
  const out = new Array(values.length);
  let rest = r;
  for (let i = 0; i < values.length; i++) {
    const f = factorial(values.length - 1 - i);
    const idx = (rest / f) | 0;
    rest %= f;
    out[i] = pool[idx];
    pool.splice(idx, 1);
  }
  return out;
};

interface PermCoord {
  nPos: number; lo: number; hi: number; size: number;
  get(perm: number[]): number;
  set(perm: number[], idx: number): void;
}
// Permutation coordinate of the cubies lo..hi over nPos positions:
// index = combination rank * k! + Lehmer rank of their order. With
// fromEnd, the combination rank is taken on reversed positions, so the
// solved state (tracked cubies in the last positions) ranks 0.
function permCoord(nPos: number, lo: number, hi: number, fromEnd = false): PermCoord {
  const k = hi - lo + 1;
  const fact = factorial(k);
  const size = cnk(nPos, k) * fact;
  return {
    nPos, lo, hi, size,
    get(perm: number[]): number {
      const pos: number[] = []; const ord: number[] = [];
      for (let p = 0; p < nPos; p++) {
        if (perm[p] >= lo && perm[p] <= hi) { pos.push(p); ord.push(perm[p]); }
      }
      const ranked = fromEnd ? pos.map((p) => nPos - 1 - p).sort((a, b) => a - b) : pos;
      return combRank(ranked) * fact + lehmerRank(ord);
    },
    set(perm: number[], idx: number): void {
      const a = (idx / fact) | 0; const b = idx % fact;
      const ranked = combUnrank(a, k, nPos);
      const pos = fromEnd ? ranked.map((q) => nPos - 1 - q).sort((a, b) => a - b) : ranked;
      const ord = lehmerUnrank(b, Array.from({ length: k }, (_, i) => lo + i));
      for (let p = 0; p < nPos; p++) perm[p] = -1;
      for (let i = 0; i < k; i++) perm[pos[i]] = ord[i];
    },
  };
}

const twistCoord = {
  size: 2187,
  get(c: Cube): number { let v = 0; for (let i = 0; i <= 6; i++) v = 3 * v + c.co[i]; return v; },
  set(c: Cube, v: number): void {
    let parity = 0;
    for (let i = 6; i >= 0; i--) { const o = v % 3; v = (v / 3) | 0; c.co[i] = o; parity += o; }
    c.co[7] = (3 - (parity % 3)) % 3;
  },
};
const flipCoord = {
  size: 2048,
  get(c: Cube): number { let v = 0; for (let i = 0; i <= 10; i++) v = 2 * v + c.eo[i]; return v; },
  set(c: Cube, v: number): void {
    let parity = 0;
    for (let i = 10; i >= 0; i--) { const o = v % 2; v = (v / 2) | 0; c.eo[i] = o; parity += o; }
    c.eo[11] = (2 - (parity % 2)) % 2;
  },
};

// The coordinates the search uses.
const C_FRtoBR = permCoord(12, 8, 11, true); // slice edges, fromEnd: solved ranks 0
const C_URFtoDLF = permCoord(8, 0, 5);   // corners 0..5: 20160 = C(8,6) * 720
const C_URtoDF = permCoord(12, 0, 5);    // edges 0..5: full range C(12,6) * 720
// Inside G1 (phase 2) edges 0..5 stay in the eight U/D positions, so the
// URtoDF coordinate only takes 20160 values there (combination rank <= 27).
const N_URtoDF_G1 = 20160;
const C_URtoUL = permCoord(12, 0, 2);    // edges 0..2: 1320 = C(12,3) * 6
const C_UBtoDF = permCoord(12, 3, 5);    // edges 3..5: 1320 = C(12,3) * 6
// Phase 2 slice: permutation of the four slice edges among the slice
// positions (FR FL BL BR = positions 8..11), Lehmer rank 0..23.
const slice2Get = (c: Cube): number => lehmerRank([c.ep[8], c.ep[9], c.ep[10], c.ep[11]]);
const slice2Set = (c: Cube, s: number): void => {
  const ord = lehmerUnrank(s, [8, 9, 10, 11]);
  for (let i = 0; i < 4; i++) c.ep[8 + i] = ord[i];
};
// Corner parity: a quarter turn of any face flips it, a half turn keeps it.
const cornerParity = (c: Cube): number => {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (c.cp[j] > c.cp[i]) s++;
  return s % 2;
};

// ---------------------------------------------------------------- tables
const N_TWIST = 2187, N_FLIP = 2048, N_SLICE1 = 495, N_SLICE2 = 24;
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16]; // U U2 U' R2 F2 D D2 D' L2 B2
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;

// After a move of face f, the next move's face may not be f, nor the
// opposite face in the order U D, R L, F B (opposite faces commute, so only
// one order is ever needed). last = 6 means no previous move.
function nextMoves(last: number, moves: number[]): Int8Array {
  const out: number[] = [];
  for (const m of moves) {
    const f = (m / 3) | 0;
    if (last === 6 || (f !== last && f !== last - 3)) out.push(m);
  }
  return Int8Array.from(out);
}
const NEXT1 = Array.from({ length: 7 }, (_, last) => nextMoves(last, Array.from({ length: 18 }, (_, m) => m)));
const NEXT2 = Array.from({ length: 7 }, (_, last) => nextMoves(last, MOVES2));

interface Tables {
  twist: Int32Array; flip: Int32Array; frtobr: Int32Array;
  urftodlf: Int32Array; urtodf: Int32Array; urtoul: Int32Array; ubtodf: Int32Array;
  merge: Int32Array; slice2: Int8Array;
  prunTwist: Uint8Array; prunFlip: Uint8Array;
  prunCorner: Uint8Array; prunEdge: Uint8Array;
}

// Move table for one coordinate. For each value i the cube is set once,
// then each face is turned four times in a row (quarter, half, counter,
// back to the start), reading the coordinate after each of the first three
// turns: one set per value instead of eighteen.
function buildMoveTable(size: number, set: (c: Cube, i: number) => void, get: (c: Cube) => number): Int32Array {
  const t = new Int32Array(size * 18);
  const cube = new Cube();
  for (let i = 0; i < size; i++) {
    set(cube, i);
    for (let j = 0; j < 6; j++) {
      for (let k = 0; k < 3; k++) {
        cube.turn(j * 3);
        t[i * 18 + j * 3 + k] = get(cube);
      }
      cube.turn(j * 3); // fourth turn: back to the set state
    }
  }
  return t;
}

// Queue BFS pruning table: table[i] = fewest moves from 0 to i (255 = unseen).
function buildPruning(size: number, moves: number[], next: (i: number, m: number) => number): Uint8Array {
  const t = new Uint8Array(size).fill(255);
  const q = new Int32Array(size);
  let head = 0, tail = 0;
  t[0] = 0; q[tail++] = 0;
  while (head < tail) {
    const i = q[head++];
    const d = t[i] + 1;
    for (const m of moves) {
      const j = next(i, m);
      if (t[j] === 255) { t[j] = d; q[tail++] = j; }
    }
  }
  return t;
}

let T: Tables | null = null;
function initTables(): Tables {
  if (T) return T;
  const twist = buildMoveTable(N_TWIST,
    (c, i) => { twistCoord.set(c, i); }, (c) => twistCoord.get(c));
  const flip = buildMoveTable(N_FLIP,
    (c, i) => { flipCoord.set(c, i); }, (c) => flipCoord.get(c));
  const frtobr = buildMoveTable(C_FRtoBR.size,
    (c, i) => { C_FRtoBR.set(c.ep, i); }, (c) => C_FRtoBR.get(c.ep));
  const urftodlf = buildMoveTable(C_URFtoDLF.size,
    (c, i) => { C_URFtoDLF.set(c.cp, i); }, (c) => C_URFtoDLF.get(c.cp));
  // URtoDF is only ever read inside phase 2 (G1), where it takes 20160
  // values; the table is built for exactly those.
  const urtodf = buildMoveTable(N_URtoDF_G1,
    (c, i) => { C_URtoDF.set(c.ep, i); }, (c) => C_URtoDF.get(c.ep));
  const urtoul = buildMoveTable(C_URtoUL.size,
    (c, i) => { C_URtoUL.set(c.ep, i); }, (c) => C_URtoUL.get(c.ep));
  const ubtodf = buildMoveTable(C_UBtoDF.size,
    (c, i) => { C_UBtoDF.set(c.ep, i); }, (c) => C_UBtoDF.get(c.ep));
  // merge[(urtoul, ubtodf)] = urtodf at a phase-1 endpoint. Inside G1 both
  // halves are < 336 (three U/D edges among eight U/D positions), so the
  // table is 336 x 336; -1 marks a pair whose positions overlap.
  const merge = new Int32Array(336 * 336);
  {
    const a = new Cube(); const b = new Cube();
    for (let x = 0; x < 336; x++) {
      for (let y = 0; y < 336; y++) {
        C_URtoUL.set(a.ep, x);
        C_UBtoDF.set(b.ep, y);
        let bad = false;
        for (let i = 0; i < 12; i++) {
          if (a.ep[i] !== -1) {
            if (b.ep[i] !== -1) { bad = true; break; }
            b.ep[i] = a.ep[i];
          }
        }
        merge[x * 336 + y] = bad ? -1 : C_URtoDF.get(b.ep);
      }
    }
  }
  // Phase-2 slice table: 24 orders x the 10 phase-2 moves.
  const slice2 = new Int8Array(N_SLICE2 * 18);
  {
    const cube = new Cube();
    for (let s = 0; s < N_SLICE2; s++) {
      for (const m of MOVES2) {
        slice2Set(cube, s);
        cube.turn(m);
        slice2[s * 18 + m] = slice2Get(cube);
      }
    }
  }
  const all18 = Array.from({ length: 18 }, (_, m) => m);
  // Phase 1: slice1 = floor(FRtoBR / 24) (order part dropped).
  const prunTwist = buildPruning(N_TWIST * N_SLICE1, all18, (i, m) => {
    const slice = i % N_SLICE1; const tw = (i / N_SLICE1) | 0;
    return twist[tw * 18 + m] * N_SLICE1 + ((frtobr[slice * 24 * 18 + m] / 24) | 0);
  });
  const prunFlip = buildPruning(N_FLIP * N_SLICE1, all18, (i, m) => {
    const slice = i % N_SLICE1; const fl = (i / N_SLICE1) | 0;
    return flip[fl * 18 + m] * N_SLICE1 + ((frtobr[slice * 24 * 18 + m] / 24) | 0);
  });
  // Phase 2: (corner6, slice2, parity) and (edge6, slice2, parity).
  const flipParity = (p: number, m: number): number => (m % 3 === 1 ? p : 1 - p);
  const prunCorner = buildPruning(C_URFtoDLF.size * N_SLICE2 * 2, MOVES2, (i, m) => {
    const p = i % 2; const s = ((i / 2) | 0) % N_SLICE2; const c = ((i / (2 * N_SLICE2)) | 0);
    return (urftodlf[c * 18 + m] * N_SLICE2 + slice2[s * 18 + m]) * 2 + flipParity(p, m);
  });
  const prunEdge = buildPruning(N_URtoDF_G1 * N_SLICE2 * 2, MOVES2, (i, m) => {
    const p = i % 2; const s = ((i / 2) | 0) % N_SLICE2; const c = ((i / (2 * N_SLICE2)) | 0);
    return (urtodf[c * 18 + m] * N_SLICE2 + slice2[s * 18 + m]) * 2 + flipParity(p, m);
  });
  T = { twist, flip, frtobr, urftodlf, urtodf, urtoul, ubtodf, merge, slice2, prunTwist, prunFlip, prunCorner, prunEdge };
  return T;
}

// ---------------------------------------------------------------- rotations
// Whole-cube rotations, as 54-facelet permutations (perm[new] = old) derived
// from 3D cubie geometry and verified: each permutes a solved cube to
// uniform faces, and its fourth power is the identity. rotX tips the cube
// forward (F becomes U), rotZ rolls it left (R becomes U). A bare position
// permutation moves the centres, so it is NOT a cube state in the fixed
// frame (its edge parity is wrong: a rotation is not a face turn). The
// reorientation used here permutes positions and then relabels colours by
// the inverse face map, so the face that is now on top is called U and its
// centre is U: the result is a valid fixed-centre cube, the same physical
// cube read with a different face on top. Solving the reoriented cube and
// mapping the moves back through the inverse face map solves the original:
// if M' solves T(C) then T^-1 M' T solves C, and the conjugation of a face
// turn by a rotation is the face turn of the face T sends there, same power.
const ROT_X = [18, 19, 20, 21, 22, 23, 24, 25, 26, 15, 12, 9, 16, 13, 10, 17, 14, 11, 27, 28, 29, 30, 31, 32, 33, 34, 35, 53, 52, 51, 50, 49, 48, 47, 46, 45, 38, 41, 44, 37, 40, 43, 36, 39, 42, 8, 7, 6, 5, 4, 3, 2, 1, 0];
const ROT_Z = [11, 14, 17, 10, 13, 16, 9, 12, 15, 29, 32, 35, 28, 31, 34, 27, 30, 33, 20, 23, 26, 19, 22, 25, 18, 21, 24, 38, 41, 44, 37, 40, 43, 36, 39, 42, 2, 5, 8, 1, 4, 7, 0, 3, 6, 51, 48, 45, 52, 49, 46, 53, 50, 47];
// Colour relabels after the position permutation (indexed by FACES):
// X: the rotated U face holds old-F stickers (F->U), R stays R, F holds
// old-D (D->F), D holds old-B (B->D), L stays L, B holds old-U (U->B).
// Z: U holds old-R (R->U), R holds old-D (D->R), F stays F, D holds old-L
// (L->D), L holds old-U (U->L), B stays B.
const RELABEL_X = ['B', 'R', 'U', 'F', 'L', 'D'];
const RELABEL_Z = ['L', 'U', 'F', 'R', 'D', 'B'];
// Inverse face maps for the move mapping above, as face indices into FACES
// (U=0 R=1 F=2 D=3 L=4 B=5): a move on face f of the reoriented cube becomes
// a move on face MAP[f] of the original cube, same power.
const MAP_X = [2, 1, 3, 5, 4, 0]; // U->F F->D D->B B->U R->R L->L
const MAP_Z = [1, 3, 2, 4, 0, 5]; // U->R R->D D->L L->U F->F B->B

function rotateCube(cube: Cube, perm: number[], relabel: string[]): Cube | null {
  const s = cube.toFacelets();
  const out = new Array(54);
  for (let j = 0; j < 54; j++) out[j] = relabel[FACES.indexOf(s[perm[j]])];
  return Cube.fromFacelets(out.join(''));
}
function mapMoves(moves: number[], faceMap: number[]): number[] {
  return moves.map((m) => faceMap[(m / 3) | 0] * 3 + (m % 3));
}
// Replay check: a mapped-back axis solution must solve the original cube;
// a mapping error is caught here, never shipped.
function solves(cube: Cube, moves: number[]): boolean {
  const check = Cube.fromFacelets(cube.toFacelets());
  if (check === null) return false;
  check.apply(moves);
  return check.isSolved();
}

// ---------------------------------------------------------------- the search
// Phase 1 by iterative deepening over d1 (from the heuristic lower bound
// upward); for every phase-1 endpoint, phase 2 by iterative deepening over
// d2. The best total found wins. Node-budgeted and clock-free, hence
// deterministic. `stopAtFirst` ends the search at the first solution found.

const PHASE_A_NODES = 3_000_000; // phase A: secure a first solution (<= 22)
const PHASE_B_NODES = 4_000_000; // phase B: look for a shorter one

interface SolveResult { moves: number[] | null; nodes: number }

function solveCube(cube: Cube, maxLen: number, nodeCap: number, stopAtFirst: boolean): SolveResult {
  const t = initTables();
  const flip0 = flipCoord.get(cube);
  const twist0 = twistCoord.get(cube);
  const frtobr0 = C_FRtoBR.get(cube.ep);
  const slice0 = (frtobr0 / 24) | 0;
  const parity0 = cornerParity(cube);
  const urftodlf0 = C_URFtoDLF.get(cube.cp);
  const urtoul0 = C_URtoUL.get(cube.ep);
  const ubtodf0 = C_UBtoDF.get(cube.ep);

  const path = new Int8Array(64);
  let best: number[] | null = null;
  let bestLen = maxLen + 1;
  let spent = 0;
  let stop = false;

  const dist1 = (flip: number, twist: number, slice: number): number =>
    Math.max(t.prunFlip[N_SLICE1 * flip + slice], t.prunTwist[N_SLICE1 * twist + slice]);
  const dist2 = (urtodf: number, urftodlf: number, s2: number, parity: number): number =>
    Math.max(
      t.prunEdge[(urtodf * N_SLICE2 + s2) * 2 + parity],
      t.prunCorner[(urftodlf * N_SLICE2 + s2) * 2 + parity],
    );

  function phase2(depth: number, togo: number, urtodf: number, urftodlf: number, s2: number, parity: number, last: number): boolean {
    if (++spent > nodeCap) { stop = true; return false; }
    if (togo === 0) return dist2(urtodf, urftodlf, s2, parity) === 0;
    if (dist2(urtodf, urftodlf, s2, parity) > togo) return false;
    const next = NEXT2[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      if (phase2(depth + 1, togo - 1,
        t.urtodf[urtodf * 18 + m], t.urftodlf[urftodlf * 18 + m],
        t.slice2[s2 * 18 + m], m % 3 === 1 ? parity : 1 - parity, (m / 3) | 0)) return true;
      if (stop) return false;
    }
    return false;
  }

  function startPhase2(d1: number): void {
    // Replay the phase-1 path to the endpoint's phase-2 coordinates.
    let urftodlf = urftodlf0;
    let frtobr = frtobr0;
    let parity = parity0;
    let urtoul = urtoul0;
    let ubtodf = ubtodf0;
    for (let i = 0; i < d1; i++) {
      const m = path[i];
      urftodlf = t.urftodlf[urftodlf * 18 + m];
      frtobr = t.frtobr[frtobr * 18 + m];
      parity = m % 3 === 1 ? parity : 1 - parity;
      urtoul = t.urtoul[urtoul * 18 + m];
      ubtodf = t.ubtodf[ubtodf * 18 + m];
    }
    const urtodf = t.merge[urtoul * 336 + ubtodf];
    const s2 = frtobr % 24;
    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    const d2min = dist2(urtodf, urftodlf, s2, parity);
    for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
      if (phase2(d1, d2, urtodf, urftodlf, s2, parity, last)) {
        best = Array.from(path.subarray(0, d1 + d2));
        bestLen = d1 + d2;
        if (stopAtFirst) stop = true;
        return;
      }
      if (stop) return;
    }
  }

  function phase1(depth: number, togo: number, flip: number, twist: number, slice: number, urtoul: number, ubtodf: number, last: number): void {
    if (++spent > nodeCap) { stop = true; return; }
    if (togo === 0) {
      // Endpoint in G1, unless its last move already belongs to phase 2
      // (that solution is found again with a shorter phase 1).
      if (dist1(flip, twist, slice) === 0 && (depth === 0 || !IN_MOVES2[path[depth - 1]])) startPhase2(depth);
      return;
    }
    if (dist1(flip, twist, slice) > togo) return;
    const next = NEXT1[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      phase1(depth + 1, togo - 1,
        t.flip[flip * 18 + m], t.twist[twist * 18 + m],
        (t.frtobr[slice * 24 * 18 + m] / 24) | 0,
        t.urtoul[urtoul * 18 + m], t.ubtodf[ubtodf * 18 + m], (m / 3) | 0);
      if (stop) return;
    }
  }

  const d1min = dist1(flip0, twist0, slice0);
  for (let d1 = d1min; d1 < bestLen && !stop; d1++) {
    phase1(0, d1, flip0, twist0, slice0, urtoul0, ubtodf0, 6);
  }
  return { moves: best, nodes: Math.min(spent, nodeCap) };
}

// One cube: secure a solution on the U/D axis, then spend fixed budgets
// shortening it, then try the other two axes (F/D and R/L as the phase-1
// axis): a solution of the rotated cube maps back to a solution of this
// cube, and the shortest of the three axes wins. All budgets are node
// counts, never the clock, so two runs are byte-identical.
const AXIS_NODES_A = 5_000_000; // per extra axis: first shorter solution
const AXIS_NODES_B = 3_000_000; // per extra axis: shorten it further

function solveOne(cube: Cube): number[] {
  const first = solveCube(cube, 22, PHASE_A_NODES, true);
  if (first.moves === null) {
    // Should not happen for a 16-18 move scramble (first solutions take
    // ~0.01-1.2M nodes on practice); one wider retry, then an empty answer.
    const retry = solveCube(cube, 24, 16_000_000, true);
    if (retry.moves !== null) return retry.moves;
    return [];
  }
  let best = first.moves;
  if (best.length > 0) {
    const shorter = solveCube(cube, best.length - 1, PHASE_B_NODES, false);
    if (shorter.moves !== null) best = shorter.moves;
  }
  for (const [perm, faceMap, relabel] of [[ROT_X, MAP_X, RELABEL_X], [ROT_Z, MAP_Z, RELABEL_Z]] as const) {
    if (best.length <= 1) break;
    const rotated = rotateCube(cube, perm, relabel);
    if (rotated === null) continue;
    const firstShorter = solveCube(rotated, best.length - 1, AXIS_NODES_A, true);
    if (firstShorter.moves === null) continue;
    let axisBest = mapMoves(firstShorter.moves, faceMap);
    if (!solves(cube, axisBest)) continue; // rotation mapping must verify
    const shorter = solveCube(rotated, axisBest.length - 1, AXIS_NODES_B, false);
    if (shorter.moves !== null) {
      const mapped = mapMoves(shorter.moves, faceMap);
      if (mapped.length < axisBest.length && solves(cube, mapped)) axisBest = mapped;
    }
    if (axisBest.length < best.length) best = axisBest;
  }
  return best;
}

// ---------------------------------------------------------------- driver
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

initTables();
for (const id of readdirSync(I).sort()) {
  let moves: number[] = [];
  try {
    const cube = Cube.fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
    if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
    moves = solveOne(cube);
  } catch {
    moves = []; // answered in format (0 points) rather than losing the run
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
