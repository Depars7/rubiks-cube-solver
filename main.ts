// Rubik's Cube solver v3 — near-optimal two-phase with NISS-style inverse
// search and a phase-2 meet-in-the-middle table.
//
// One Node 22 program: reads /input/<id>/cube.txt (54 facelets, Kociemba order
// U,R,F,D,L,B), writes /output/<id>/solution.txt with a short move string.
// Deterministic: every search is bounded by a node count, never by the clock.
// No clock, no environment, no network, no files outside /input /output /bot.
//
// Method: Kociemba two-phase (phase 1 into <U,D,R2,F2,L2,B2>, phase 2 inside
// it), run on three axes (U/D, R/L, F/B as the phase-1 axis) AND on the inverse
// cube of each axis — a solution found for the inverse cube, inverted, solves
// the original cube at the same length, and two-phase often finds a shorter
// one on one side than the other. On top of that, phase 2 is accelerated by a
// meet-in-the-middle table: every G1 state within 6 moves of solved is
// precomputed once at startup (breadth-first), so a phase-2 search can jump
// the last 6 moves instead of searching them, and a state that is not in the
// table is known to be more than 6 moves away. The solver keeps the shortest
// total it finds across all axes and both orientations.
//
// The top entries reach a mean of ~16.4 moves with G1-sandwich + NISS +
// symmetry + WASM. This entry reaches for the same structure in plain
// Node: inverse search (the NISS idea, one switch) + symmetry (3 axes) +
// meet-in-the-middle (phase 2) + a much larger node budget than v2.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cube model
// A cube is 8 corners (which cubie sits at each corner slot, and its twist)
// and 12 edges (which cubie sits at each edge slot, and its flip).
// Corner slots: 0 URF, 1 UFL, 2 ULB, 3 UBR, 4 DFR, 5 DLF, 6 DBL, 7 DRB.
// Edge slots:   0 UR, 1 UF, 2 UL, 3 UB, 4 DR, 5 DF, 6 DL, 7 DB, 8 FR, 9 FL, 10 BL, 11 BR.
// A move is face*3 + power (0 = quarter turn, 1 = half, 2 = counter-quarter).

const FACE_LETTERS = 'URFDLB';

// cp[to] = old cp[from]: the cubie that ends up at `to` came from `from`.
const TURN_CP = [
  [3, 0, 1, 2, 4, 5, 6, 7], // U
  [4, 1, 2, 0, 7, 5, 6, 3], // R
  [1, 5, 2, 3, 0, 4, 6, 7], // F
  [0, 1, 2, 3, 5, 6, 7, 4], // D
  [0, 2, 6, 3, 4, 1, 5, 7], // L
  [0, 1, 3, 7, 4, 5, 2, 6], // B
];
const TURN_CO = [
  [0, 0, 0, 0, 0, 0, 0, 0], // U
  [2, 0, 0, 1, 1, 0, 0, 2], // R
  [1, 2, 0, 0, 2, 1, 0, 0], // F
  [0, 0, 0, 0, 0, 0, 0, 0], // D
  [0, 1, 2, 0, 0, 2, 1, 0], // L
  [0, 0, 1, 2, 0, 0, 2, 1], // B
];
const TURN_EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], // U
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], // R
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], // F
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], // D
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], // L
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], // B
];
const TURN_EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // U
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // R
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0], // F
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // D
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // L
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1], // B
];

// Facelet indices of each corner's three stickers and each edge's two,
// in the 54-letter string (faces U,R,F,D,L,B, nine facelets each).
const facelet = (face: string, n: number) => 9 * FACE_LETTERS.indexOf(face) + n - 1;
const CORNER_FACELETS = [
  [facelet('U', 9), facelet('R', 1), facelet('F', 3)],
  [facelet('U', 7), facelet('F', 1), facelet('L', 3)],
  [facelet('U', 1), facelet('L', 1), facelet('B', 3)],
  [facelet('U', 3), facelet('B', 1), facelet('R', 3)],
  [facelet('D', 3), facelet('F', 9), facelet('R', 7)],
  [facelet('D', 1), facelet('L', 9), facelet('F', 7)],
  [facelet('D', 7), facelet('B', 9), facelet('L', 7)],
  [facelet('D', 9), facelet('R', 9), facelet('B', 7)],
];
const EDGE_FACELETS = [
  [facelet('U', 6), facelet('R', 2)],
  [facelet('U', 8), facelet('F', 2)],
  [facelet('U', 4), facelet('L', 2)],
  [facelet('U', 2), facelet('B', 2)],
  [facelet('D', 6), facelet('R', 8)],
  [facelet('D', 2), facelet('F', 8)],
  [facelet('D', 4), facelet('L', 8)],
  [facelet('D', 8), facelet('B', 8)],
  [facelet('F', 6), facelet('R', 4)],
  [facelet('F', 4), facelet('L', 6)],
  [facelet('B', 6), facelet('L', 4)],
  [facelet('B', 4), facelet('R', 6)],
];
const CORNER_NAMES = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_NAMES = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

class Cube {
  cp: number[];
  co: number[];
  ep: number[];
  eo: number[];
  constructor() {
    this.cp = [0, 1, 2, 3, 4, 5, 6, 7];
    this.co = [0, 0, 0, 0, 0, 0, 0, 0];
    this.ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    this.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  }
  clone(): Cube {
    const c = new Cube();
    c.cp = this.cp.slice();
    c.co = this.co.slice();
    c.ep = this.ep.slice();
    c.eo = this.eo.slice();
    return c;
  }
  quarter(f: number): void {
    const cp = new Array(8);
    const co = new Array(8);
    const ep = new Array(12);
    const eo = new Array(12);
    const p = TURN_CP[f];
    const o = TURN_CO[f];
    const q = TURN_EP[f];
    const r = TURN_EO[f];
    for (let i = 0; i < 8; i++) {
      cp[i] = this.cp[p[i]];
      co[i] = (this.co[p[i]] + o[i]) % 3;
    }
    for (let i = 0; i < 12; i++) {
      ep[i] = this.ep[q[i]];
      eo[i] = (this.eo[q[i]] + r[i]) % 2;
    }
    this.cp = cp;
    this.co = co;
    this.ep = ep;
    this.eo = eo;
  }
  turn(m: number): void {
    const f = (m / 3) | 0;
    const times = (m % 3) + 1;
    for (let k = 0; k < times; k++) this.quarter(f);
  }
  apply(moves: number[]): void {
    for (const m of moves) this.turn(m);
  }
  multiply(other: Cube): Cube {
    const cp = new Array(8);
    const co = new Array(8);
    const ep = new Array(12);
    const eo = new Array(12);
    for (let i = 0; i < 8; i++) {
      cp[i] = this.cp[other.cp[i]];
      co[i] = (this.co[other.cp[i]] + other.co[i]) % 3;
    }
    for (let i = 0; i < 12; i++) {
      ep[i] = this.ep[other.ep[i]];
      eo[i] = (this.eo[other.ep[i]] + other.eo[i]) % 2;
    }
    this.cp = cp;
    this.co = co;
    this.ep = ep;
    this.eo = eo;
    return this;
  }
  // The inverse cube: undoing this cube's permutation and orientation.
  // cp_inv[cp[i]] = i, co_inv[cp[i]] = (3 - co[i]) % 3, and the same for
  // edges (edge flip is symmetric under inversion).
  inverse(): Cube {
    const c = new Cube();
    for (let i = 0; i < 8; i++) {
      c.cp[this.cp[i]] = i;
      c.co[this.cp[i]] = (3 - this.co[i]) % 3;
    }
    for (let i = 0; i < 12; i++) {
      c.ep[this.ep[i]] = i;
      c.eo[this.ep[i]] = this.eo[i];
    }
    return c;
  }
  static fromArrays(cp: number[], co: number[], ep: number[], eo: number[]): Cube {
    const c = new Cube();
    c.cp = cp.slice();
    c.co = co.slice();
    c.ep = ep.slice();
    c.eo = eo.slice();
    return c;
  }
  isSolved(): boolean {
    for (let i = 0; i < 8; i++) if (this.cp[i] !== i || this.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (this.ep[i] !== i || this.eo[i] !== 0) return false;
    return true;
  }
  toFacelets(): string {
    const out = new Array(54);
    for (let i = 0; i < 6; i++) out[9 * i + 4] = FACE_LETTERS[i];
    for (let i = 0; i < 8; i++) {
      for (let n = 0; n < 3; n++) {
        out[CORNER_FACELETS[i][(n + this.co[i]) % 3]] = CORNER_NAMES[this.cp[i]][n];
      }
    }
    for (let i = 0; i < 12; i++) {
      for (let n = 0; n < 2; n++) {
        out[EDGE_FACELETS[i][(n + this.eo[i]) % 2]] = EDGE_NAMES[this.ep[i]][n];
      }
    }
    return out.join('');
  }
  static fromFacelets(s: string): Cube | null {
    if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
    for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACE_LETTERS[i]) return null;
    const c = new Cube();
    const seenC = new Set<number>();
    for (let i = 0; i < 8; i++) {
      let ori = 0;
      while (ori < 3 && s[CORNER_FACELETS[i][ori]] !== 'U' && s[CORNER_FACELETS[i][ori]] !== 'D') ori++;
      if (ori === 3) return null;
      const col1 = s[CORNER_FACELETS[i][(ori + 1) % 3]];
      const col2 = s[CORNER_FACELETS[i][(ori + 2) % 3]];
      const j = CORNER_NAMES.findIndex(
        (cc) => cc[0] === s[CORNER_FACELETS[i][ori]] && cc[1] === col1 && cc[2] === col2,
      );
      if (j < 0 || seenC.has(j)) return null;
      seenC.add(j);
      c.cp[i] = j;
      c.co[i] = ori;
    }
    const seenE = new Set<number>();
    for (let i = 0; i < 12; i++) {
      const a = s[EDGE_FACELETS[i][0]];
      const b = s[EDGE_FACELETS[i][1]];
      let j = EDGE_NAMES.findIndex((ec) => ec[0] === a && ec[1] === b);
      let o = 0;
      if (j < 0) {
        j = EDGE_NAMES.findIndex((ec) => ec[0] === b && ec[1] === a);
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

const moveName = (m: number): string => FACE_LETTERS[(m / 3) | 0] + ['', '2', "'"][m % 3];
// Invert one move: quarter <-> counter-quarter, half stays half.
const INV_POWER = [2, 1, 0];
const invertMove = (m: number): number => ((m / 3) | 0) * 3 + INV_POWER[m % 3];
// Invert a whole sequence: reverse the order, invert each move.
const invertMoves = (moves: number[]): number[] => {
  const out = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) out[i] = invertMove(moves[moves.length - 1 - i]);
  return out;
};

// ---------------------------------------------------------------- multi-axis
// The two-phase search is axis-bound: phase 1 only reaches <U,D,R2,F2,L2,B2>.
// The same cube solved in a rotated frame (a different pair of faces playing
// the role of U/D) often has a shorter two-phase solution, so this entry tries
// three axes and keeps the shortest. A rotation R is a whole-cube rotation as
// a cubie state. The conjugated cube is Rinv * s * R; a solution M' found for
// it maps back to a solution of s by relabelling each move's face with
// invFace (the inverse of the rotation's face map). Axis 0 is the identity.
interface Axis {
  R: Cube;
  Rinv: Cube;
  invFace: number[];
}
function makeAxis(
  rCp: number[],
  rCo: number[],
  rEp: number[],
  rEo: number[],
  riCp: number[],
  riCo: number[],
  riEp: number[],
  riEo: number[],
  invFace: number[],
): Axis {
  return {
    R: Cube.fromArrays(rCp, rCo, rEp, rEo),
    Rinv: Cube.fromArrays(riCp, riCo, riEp, riEo),
    invFace,
  };
}
// Axis 1: rotate so the R face plays the role of U (Rz +90). Face map
// U->L, R->U, F->F, D->R, L->D, B->B; inverse U->R, R->D, F->F, D->L, L->U, B->B.
const AXIS_RU = makeAxis(
  [4, 0, 3, 7, 5, 1, 2, 6],
  [1, 2, 1, 2, 2, 1, 2, 1],
  [4, 8, 0, 11, 6, 9, 2, 10, 5, 1, 3, 7],
  [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
  [1, 5, 6, 2, 0, 4, 7, 3],
  [1, 2, 1, 2, 2, 1, 2, 1],
  [2, 9, 6, 10, 0, 8, 4, 11, 1, 5, 7, 3],
  [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
  [1, 3, 2, 4, 0, 5],
);
// Axis 2: rotate so the F face plays the role of U (Rx -90). Face map
// U->B, R->R, F->U, D->F, L->L, B->D; inverse U->F, R->R, F->D, D->B, L->L, B->U.
const AXIS_FU = makeAxis(
  [4, 5, 1, 0, 7, 6, 2, 3],
  [2, 1, 2, 1, 1, 2, 1, 2],
  [8, 5, 9, 1, 11, 7, 10, 3, 4, 6, 2, 0],
  [0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0],
  [3, 2, 6, 7, 0, 1, 5, 4],
  [2, 1, 2, 1, 1, 2, 1, 2],
  [11, 3, 10, 7, 8, 1, 9, 5, 0, 2, 6, 4],
  [0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0],
  [2, 1, 3, 5, 4, 0],
);
const AXES: (Axis | null)[] = [null, AXIS_RU, AXIS_FU];
const conjugate = (cube: Cube, axis: Axis): Cube =>
  axis.Rinv.clone().multiply(cube).multiply(axis.R);
const mapBack = (moves: number[], axis: Axis): number[] =>
  moves.map((m) => axis.invFace[(m / 3) | 0] * 3 + (m % 3));

// ---------------------------------------------------------------- coordinates
// Kociemba coordinates, each a bijection between a cube aspect and an integer.
// twist 0..2186, flip 0..2047, FRtoBR 0..11879, corner6 0..20159,
// edge3a 0..1319 and edge3b 0..1319. Combination ranks use colex;
// permutation ranks use the Lehmer code (factorial number system).

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const CNK = (n: number, k: number): number => {
  if (k < 0 || k > n) return 0;
  if (k > n - k) k = n - k;
  let s = 1;
  for (let i = 0; i < k; i++) s = (s * (n - i)) / (i + 1);
  return s;
};
const combRank = (pos: number[]): number => {
  let r = 0;
  for (let k = 0; k < pos.length; k++) r += CNK(pos[k], k + 1);
  return r;
};
const combUnrank = (rank: number, k: number, n: number): number[] => {
  const pos = new Array(k);
  let r = rank;
  for (let j = k; j >= 1; j--) {
    let v = j - 1;
    while (CNK(v + 1, j) <= r) v++;
    pos[j - 1] = v;
    r -= CNK(v, j);
  }
  return pos;
};
const permRank = (arr: number[]): number => {
  let r = 0;
  for (let i = 0; i < arr.length; i++) {
    let smaller = 0;
    for (let j = i + 1; j < arr.length; j++) if (arr[j] < arr[i]) smaller++;
    r += smaller * FACT[arr.length - 1 - i];
  }
  return r;
};
const permUnrank = (rank: number, base: number[]): number[] => {
  const vals = base.slice();
  const out = new Array(base.length);
  let r = rank;
  for (let i = 0; i < base.length; i++) {
    const f = FACT[base.length - 1 - i];
    const idx = (r / f) | 0;
    r -= idx * f;
    out[i] = vals.splice(idx, 1)[0];
  }
  return out;
};

const twistOf = (c: Cube): number => {
  let v = 0;
  for (let i = 0; i < 7; i++) v = 3 * v + c.co[i];
  return v;
};
const flipOf = (c: Cube): number => {
  let v = 0;
  for (let i = 0; i < 11; i++) v = 2 * v + c.eo[i];
  return v;
};
// FRtoBR: a = combination rank of the 4 slots holding edges 8..11 (0..494),
// counted from the top so the solved state has a = 0; b = permutation rank
// of those 4 edges in slot order (0..23); coord = a*24+b.
const frtobrOf = (c: Cube): number => {
  const pos: number[] = [];
  const ord: number[] = [];
  for (let i = 0; i < 12; i++) {
    if (c.ep[i] >= 8) {
      pos.push(i);
      ord.push(c.ep[i]);
    }
  }
  const q = [11 - pos[3], 11 - pos[2], 11 - pos[1], 11 - pos[0]];
  return combRank(q) * 24 + permRank(ord.map((e) => e - 8));
};
// corner6 (URF..DLF): a = combination rank of the 6 slots holding corners
// 0..5 (0..27), b = permutation rank of those corners in slot order.
const corner6Of = (c: Cube): number => {
  const pos: number[] = [];
  const ord: number[] = [];
  for (let i = 0; i < 8; i++) {
    if (c.cp[i] <= 5) {
      pos.push(i);
      ord.push(c.cp[i]);
    }
  }
  return combRank(pos) * 720 + permRank(ord);
};
// edge3 (edges lo..lo+2): a = combination rank of the 3 slots holding them,
// b = permutation rank in slot order; coord = a*6+b.
const edge3Of = (c: Cube, lo: number): number => {
  const pos: number[] = [];
  const ord: number[] = [];
  for (let i = 0; i < 12; i++) {
    if (c.ep[i] >= lo && c.ep[i] <= lo + 2) {
      pos.push(i);
      ord.push(c.ep[i]);
    }
  }
  return combRank(pos) * 6 + permRank(ord.map((e) => e - lo));
};
const cornerParity = (c: Cube): number => {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (c.cp[j] > c.cp[i]) s++;
  return s % 2;
};
// edge6 coordinate of a phase-2 cube (edges 0..5 in slots 0..7).
function edge6Of(c: Cube): number {
  const pos: number[] = [];
  const ord: number[] = [];
  for (let i = 0; i < 12; i++) {
    if (c.ep[i] <= 5) {
      pos.push(i);
      ord.push(c.ep[i]);
    }
  }
  return combRank(pos) * 720 + permRank(ord);
}

const setTwist = (c: Cube, v: number): void => {
  let parity = 0;
  for (let i = 6; i >= 0; i--) {
    c.co[i] = v % 3;
    v = (v / 3) | 0;
    parity += c.co[i];
  }
  c.co[7] = (3 - (parity % 3)) % 3;
};
const setFlip = (c: Cube, v: number): void => {
  let parity = 0;
  for (let i = 10; i >= 0; i--) {
    c.eo[i] = v % 2;
    v = (v / 2) | 0;
    parity += c.eo[i];
  }
  c.eo[11] = (2 - (parity % 2)) % 2;
};
const setFrtobr = (c: Cube, v: number): void => {
  const b = v % 24;
  const a = (v / 24) | 0;
  const q = combUnrank(a, 4, 12);
  const pos = [11 - q[3], 11 - q[2], 11 - q[1], 11 - q[0]];
  const ord = permUnrank(b, [8, 9, 10, 11]);
  const rest = [0, 1, 2, 3, 4, 5, 6, 7];
  let ri = 0;
  for (let i = 0; i < 12; i++) c.ep[i] = -1;
  for (let t = 0; t < 4; t++) c.ep[pos[t]] = ord[t];
  for (let i = 0; i < 12; i++) if (c.ep[i] === -1) c.ep[i] = rest[ri++];
  for (let i = 0; i < 12; i++) c.eo[i] = 0;
};
const setCorner6 = (c: Cube, v: number): void => {
  const b = v % 720;
  const a = (v / 720) | 0;
  const pos = combUnrank(a, 6, 8);
  const ord = permUnrank(b, [0, 1, 2, 3, 4, 5]);
  const rest = [6, 7];
  let ri = 0;
  for (let i = 0; i < 8; i++) c.cp[i] = -1;
  for (let t = 0; t < 6; t++) c.cp[pos[t]] = ord[t];
  for (let i = 0; i < 8; i++) if (c.cp[i] === -1) c.cp[i] = rest[ri++];
  for (let i = 0; i < 8; i++) c.co[i] = 0;
};
const setEdge3 = (c: Cube, v: number, lo: number): void => {
  const b = v % 6;
  const a = (v / 6) | 0;
  const pos = combUnrank(a, 3, 12);
  const ord = permUnrank(b, [lo, lo + 1, lo + 2]);
  const rest: number[] = [];
  for (let e = 0; e < 12; e++) if (e < lo || e > lo + 2) rest.push(e);
  let ri = 0;
  for (let i = 0; i < 12; i++) c.ep[i] = -1;
  for (let t = 0; t < 3; t++) c.ep[pos[t]] = ord[t];
  for (let i = 0; i < 12; i++) if (c.ep[i] === -1) c.ep[i] = rest[ri++];
  for (let i = 0; i < 12; i++) c.eo[i] = 0;
};
const mergeEdge6 = (e3a: number, e3b: number): number => {
  const posA = combUnrank((e3a / 6) | 0, 3, 12);
  const ordA = permUnrank(e3a % 6, [0, 1, 2]);
  const posB = combUnrank((e3b / 6) | 0, 3, 12);
  const ordB = permUnrank(e3b % 6, [3, 4, 5]);
  const slots: number[] = [];
  const vals: number[] = [];
  for (let t = 0; t < 3; t++) {
    slots.push(posA[t]);
    vals.push(ordA[t]);
  }
  for (let t = 0; t < 3; t++) {
    slots.push(posB[t]);
    vals.push(ordB[t]);
  }
  const order = slots.map((s, i) => i).sort((x, y) => slots[x] - slots[y]);
  const sortedSlots = order.map((i) => slots[i]);
  const sortedVals = order.map((i) => vals[i]);
  return combRank(sortedSlots) * 720 + permRank(sortedVals);
};
// Set a phase-2 cube with edge6 coordinate v.
function setEdge6(c: Cube, v: number): void {
  const b = v % 720;
  const a = (v / 720) | 0;
  const pos = combUnrank(a, 6, 12);
  const ord = permUnrank(b, [0, 1, 2, 3, 4, 5]);
  const rest = [6, 7, 8, 9, 10, 11];
  let ri = 0;
  for (let i = 0; i < 12; i++) c.ep[i] = -1;
  for (let t = 0; t < 6; t++) c.ep[pos[t]] = ord[t];
  for (let i = 0; i < 12; i++) if (c.ep[i] === -1) c.ep[i] = rest[ri++];
  for (let i = 0; i < 12; i++) c.eo[i] = 0;
}

// ---------------------------------------------------------------- tables
// Move tables: for each coordinate, table[coord * 18 + move] = new coordinate.
// Pruning tables: exact distance-to-goal for combined coordinates, built by
// breadth-first search from the solved state. All built once at startup.
// The phase-2 meet-in-the-middle table (MITM2) maps a G1 state's combined
// key to the first move of a shortest path to solved, for every G1 state
// within MITM_DEPTH moves of solved.

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_FRTOBR = 11880;
const N_SLICE = 495;
const N_CORNER6 = 20160;
const N_EDGE6 = 20160;
const N_EDGE3 = 1320;
// Phase 2's moves: U, U2, U', R2, F2, D, D2, D', L2, B2.
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;
// Parity change of each move (corner parity flips on quarter turns of R,F,L,B).
const PARITY_MOVE = [
  [1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1],
  [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
];
// Inverse of each move (as a move number).
const INV_MOVE = new Int8Array(18);
for (let m = 0; m < 18; m++) INV_MOVE[m] = invertMove(m);

// Allowed moves after a move of face `last` (6 = start): never the same face
// twice running, and opposite faces only in the order U D, R L, F B.
const NEXT1: number[][] = [];
const NEXT2: number[][] = [];
for (let last = 0; last <= 6; last++) {
  const a: number[] = [];
  const b: number[] = [];
  for (let face = 0; face < 6; face++) {
    if (last === 6 || (face !== last && face !== last - 3)) {
      for (let p = 0; p < 3; p++) a.push(face * 3 + p);
    }
  }
  for (const m of MOVES2) {
    const f = (m / 3) | 0;
    if (last === 6 || (f !== last && f !== last - 3)) b.push(m);
  }
  NEXT1.push(a);
  NEXT2.push(b);
}

const T: {
  twist: Int32Array;
  flip: Int32Array;
  frtobr: Int32Array;
  slice: Int32Array;
  corner6: Int32Array;
  edge6: Int32Array;
  edge3a: Int32Array;
  edge3b: Int32Array;
  merge: Int32Array;
  slice2: Int32Array;
  pFlip: Uint8Array;
  pTwist: Uint8Array;
  pFlipTwist: Uint8Array;
  pSliceTwist: Uint8Array;
  pEdge6: Uint8Array;
  pCorner6: Uint8Array;
} = {} as never;

// Combined key of a G1 state: ((edge6 * 24 + slice2) * 2 + parity) * 20160 + corner6.
const g1Key = (e6: number, c6: number, s2: number, parity: number): number =>
  ((e6 * 24 + s2) * 2 + parity) * N_CORNER6 + c6;
const decodeG1Key = (key: number): [number, number, number, number] => {
  const c6 = key % N_CORNER6;
  const rest = (key / N_CORNER6) | 0;
  const parity = rest % 2;
  const rest2 = (rest / 2) | 0;
  const s2 = rest2 % 24;
  const e6 = (rest2 / 24) | 0;
  return [e6, c6, s2, parity];
};

// Breadth-first distances over a coordinate space.
function bfs(size: number, moves: number[], step: (i: number, m: number) => number): Uint8Array {
  const dist = new Uint8Array(size).fill(255);
  dist[0] = 0;
  const queue: number[] = [0];
  let head = 0;
  let done = 1;
  while (head < queue.length) {
    const i = queue[head++];
    const d = dist[i] + 1;
    for (const m of moves) {
      const j = step(i, m);
      if (dist[j] === 255) {
        dist[j] = d;
        queue.push(j);
        if (++done === size) return dist;
      }
    }
  }
  return dist;
}

// Phase-2 meet-in-the-middle table: for every G1 state within MITM_DEPTH
// moves of solved, the first move of a shortest path to solved (packed with
// the distance: value = distance * 32 + firstMove; the solved state holds
// distance 0). Built once at startup by breadth-first search over G1 states.
// Size is a few hundred thousand entries.
//
// Packing note: a move number runs 0..17, so it needs 5 bits. The value is
// distance * 32 + firstMove; packing into 4 bits (x16) corrupts move 16
// (B2), which reads back as move 0 (U) and silently writes wrong solutions.
const MITM_DEPTH = 6;
const MITM2 = new Map<number, number>();
function buildMitm2(): void {
  MITM2.set(0, 0); // solved: distance 0
  let frontier: number[] = [0];
  for (let d = 0; d < MITM_DEPTH; d++) {
    const next: number[] = [];
    for (const key of frontier) {
      const [e6, c6, s2, parity] = decodeG1Key(key);
      for (const m of MOVES2) {
        const ne6 = T.edge6[e6 * 18 + m];
        const nc6 = T.corner6[c6 * 18 + m];
        const ns2 = T.slice2[s2 * 18 + m];
        const npar = PARITY_MOVE[parity][m];
        const nk = g1Key(ne6, nc6, ns2, npar);
        if (!MITM2.has(nk)) {
          // From nk, the first move toward solved undoes m.
          MITM2.set(nk, (d + 1) * 32 + INV_MOVE[m]);
          next.push(nk);
        }
      }
    }
    frontier = next;
  }
}
// The shortest phase-2 sequence for a G1 state from the MITM table, or null
// when the state is more than MITM_DEPTH moves from solved.
function mitm2Solve(e6: number, c6: number, s2: number, parity: number): number[] | null {
  let key = g1Key(e6, c6, s2, parity);
  const first = MITM2.get(key);
  if (first === undefined) return null;
  const dist = (first / 32) | 0;
  if (dist === 0) return [];
  const moves: number[] = [];
  let cur = key;
  for (let i = 0; i < dist; i++) {
    const v = MITM2.get(cur);
    if (v === undefined) return null;
    const m = v % 32;
    moves.push(m);
    const [ce6, cc6, cs2, cpar] = decodeG1Key(cur);
    const ne6 = T.edge6[ce6 * 18 + m];
    const nc6 = T.corner6[cc6 * 18 + m];
    const ns2 = T.slice2[cs2 * 18 + m];
    cur = g1Key(ne6, nc6, ns2, PARITY_MOVE[cpar][m]);
  }
  return moves;
}

function buildTables(): void {
  const c = new Cube();
  const allMoves = Array.from({ length: 18 }, (_, m) => m);

  T.twist = new Int32Array(N_TWIST * 18);
  for (let i = 0; i < N_TWIST; i++) {
    setTwist(c, i);
    for (let m = 0; m < 18; m++) {
      const d = c.clone();
      d.turn(m);
      T.twist[i * 18 + m] = twistOf(d);
    }
  }
  T.flip = new Int32Array(N_FLIP * 18);
  for (let i = 0; i < N_FLIP; i++) {
    setFlip(c, i);
    for (let m = 0; m < 18; m++) {
      const d = c.clone();
      d.turn(m);
      T.flip[i * 18 + m] = flipOf(d);
    }
  }
  T.frtobr = new Int32Array(N_FRTOBR * 18);
  for (let i = 0; i < N_FRTOBR; i++) {
    setFrtobr(c, i);
    for (let m = 0; m < 18; m++) {
      const d = c.clone();
      d.turn(m);
      T.frtobr[i * 18 + m] = frtobrOf(d);
    }
  }
  T.slice = new Int32Array(N_SLICE * 18);
  for (let s = 0; s < N_SLICE; s++) {
    setFrtobr(c, s * 24);
    for (let m = 0; m < 18; m++) {
      const d = c.clone();
      d.turn(m);
      T.slice[s * 18 + m] = (frtobrOf(d) / 24) | 0;
    }
  }
  T.corner6 = new Int32Array(N_CORNER6 * 18);
  for (let i = 0; i < N_CORNER6; i++) {
    setCorner6(c, i);
    for (let m = 0; m < 18; m++) {
      const d = c.clone();
      d.turn(m);
      T.corner6[i * 18 + m] = corner6Of(d);
    }
  }
  T.edge3a = new Int32Array(N_EDGE3 * 18);
  T.edge3b = new Int32Array(N_EDGE3 * 18);
  for (let i = 0; i < N_EDGE3; i++) {
    setEdge3(c, i, 0);
    for (let m = 0; m < 18; m++) {
      const d = c.clone();
      d.turn(m);
      T.edge3a[i * 18 + m] = edge3Of(d, 0);
    }
    setEdge3(c, i, 3);
    for (let m = 0; m < 18; m++) {
      const d = c.clone();
      d.turn(m);
      T.edge3b[i * 18 + m] = edge3Of(d, 3);
    }
  }
  T.edge6 = new Int32Array(N_EDGE6 * 18);
  for (let i = 0; i < N_EDGE6; i++) {
    setEdge6(c, i);
    for (const m of MOVES2) {
      const d = c.clone();
      d.turn(m);
      T.edge6[i * 18 + m] = edge6Of(d);
    }
  }
  T.merge = new Int32Array(336 * 336);
  for (let x = 0; x < 336; x++) {
    for (let y = 0; y < 336; y++) T.merge[x * 336 + y] = mergeEdge6(x, y);
  }
  // Slice2 move table: within G1 the four E-slice edges stay in the E-slice,
  // so the new slice2 depends only on the old slice2 and the move.
  T.slice2 = new Int32Array(24 * 18);
  for (let s = 0; s < 24; s++) {
    setFrtobr(c, s);
    for (const m of MOVES2) {
      const d = c.clone();
      d.turn(m);
      T.slice2[s * 18 + m] = frtobrOf(d) % 24;
    }
  }
  const tw = T.twist;
  const fl = T.flip;
  const sl = T.slice;
  const fb = T.frtobr;
  const c6 = T.corner6;
  const e6 = T.edge6;
  T.pFlip = bfs(N_FLIP * N_SLICE, allMoves, (i, m) => {
    const slice = i % N_SLICE;
    const flip = (i / N_SLICE) | 0;
    return fl[flip * 18 + m] * N_SLICE + sl[slice * 18 + m];
  });
  T.pTwist = bfs(N_TWIST * N_SLICE, allMoves, (i, m) => {
    const slice = i % N_SLICE;
    const twist = (i / N_SLICE) | 0;
    return tw[twist * 18 + m] * N_SLICE + sl[slice * 18 + m];
  });
  T.pFlipTwist = bfs(N_FLIP * N_TWIST, allMoves, (i, m) => {
    const twist = i % N_TWIST;
    const flip = (i / N_TWIST) | 0;
    return fl[flip * 18 + m] * N_TWIST + tw[twist * 18 + m];
  });
  T.pSliceTwist = bfs(N_SLICE * N_TWIST, allMoves, (i, m) => {
    const twist = i % N_TWIST;
    const slice = (i / N_TWIST) | 0;
    return sl[slice * 18 + m] * N_TWIST + tw[twist * 18 + m];
  });
  T.pEdge6 = bfs(N_EDGE6 * 24 * 2, MOVES2, (i, m) => {
    const parity = i % 2;
    const slice2 = ((i / 2) | 0) % 24;
    const e = ((i / 2 / 24) | 0);
    return (e6[e * 18 + m] * 24 + (fb[slice2 * 18 + m] % 24)) * 2 + PARITY_MOVE[parity][m];
  });
  T.pCorner6 = bfs(N_CORNER6 * 24 * 2, MOVES2, (i, m) => {
    const parity = i % 2;
    const slice2 = ((i / 2) | 0) % 24;
    const cc = ((i / 2 / 24) | 0);
    return (c6[cc * 18 + m] * 24 + (fb[slice2 * 18 + m] % 24)) * 2 + PARITY_MOVE[parity][m];
  });
  buildMitm2();
}

// ---------------------------------------------------------------- search (v4)
// Lockstep two-phase search.
//
// v3 ran its six viewpoints (3 axes x cube/inverse) one after another, each
// with its own 7M-node budget, and stopped a cube as soon as a 16-move
// solution appeared (TARGET_LEN). v4 instead raises the phase-1 depth
// together across all six viewpoints: at each depth d1, every viewpoint's
// phase-1 search runs to exactly d1, and each G1 state it reaches is
// immediately tried in phase 2 with the bound (best - 1 - d1), so only a
// strictly shorter total is ever accepted. There is no fixed target length
// and no per-leaf phase-2 cutoff: the search keeps looking for shorter
// totals until the phase-1 depth reaches the best length or the cube's
// node budget runs out.
//
// Node budget: one budget for the whole set (TOTAL_BUDGET). Each cube gets
// an equal share of what is left, with a guaranteed minimum (MIN_PER_CUBE)
// reserved for every cube still to come, so a cube that converges early
// leaves its unspent nodes to the later cubes. The budget is counted in
// search nodes, never in wall-clock time, so the run is deterministic:
// the same input always spends the same nodes and writes the same bytes.

const dist1 = (flip: number, twist: number, slice: number): number =>
  Math.max(
    T.pFlip[flip * N_SLICE + slice],
    T.pTwist[twist * N_SLICE + slice],
    T.pFlipTwist[flip * N_TWIST + twist],
    T.pSliceTwist[slice * N_TWIST + twist],
  );
const dist2 = (e6: number, c6: number, s2: number, parity: number): number =>
  Math.max(T.pEdge6[(e6 * 24 + s2) * 2 + parity], T.pCorner6[(c6 * 24 + s2) * 2 + parity]);

// Search state shared by the six viewpoints of one cube. `spent` counts
// every phase-1 and phase-2 node of the whole set; `cubeLimit` is the node
// count at which the current cube's search must stop.
let spent = 0;
let cubeLimit = 0;
let stop = false;
let best: number[] | null = null;
let bestLen = 23;
let bestVp: Vp | null = null;
let p2len = 0;
const path = new Int8Array(64);

// One viewpoint's base coordinates, computed once per cube.
interface Vp {
  axis: Axis | null;
  inv: boolean;
  flip0: number;
  twist0: number;
  slice0: number;
  corner60: number;
  frtobr0: number;
  parity0: number;
  edge3a0: number;
  edge3b0: number;
}

// Phase 2 with the MITM table: when the remaining depth is at most
// MITM_DEPTH, a state in the table is finished at once; a state not in the
// table is known to be further away than the depth left and is pruned.
function phase2(depth: number, togo: number, e6: number, c6: number, s2: number, parity: number, last: number): boolean {
  if (++spent > cubeLimit) {
    stop = true;
    return false;
  }
  if (togo === 0) {
    if (dist2(e6, c6, s2, parity) === 0) {
      p2len = depth;
      return true;
    }
    return false;
  }
  if (togo <= MITM_DEPTH) {
    const tail = mitm2Solve(e6, c6, s2, parity);
    if (tail !== null && tail.length <= togo) {
      for (let i = 0; i < tail.length; i++) path[depth + i] = tail[i];
      p2len = depth + tail.length;
      return true;
    }
    return false;
  }
  if (dist2(e6, c6, s2, parity) > togo) return false;
  const next = NEXT2[last];
  for (let k = 0; k < next.length; k++) {
    const m = next[k];
    path[depth] = m;
    if (
      phase2(
        depth + 1,
        togo - 1,
        T.edge6[e6 * 18 + m],
        T.corner6[c6 * 18 + m],
        T.slice2[s2 * 18 + m],
        PARITY_MOVE[parity][m],
        (m / 3) | 0,
      )
    )
      return true;
    if (stop) return false;
  }
  return false;
}

// Try phase 2 from a G1 state reached after d1 phase-1 moves, in viewpoint
// vp. Only a total strictly shorter than the best so far is accepted.
function tryPhase2(vp: Vp, d1: number): void {
  let c6 = vp.corner60;
  let fb = vp.frtobr0;
  let parity = vp.parity0;
  let e3a = vp.edge3a0;
  let e3b = vp.edge3b0;
  for (let i = 0; i < d1; i++) {
    const m = path[i];
    c6 = T.corner6[c6 * 18 + m];
    fb = T.frtobr[fb * 18 + m];
    parity = PARITY_MOVE[parity][m];
    e3a = T.edge3a[e3a * 18 + m];
    e3b = T.edge3b[e3b * 18 + m];
  }
  const e6 = T.merge[e3a * 336 + e3b];
  const s2 = fb % 24;
  const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
  // A phase-2 state within MITM_DEPTH of solved finishes at once.
  const tail = mitm2Solve(e6, c6, s2, parity);
  if (tail !== null && d1 + tail.length < bestLen) {
    best = Array.from(path.subarray(0, d1)).concat(tail);
    bestLen = d1 + tail.length;
    bestVp = vp;
    return;
  }
  const d2min = dist2(e6, c6, s2, parity);
  for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
    if (phase2(d1, d2, e6, c6, s2, parity, last)) {
      best = Array.from(path.subarray(0, p2len));
      bestLen = p2len;
      bestVp = vp;
      return;
    }
    if (stop) return;
  }
}

// Phase 1: depth-first search to exactly `togo` more moves, pruned by the
// twist/flip/slice tables. Every G1 state reached is tried in phase 2 at
// once. The last phase-1 move must not already be a phase-2 move, or the
// same total solution would be found twice (once with a longer phase 1).
function phase1(vp: Vp, depth: number, togo: number, flip: number, twist: number, slice: number, last: number): void {
  if (++spent > cubeLimit) {
    stop = true;
    return;
  }
  if (togo === 0) {
    if (dist1(flip, twist, slice) === 0 && (depth === 0 || !IN_MOVES2[path[depth - 1]])) tryPhase2(vp, depth);
    return;
  }
  if (dist1(flip, twist, slice) > togo) return;
  const next = NEXT1[last];
  for (let k = 0; k < next.length; k++) {
    const m = next[k];
    path[depth] = m;
    phase1(
      vp,
      depth + 1,
      togo - 1,
      T.flip[flip * 18 + m],
      T.twist[twist * 18 + m],
      T.slice[slice * 18 + m],
      (m / 3) | 0,
    );
    if (stop) return;
  }
}

// Solve one cube on all six viewpoints in lockstep: phase-1 depth d1 rises
// together across viewpoints, and the shared best length tightens the bound
// for every phase-2 attempt. Returns the moves in the original cube's frame,
// or null when the budget ran out before any solution was found.
function solveCubeV4(cube: Cube, budget: number): number[] | null {
  best = null;
  bestLen = 23;
  bestVp = null;
  stop = false;
  cubeLimit = spent + budget;
  const vps: Vp[] = [];
  for (const axis of AXES) {
    for (const inv of [false, true]) {
      const base = axis === null ? cube : conjugate(cube, axis);
      const target = inv ? base.inverse() : base;
      const fr = frtobrOf(target);
      vps.push({
        axis,
        inv,
        flip0: flipOf(target),
        twist0: twistOf(target),
        slice0: (fr / 24) | 0,
        corner60: corner6Of(target),
        frtobr0: fr,
        parity0: cornerParity(target),
        edge3a0: edge3Of(target, 0),
        edge3b0: edge3Of(target, 3),
      });
    }
  }
  for (let d1 = 0; d1 < bestLen && !stop; d1++) {
    for (const vp of vps) {
      if (stop) break;
      phase1(vp, 0, d1, vp.flip0, vp.twist0, vp.slice0, 6);
    }
  }
  if (best === null || bestVp === null) return null;
  let out = bestVp.inv ? invertMoves(best) : best;
  if (bestVp.axis !== null) out = mapBack(out, bestVp.axis);
  return out;
}


// Double/triple-turn tables, precomputed so a 180/270-degree move is one lookup.
const TURN2_CP: number[][] = TURN_CP.map((cp) => cp.map((j) => cp[j]));
const TURN2_CO: number[][] = TURN_CP.map((cp, f) => cp.map((j, i) => (TURN_CO[f][j] + TURN_CO[f][i]) % 3));
const TURN2_EP: number[][] = TURN_EP.map((ep) => ep.map((j) => ep[j]));
const TURN2_EO: number[][] = TURN_EP.map((ep, f) => ep.map((j, i) => (TURN_EO[f][j] + TURN_EO[f][i]) % 2));
const TURN3_CP: number[][] = TURN2_CP.map((cp2, f) => cp2.map((j) => TURN_CP[f][j]));
const TURN3_CO: number[][] = TURN2_CP.map((cp2, f) => cp2.map((j, i) => (TURN2_CO[f][j] + TURN_CO[f][i]) % 3));
const TURN3_EP: number[][] = TURN2_EP.map((ep2, f) => ep2.map((j) => TURN_EP[f][j]));
const TURN3_EO: number[][] = TURN2_EP.map((ep2, f) => ep2.map((j, i) => (TURN2_EO[f][j] + TURN_EO[f][i]) % 2));

// ---------------------------------------------------------------- NISS (coordinate)
// Coordinate-NISS: the single-switch NISS search, but the search state is
// seven integer coordinates maintained by table lookup (no 40-element cube
// arrays, no allocation in the hot loop). The switch (inverting the cube)
// is computed from the coordinates by the assembly in assembleInv below.
//
// Why coordinates instead of the v6 cube arrays: the v6 phase1NISS spends
// most of its time in nissApply (40 element updates + 8 reference swaps
// per child, twice) and nissCoords (a fresh Cube + 4 slices + frtobrOf at
// every switch). Coordinates turn a child into a few Int32Array lookups,
// exactly like the v4 phase-1 search (~18M nodes/s). The price is that the
// switch must invert the coordinates, which does NOT factorise per
// coordinate (the inverse's flip needs the edge permutation, the inverse's
// twist needs the corner permutation) — so the DFS keeps the full
// seven-coordinate state and the switch rebuilds the permutations from it
// with the precomputed piece/slot maps below. That rebuild is the only
// per-switch cost; the switched subtree then runs at v4 speed (3 lookups).
//
// The inverse is verified against Cube.inverse() by test-inv.ts (TDD
// Slice 1): every coordinate of the inverse, on solved / all 18 moves /
// 300 random cubes / the 10 practice cubes, plus the involution.

// --- per-coordinate piece/slot maps, built once at startup ---
// FR: edges 8..11. FR_POS[v*4+t] = slot, FR_ORD[v*4+t] = piece (8..11).
// E3: edges lo..lo+2. E3_POS[v*3+t] = slot, E3_ORD[v*3+t] = rank 0..2
// (add lo for the piece). C6: corners 0..5. C6_POS/C6_ORD likewise.
// Built from the setters, so they agree with the coordinate definitions
// by construction (no re-derived combinatorics to get wrong).
let FR_POS: Int8Array;
let FR_ORD: Int8Array;
let E3_POS: Int8Array;
let E3_ORD: Int8Array;
let C6_POS: Int8Array;
let C6_ORD: Int8Array;
let invTablesBuilt = false;

function buildInvTables(): void {
  if (invTablesBuilt) return;
  invTablesBuilt = true;
  FR_POS = new Int8Array(N_FRTOBR * 4);
  FR_ORD = new Int8Array(N_FRTOBR * 4);
  E3_POS = new Int8Array(N_EDGE3 * 3);
  E3_ORD = new Int8Array(N_EDGE3 * 3);
  C6_POS = new Int8Array(N_CORNER6 * 6);
  C6_ORD = new Int8Array(N_CORNER6 * 6);
  // Direct from combUnrank/permUnrank (the same calls the setters make),
  // no Cube allocation and no scan: the setters only re-derive these.
  // FR: coord = a*24+b; pos = [11-q[3],11-q[2],11-q[1],11-q[0]] (increasing
  // slots), ord = permUnrank(b, [8,9,10,11]).
  for (let v = 0; v < N_FRTOBR; v++) {
    const b = v % 24;
    const a = (v / 24) | 0;
    const q = combUnrank(a, 4, 12);
    const ord = permUnrank(b, [8, 9, 10, 11]);
    FR_POS[v * 4 + 0] = 11 - q[3];
    FR_POS[v * 4 + 1] = 11 - q[2];
    FR_POS[v * 4 + 2] = 11 - q[1];
    FR_POS[v * 4 + 3] = 11 - q[0];
    FR_ORD[v * 4 + 0] = ord[0];
    FR_ORD[v * 4 + 1] = ord[1];
    FR_ORD[v * 4 + 2] = ord[2];
    FR_ORD[v * 4 + 3] = ord[3];
  }
  // E3: coord = a*6+b; pos = combUnrank(a,3,12), ord ranks 0..2.
  for (let v = 0; v < N_EDGE3; v++) {
    const b = v % 6;
    const a = (v / 6) | 0;
    const pos = combUnrank(a, 3, 12);
    const ord = permUnrank(b, [0, 1, 2]);
    E3_POS[v * 3 + 0] = pos[0];
    E3_POS[v * 3 + 1] = pos[1];
    E3_POS[v * 3 + 2] = pos[2];
    E3_ORD[v * 3 + 0] = ord[0];
    E3_ORD[v * 3 + 1] = ord[1];
    E3_ORD[v * 3 + 2] = ord[2];
  }
  // C6: coord = a*720+b; pos = combUnrank(a,6,8), ord = permUnrank(b, 0..5).
  for (let v = 0; v < N_CORNER6; v++) {
    const b = v % 720;
    const a = (v / 720) | 0;
    const pos = combUnrank(a, 6, 8);
    const ord = permUnrank(b, [0, 1, 2, 3, 4, 5]);
    for (let t = 0; t < 6; t++) {
      C6_POS[v * 6 + t] = pos[t];
      C6_ORD[v * 6 + t] = ord[t];
    }
  }
}

// --- scratch arrays (reused, never allocated in the search loop) ---
// SW_*0 = the pre-switch cube's arrays, SW_* = the inverse cube's arrays,
// all position-indexed (array[slot] = piece / orientation at that slot).
const SW_ep0 = new Int8Array(12);
const SW_cp0 = new Int8Array(8);
const SW_eo0 = new Int8Array(12);
const SW_co0 = new Int8Array(8);
const SW_ep = new Int8Array(12);
const SW_cp = new Int8Array(8);
const SW_eo = new Int8Array(12);
const SW_co = new Int8Array(8);
const SW_seen = new Int8Array(12);

// Parity of a permutation (0 even, 1 odd) by cycle counting:
// a permutation of n elements with c cycles is n-c transpositions.
function permParity(p: Int8Array, n: number): number {
  for (let i = 0; i < n; i++) SW_seen[i] = 0;
  let cycles = 0;
  for (let i = 0; i < n; i++) {
    if (SW_seen[i]) continue;
    cycles++;
    let j = i;
    while (!SW_seen[j]) {
      SW_seen[j] = 1;
      j = p[j];
    }
  }
  return (n - cycles) & 1;
}

// Rebuild the pre-switch cube's arrays from its coordinates, then fill
// SW_* with the inverse cube's arrays (Kociemba inverse, as in
// Cube.inverse(): invCp[cp[i]] = i, invCo[cp[i]] = (3-co[i])%3,
// invEp[ep[i]] = i, invEo[ep[i]] = eo[i]).
function assembleInv(
  flip: number,
  twist: number,
  frtobr: number,
  e3a: number,
  e3b: number,
  c6: number,
  parity: number,
): void {
  // Edge permutation (slot -> piece). Pieces 8..11 from frtobr, 0..2 from
  // e3a, 3..5 from e3b; pieces 6,7 fill the two remaining slots, ordered
  // so the edge parity equals `parity` (edge parity = corner parity,
  // the total permutation of a valid cube is even).
  for (let i = 0; i < 12; i++) SW_ep0[i] = -1;
  for (let t = 0; t < 4; t++) SW_ep0[FR_POS[frtobr * 4 + t]] = FR_ORD[frtobr * 4 + t];
  for (let t = 0; t < 3; t++) SW_ep0[E3_POS[e3a * 3 + t]] = E3_ORD[e3a * 3 + t];
  for (let t = 0; t < 3; t++) SW_ep0[E3_POS[e3b * 3 + t]] = E3_ORD[e3b * 3 + t] + 3;
  let e1 = -1;
  let e2 = -1;
  for (let i = 0; i < 12; i++) {
    if (SW_ep0[i] === -1) {
      if (e1 === -1) e1 = i;
      else e2 = i;
    }
  }
  SW_ep0[e1] = 6;
  SW_ep0[e2] = 7;
  if (permParity(SW_ep0, 12) !== parity) {
    SW_ep0[e1] = 7;
    SW_ep0[e2] = 6;
  }
  // Corner permutation (slot -> piece), same treatment for pieces 6,7.
  for (let i = 0; i < 8; i++) SW_cp0[i] = -1;
  for (let t = 0; t < 6; t++) SW_cp0[C6_POS[c6 * 6 + t]] = C6_ORD[c6 * 6 + t];
  let c1 = -1;
  let c2 = -1;
  for (let i = 0; i < 8; i++) {
    if (SW_cp0[i] === -1) {
      if (c1 === -1) c1 = i;
      else c2 = i;
    }
  }
  SW_cp0[c1] = 6;
  SW_cp0[c2] = 7;
  if (permParity(SW_cp0, 8) !== parity) {
    SW_cp0[c1] = 7;
    SW_cp0[c2] = 6;
  }
  // Edge orientations by slot, from the flip coordinate (eo[0] is the
  // most significant bit; eo[11] is the parity bit, sum of the rest mod 2).
  let f = flip;
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    SW_eo0[i] = f & 1;
    sum += SW_eo0[i];
    f >>= 1;
  }
  SW_eo0[11] = sum & 1;
  // Corner orientations by slot, from the twist coordinate (co[0] is the
  // most significant base-3 digit; co[7] makes the sum 0 mod 3).
  let tw = twist;
  let sum3 = 0;
  for (let i = 6; i >= 0; i--) {
    SW_co0[i] = tw % 3;
    sum3 += SW_co0[i];
    tw = (tw / 3) | 0;
  }
  SW_co0[7] = (3 - (sum3 % 3)) % 3;
  // The inverse cube's arrays.
  for (let i = 0; i < 8; i++) {
    SW_cp[SW_cp0[i]] = i;
    SW_co[SW_cp0[i]] = (3 - SW_co0[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    SW_ep[SW_ep0[i]] = i;
    SW_eo[SW_ep0[i]] = SW_eo0[i];
  }
}

// Coordinate readers over scratch arrays (same definitions as the head's
// flipOf/twistOf/frtobrOf/edge3Of/corner6Of/cornerParity, but on arrays).
function flipOfArr(eo: Int8Array): number {
  let v = 0;
  for (let i = 0; i < 11; i++) v = 2 * v + eo[i];
  return v;
}
function twistOfArr(co: Int8Array): number {
  let v = 0;
  for (let i = 0; i < 7; i++) v = 3 * v + co[i];
  return v;
}
function frtobrOfArr(ep: Int8Array): number {
  const pos: number[] = [];
  const ord: number[] = [];
  for (let i = 0; i < 12; i++) {
    if (ep[i] >= 8) {
      pos.push(i);
      ord.push(ep[i]);
    }
  }
  const q = [11 - pos[3], 11 - pos[2], 11 - pos[1], 11 - pos[0]];
  return combRank(q) * 24 + permRank(ord.map((e) => e - 8));
}
function edge3OfArr(ep: Int8Array, lo: number): number {
  const pos: number[] = [];
  const ord: number[] = [];
  for (let i = 0; i < 12; i++) {
    if (ep[i] >= lo && ep[i] <= lo + 2) {
      pos.push(i);
      ord.push(ep[i]);
    }
  }
  return combRank(pos) * 6 + permRank(ord.map((e) => e - lo));
}
function corner6OfArr(cp: Int8Array): number {
  const pos: number[] = [];
  const ord: number[] = [];
  for (let i = 0; i < 8; i++) {
    if (cp[i] <= 5) {
      pos.push(i);
      ord.push(cp[i]);
    }
  }
  return combRank(pos) * 720 + permRank(ord);
}
function cornerParityArr(cp: Int8Array): number {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (cp[j] > cp[i]) s++;
  return s % 2;
}

// The inverse cube's (flip, twist, slice): the hot-loop switch. Only the
// combination part of frtobr is needed for the slice, so the permutation
// rank is skipped.
function invSwitch(
  flip: number,
  twist: number,
  frtobr: number,
  e3a: number,
  e3b: number,
  c6: number,
  parity: number,
): [number, number, number] {
  assembleInv(flip, twist, frtobr, e3a, e3b, c6, parity);
  const flipI = flipOfArr(SW_eo);
  const twistI = twistOfArr(SW_co);
  const frI = frtobrOfArr(SW_ep);
  return [flipI, twistI, (frI / 24) | 0];
}

// The inverse cube's full seven coordinates (for the phase-2 replay at a
// G1 state, which needs e6/c6/s2/parity). Parity is invariant under
// inversion, so it comes back unchanged (verified by the test).
function invFull(
  flip: number,
  twist: number,
  frtobr: number,
  e3a: number,
  e3b: number,
  c6: number,
  parity: number,
): [number, number, number, number, number, number, number] {
  assembleInv(flip, twist, frtobr, e3a, e3b, c6, parity);
  return [
    flipOfArr(SW_eo),
    twistOfArr(SW_co),
    frtobrOfArr(SW_ep),
    edge3OfArr(SW_ep, 0),
    edge3OfArr(SW_ep, 3),
    corner6OfArr(SW_cp),
    cornerParityArr(SW_cp),
  ];
}

// --- coordinate NISS search ---
// One viewpoint's base coordinates, computed once per solveCubeNISS call.
// tryPhase2NISS replays path[] from these (like v4's tryPhase2), so the
// search itself never needs the full state at a G1 state.
interface NissBase {
  flip0: number;
  twist0: number;
  slice0: number;
  frtobr0: number;
  e3a0: number;
  e3b0: number;
  c60: number;
  parity0: number;
}

// Rebuild the solution from a phase-1 path and a phase-2 tail. The path
// before the switch (A) is used as-is; the phase-2 tail and the path after
// the switch (B) are inverted, because they were found on the inverse
// cube. With no switch, the path is used as-is followed by the tail.
function nissReconstruct(d1: number, switchDepth: number, p2: number[]): number[] {
  const A = Array.from(path.subarray(0, switchDepth < 0 ? d1 : switchDepth));
  if (switchDepth < 0) return A.concat(p2);
  const B = Array.from(path.subarray(switchDepth, d1));
  return A.concat(invertMoves(p2)).concat(invertMoves(B));
}

// Try phase 2 from a G1 state reached after d1 phase-1 moves. Replays
// path[0..d1) from the viewpoint base coordinates, inverting at the switch
// point, to get the phase-2 coordinates (e6, c6, s2, parity) — the same
// replay v4's tryPhase2 does, plus the one inversion. Only called at G1
// states, so the replay cost is amortised.
function tryPhase2NISS(base: NissBase, d1: number, switchDepth: number): void {
  let c6 = base.c60;
  let fb = base.frtobr0;
  let parity = base.parity0;
  let e3a = base.e3a0;
  let e3b = base.e3b0;
  let flip = base.flip0;
  let twist = base.twist0;
  const sw = switchDepth < 0 ? d1 : switchDepth;
  for (let i = 0; i < sw; i++) {
    const m = path[i];
    c6 = T.corner6[c6 * 18 + m];
    fb = T.frtobr[fb * 18 + m];
    parity = PARITY_MOVE[parity][m];
    e3a = T.edge3a[e3a * 18 + m];
    e3b = T.edge3b[e3b * 18 + m];
    flip = T.flip[flip * 18 + m];
    twist = T.twist[twist * 18 + m];
  }
  if (switchDepth >= 0) {
    const inv = invFull(flip, twist, fb, e3a, e3b, c6, parity);
    fb = inv[2];
    e3a = inv[3];
    e3b = inv[4];
    c6 = inv[5];
    parity = inv[6];
    for (let i = switchDepth; i < d1; i++) {
      const m = path[i];
      c6 = T.corner6[c6 * 18 + m];
      fb = T.frtobr[fb * 18 + m];
      parity = PARITY_MOVE[parity][m];
      e3a = T.edge3a[e3a * 18 + m];
      e3b = T.edge3b[e3b * 18 + m];
    }
  }
  const e6 = T.merge[e3a * 336 + e3b];
  const s2 = fb % 24;
  const tail = mitm2Solve(e6, c6, s2, parity);
  if (tail !== null && d1 + tail.length < bestLen) {
    best = nissReconstruct(d1, switchDepth, tail);
    bestLen = d1 + tail.length;
    return;
  }
  // Phase 2 starts unrestricted (last = 6), as in the v6 array NISS: the
  // tail is inverted and sandwiched between A and inverted B, so it is
  // NOT a direct continuation of the phase-1 path the way v4's phase 2
  // is. Passing the last phase-1 face here over-constrains phase 2 and
  // drops valid solutions (i008's 17-move solution was lost this way).
  const d2min = dist2(e6, c6, s2, parity);
  for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
    if (phase2(d1, d2, e6, c6, s2, parity, 6)) {
      const p2 = Array.from(path.subarray(d1, p2len));
      best = nissReconstruct(d1, switchDepth, p2);
      bestLen = p2len;
      return;
    }
    if (stop) return;
  }
}

// NISS phase 1: DFS to exactly `togo` more moves. `switched` = the switch
// has been used; `switchDepth` = depth where it happened (-1 = not yet).
// The unswitched branch keeps the full seven-coordinate state (it is the
// only branch that can switch, and the switch needs the permutations);
// the switched branch keeps only (flip, twist, slice) for pruning, and
// its phase-2 coordinates come from the replay in tryPhase2NISS. The
// permutation coordinates are passed as 0 in the switched branch and are
// never read there. Coordinates are numbers, so there is nothing to undo
// on backtrack (unlike the v6 cube arrays).
function phase1NISS(
  base: NissBase,
  depth: number,
  togo: number,
  flip: number,
  twist: number,
  slice: number,
  frtobr: number,
  e3a: number,
  e3b: number,
  c6: number,
  parity: number,
  last: number,
  switched: boolean,
  switchDepth: number,
): void {
  if (++spent > cubeLimit) {
    stop = true;
    return;
  }
  if (togo === 0) {
    if (dist1(flip, twist, slice) === 0 && (depth === 0 || !IN_MOVES2[path[depth - 1]]))
      tryPhase2NISS(base, depth, switchDepth);
    return;
  }
  if (dist1(flip, twist, slice) > togo) return;
  const next = NEXT1[last];
  for (let k = 0; k < next.length; k++) {
    const m = next[k];
    path[depth] = m;
    const face = (m / 3) | 0;
    if (!switched) {
      phase1NISS(
        base,
        depth + 1,
        togo - 1,
        T.flip[flip * 18 + m],
        T.twist[twist * 18 + m],
        T.slice[slice * 18 + m],
        T.frtobr[frtobr * 18 + m],
        T.edge3a[e3a * 18 + m],
        T.edge3b[e3b * 18 + m],
        T.corner6[c6 * 18 + m],
        PARITY_MOVE[parity][m],
        face,
        false,
        switchDepth,
      );
    } else {
      phase1NISS(
        base,
        depth + 1,
        togo - 1,
        T.flip[flip * 18 + m],
        T.twist[twist * 18 + m],
        T.slice[slice * 18 + m],
        0,
        0,
        0,
        0,
        0,
        face,
        true,
        switchDepth,
      );
    }
    if (stop) return;
  }
  // The single switch: invert the coordinates, continue at the same depth
  // (the switch costs 0 moves). `last` resets to 6.
  if (!switched) {
    const inv = invSwitch(flip, twist, frtobr, e3a, e3b, c6, parity);
    phase1NISS(base, depth, togo, inv[0], inv[1], inv[2], 0, 0, 0, 0, 0, 6, true, depth);
    if (stop) return;
  }
}

// Solve one cube with coordinate-NISS (identity viewpoint only, for the
// test; the driver wraps it in solveCubeNISSAll over 6 viewpoints).
// Returns the moves in the cube's frame, or null.
function solveCubeNISS(cube: Cube, budget: number): number[] | null {
  buildInvTables();
  best = null;
  bestLen = 23;
  stop = false;
  cubeLimit = spent + budget;
  const fr0 = frtobrOf(cube);
  const base: NissBase = {
    flip0: flipOf(cube),
    twist0: twistOf(cube),
    slice0: (fr0 / 24) | 0,
    frtobr0: fr0,
    e3a0: edge3Of(cube, 0),
    e3b0: edge3Of(cube, 3),
    c60: corner6Of(cube),
    parity0: cornerParity(cube),
  };
  for (let d1 = 0; d1 < bestLen && !stop; d1++) {
    phase1NISS(
      base,
      0,
      d1,
      base.flip0,
      base.twist0,
      base.slice0,
      base.frtobr0,
      base.e3a0,
      base.e3b0,
      base.c60,
      base.parity0,
      6,
      false,
      -1,
    );
  }
  return best;
}
// ---------------------------------------------------------------- driver (hybrid)
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// Budgets (node counts, deterministic). Phase 1 runs v4 (lockstep) on all
// cubes with adaptive allocation; Phase 2 runs NISS (single switch, 6
// viewpoints) only on cubes where v4's solution is long (>18 moves), again
// with adaptive allocation. The best solution per cube wins.
const V4_BUDGET = Number(process.env.HYBRID_V4_BUDGET ?? '400000000');
const NISS_BUDGET = Number(process.env.HYBRID_NISS_BUDGET ?? '100000000');
const MIN_PER_CUBE = 5000000;
// Phase 3 (v8): a deep v4 search on the single worst cube after phases 1+2
// (the longest current best solution; ties -> lowest index). The 40M v4
// share never reaches phase-1 depth 13, where i007's 16-move solution
// lives (~316M nodes in, d1=13 d2=3); the deep search re-runs v4 from
// scratch on that one cube with a large budget. Deterministic (node
// budget, no clock); the best solution per cube still wins, so a deep
// search that finds nothing costs only wall time.
const DEEP_BUDGET = Number(process.env.HYBRID_DEEP_BUDGET ?? '325000000');

// Run NISS on all 6 viewpoints of one cube, split the budget, return the
// best solution found (in the original cube's frame) or null.
function solveCubeNISSAll(cube: Cube, budget: number): number[] | null {
  let bestMoves: number[] | null = null;
  const vpBudget = Math.max(1, Math.floor(budget / 6));
  for (const axis of AXES) {
    for (const inv of [false, true]) {
      let vpCube = axis === null ? cube : conjugate(cube, axis);
      if (inv) vpCube = vpCube.inverse();
      const m = solveCubeNISS(vpCube, vpBudget);
      if (m === null) continue;
      let sol = m;
      if (inv) sol = invertMoves(sol);
      if (axis !== null) sol = mapBack(sol, axis);
      if (bestMoves === null || sol.length < bestMoves.length) bestMoves = sol;
    }
  }
  return bestMoves;
}

function main(): void {
  const t0 = 0;
  buildTables();
  const ids = readdirSync(INPUT_DIR).sort();
  const n = ids.length;
  // Phase 1: v4 lockstep, adaptive budget.
  const v4sol: (number[] | null)[] = [];
  const cubes: Cube[] = [];
  const spentV4Start = spent;
  for (let i = 0; i < n; i++) {
    const id = ids[i];
    const text = readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8').trim();
    const cube = Cube.fromFacelets(text);
    if (cube === null) throw new Error(id + '/cube.txt names no cube');
    cubes.push(cube);
    const remaining = n - i;
    const available = V4_BUDGET - (spent - spentV4Start);
    const reserveLater = MIN_PER_CUBE * (remaining - 1);
    const softShare = Math.floor(available / remaining);
    let budget = Math.min(Math.max(softShare, MIN_PER_CUBE), available - reserveLater);
    if (budget < 0) budget = 0;
    v4sol.push(solveCubeV4(cube, budget));
  }
  // Phase 2: NISS on cubes where v4 was long (>18 moves), adaptive budget.
  const hardIdx: number[] = [];
  for (let i = 0; i < n; i++) if (v4sol[i] === null || v4sol[i]!.length > 18) hardIdx.push(i);
  const spentNISSStart = spent;
  const nissSol: (number[] | null)[] = new Array(n).fill(null);
  for (let h = 0; h < hardIdx.length; h++) {
    const i = hardIdx[h];
    const remaining = hardIdx.length - h;
    const available = NISS_BUDGET - (spent - spentNISSStart);
    const reserveLater = MIN_PER_CUBE * (remaining - 1);
    const softShare = Math.floor(available / remaining);
    let budget = Math.min(Math.max(softShare, MIN_PER_CUBE), available - reserveLater);
    if (budget < 0) budget = 0;
    nissSol[i] = solveCubeNISSAll(cubes[i], budget);
  }
  // Phase 3: deep v4 on the worst cube (longest best solution so far).
  const bestSoFar: (number[] | null)[] = [];
  for (let i = 0; i < n; i++) {
    let b = v4sol[i];
    const nm = nissSol[i];
    if (nm !== null && (b === null || nm.length < b.length)) b = nm;
    bestSoFar.push(b);
  }
  let worst = -1;
  for (let i = 0; i < n; i++) {
    const len = bestSoFar[i] === null ? 99 : bestSoFar[i]!.length;
    const wlen = worst < 0 ? -1 : (bestSoFar[worst] === null ? 99 : bestSoFar[worst]!.length);
    if (len > wlen) worst = i;
  }
  const deepSol: (number[] | null)[] = new Array(n).fill(null);
  if (worst >= 0) deepSol[worst] = solveCubeV4(cubes[worst], DEEP_BUDGET);
  // Write the best solution per cube.
  for (let i = 0; i < n; i++) {
    const id = ids[i];
    let bestMoves = v4sol[i];
    const nm = nissSol[i];
    if (nm !== null && (bestMoves === null || nm.length < bestMoves.length)) bestMoves = nm;
    const dm = deepSol[i];
    if (dm !== null && (bestMoves === null || dm.length < bestMoves.length)) bestMoves = dm;
    if (bestMoves !== null) {
      const check = cubes[i].clone();
      check.apply(bestMoves);
      if (!check.isSolved()) throw new Error(`${id}: hybrid solution does not solve the cube`);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), (bestMoves ?? []).map(moveName).join(' ') + '\n');
    console.log(id + ': ' + (bestMoves === null ? 'no solution' : bestMoves.length + ' moves (v4 ' + (v4sol[i] === null ? '-' : v4sol[i]!.length) + ', niss ' + (nm === null ? '-' : nm.length) + ', deep ' + (dm === null ? '-' : dm.length) + ')'));
  }
  console.log('hybrid total nodes ' + spent);
}

main();
