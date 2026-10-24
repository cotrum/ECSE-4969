// Generates the Havlicek-style dataset figures used in havlicek-explained.tex.
// Plain Node.js, no dependencies:  node make_dataset_figures.js
//
// Outputs (next to this script):
//   havlicek-data.png   label map over (0, 2pi]^2: orange = +1, teal = -1, white = gap
//   train-points.tex    TikZ \fill commands for 20 training points per label
//   kernel10.tex        TikZ cells for the ideal 10x10 kernel of 5 + 5 training points
//   dataset-info.tex    macros: seed, class fractions, a gap point, kernel block averages

const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

// ---------- seeded randomness ----------
function rng(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(r) {
  let u = 0; while (u === 0) u = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
}

// ---------- complex arithmetic ----------
const cmul = (a, b) => ({ re: a.re * b.re - a.im * b.im, im: a.re * b.im + a.im * b.re });
const cadd = (a, b) => ({ re: a.re + b.re, im: a.im + b.im });
const conj = (a) => ({ re: a.re, im: -a.im });
const abs2 = (a) => a.re * a.re + a.im * a.im;

// Haar-random 4x4 unitary: Gram-Schmidt on a complex Gaussian matrix.
function randomUnitary(r) {
  const cols = [];
  for (let j = 0; j < 4; j++) {
    let v = Array.from({ length: 4 }, () => ({ re: gauss(r), im: gauss(r) }));
    for (const u of cols) {
      let dot = { re: 0, im: 0 };
      for (let i = 0; i < 4; i++) dot = cadd(dot, cmul(conj(u[i]), v[i]));
      v = v.map((z, i) => ({ re: z.re - cmul(dot, u[i]).re, im: z.im - cmul(dot, u[i]).im }));
    }
    const n = Math.sqrt(v.reduce((s, z) => s + abs2(z), 0));
    cols.push(v.map((z) => ({ re: z.re / n, im: z.im / n })));
  }
  return [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => cols[j][i]));
}

// Basis index k = 2*b1 + b2; Z eigenvalue is 1 - 2b.
const Z1 = [1, 1, -1, -1];
const Z2 = [1, -1, 1, -1];
const HH = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]].map((r) => r.map((v) => v / 2));

// |Phi(x)> = U(x) H^2 U(x) H^2 |00>,  U(x) = exp(i[x1 Z1 + x2 Z2 + (pi-x1)(pi-x2) Z1 Z2])
function featureState(x1, x2) {
  const p12 = (Math.PI - x1) * (Math.PI - x2);
  const phase = [0, 1, 2, 3].map((k) => {
    const a = x1 * Z1[k] + x2 * Z2[k] + p12 * Z1[k] * Z2[k];
    return { re: Math.cos(a), im: Math.sin(a) };
  });
  let psi = [0, 1, 2, 3].map(() => ({ re: 0.5, im: 0 }));
  psi = psi.map((z, k) => cmul(z, phase[k]));
  psi = HH.map((row) => row.reduce((s, h, k) => cadd(s, { re: h * psi[k].re, im: h * psi[k].im }), { re: 0, im: 0 }));
  return psi.map((z, k) => cmul(z, phase[k]));
}

// Label score g(x) = <Phi(x)| V^dag Z1Z2 V |Phi(x)>
function score(V, x1, x2) {
  const psi = featureState(x1, x2);
  let g = 0;
  for (let i = 0; i < 4; i++) {
    let a = { re: 0, im: 0 };
    for (let k = 0; k < 4; k++) a = cadd(a, cmul(V[i][k], psi[k]));
    g += abs2(a) * Z1[i] * Z2[i];
  }
  return g;
}

function kernel(a, b) {
  const p = featureState(a[0], a[1]);
  const q = featureState(b[0], b[1]);
  let d = { re: 0, im: 0 };
  for (let k = 0; k < 4; k++) d = cadd(d, cmul(conj(p[k]), q[k]));
  return abs2(d);
}

const GAP = 0.3;
const TWO_PI = 2 * Math.PI;

// Pick the first seed whose label map is reasonably balanced.
let seed, V, frac;
for (seed = 1; seed < 500; seed++) {
  V = randomUnitary(rng(seed));
  let pos = 0, neg = 0, n = 0;
  for (let i = 0; i < 60; i++) for (let j = 0; j < 60; j++) {
    const g = score(V, ((i + 0.5) / 60) * TWO_PI, ((j + 0.5) / 60) * TWO_PI);
    n++; if (g >= GAP) pos++; else if (g <= -GAP) neg++;
  }
  frac = { pos: pos / n, neg: neg / n, gap: 1 - (pos + neg) / n };
  if (frac.pos > 0.25 && frac.neg > 0.25 && frac.gap < 0.45) break;
}

// ---------- label-map PNG ----------
const N = 400;
const rgb = Buffer.alloc(N * N * 3);
const COL = { pos: [248, 190, 178], neg: [166, 222, 214], gap: [255, 255, 255] };
for (let row = 0; row < N; row++) {
  const x2 = (1 - (row + 0.5) / N) * TWO_PI; // x2 increases upward
  for (let col = 0; col < N; col++) {
    const x1 = ((col + 0.5) / N) * TWO_PI;
    const g = score(V, x1, x2);
    const c = g >= GAP ? COL.pos : g <= -GAP ? COL.neg : COL.gap;
    rgb.set(c, (row * N + col) * 3);
  }
}

const CRC_TABLE = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
function crc32(buf) {
  let c = 0xffffffff;
  for (const b of buf) c = CRC_TABLE[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function chunk(type, data) {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const td = Buffer.concat([Buffer.from(type, 'ascii'), data]);
  const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td));
  return Buffer.concat([len, td, crc]);
}
function encodePNG(w, h, pixels) {
  const raw = Buffer.alloc((w * 3 + 1) * h);
  for (let y = 0; y < h; y++) {
    raw[y * (w * 3 + 1)] = 0;
    pixels.copy(raw, y * (w * 3 + 1) + 1, y * w * 3, (y + 1) * w * 3);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8; ihdr[9] = 2; // 8-bit RGB
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0)),
  ]);
}

const outDir = __dirname;
fs.writeFileSync(path.join(outDir, 'havlicek-data.png'), encodePNG(N, N, rgb));

// ---------- training points ----------
const r = rng(1000 + seed);
const pos = [], neg = [];
while (pos.length < 20 || neg.length < 20) {
  const x = [r() * TWO_PI, r() * TWO_PI];
  const g = score(V, x[0], x[1]);
  if (g >= GAP && pos.length < 20) pos.push(x);
  else if (g <= -GAP && neg.length < 20) neg.push(x);
}
// Coordinates are in units of x/(2pi), i.e. [0,1]; the .tex scales them.
const fmt = (v) => (v / TWO_PI).toFixed(4);
let pts = '% generated by make_dataset_figures.js\n';
for (const p of pos) pts += `\\fill[ptA] (${fmt(p[0])},${fmt(p[1])}) circle[radius=\\ptrad];\n`;
for (const p of neg) pts += `\\fill[ptB] (${fmt(p[0])},${fmt(p[1])}) circle[radius=\\ptrad];\n`;
fs.writeFileSync(path.join(outDir, 'train-points.tex'), pts);

// ---------- 10x10 kernel of 5 + 5 training points ----------
const sub = [...pos.slice(0, 5), ...neg.slice(0, 5)];
const K = sub.map((a) => sub.map((b) => kernel(a, b)));
let kt = '% generated by make_dataset_figures.js; row i, column j, value K_ij\n';
K.forEach((row, i) => row.forEach((v, j) => {
  kt += `\\fill[kcell, fill opacity=${Math.max(0.06, v).toFixed(3)}] (${j},${-i}) rectangle ++(0.92,-0.92);\n`;
}));
fs.writeFileSync(path.join(outDir, 'kernel10.tex'), kt);

let within = 0, nw = 0, between = 0, nb = 0;
for (let i = 0; i < 10; i++) for (let j = 0; j < 10; j++) {
  if (i === j) continue;
  if ((i < 5) === (j < 5)) { within += K[i][j]; nw++; } else { between += K[i][j]; nb++; }
}

// A point inside the white gap, for the annotation badge.
let gapPt = [0.5, 0.5], best = 1;
for (let i = 5; i < 55; i++) for (let j = 5; j < 55; j++) {
  const x1 = (i / 60) * TWO_PI, x2 = (j / 60) * TWO_PI;
  const g = Math.abs(score(V, x1, x2));
  const d = Math.hypot(i / 60 - 0.5, j / 60 - 0.5);
  if (g < 0.03 && d < best) { best = d; gapPt = [i / 60, j / 60]; }
}

fs.writeFileSync(path.join(outDir, 'dataset-info.tex'), [
  '% generated by make_dataset_figures.js',
  `\\def\\dataseed{${seed}}`,
  `\\def\\fracpos{${(100 * frac.pos).toFixed(0)}}`,
  `\\def\\fracneg{${(100 * frac.neg).toFixed(0)}}`,
  `\\def\\fracgap{${(100 * frac.gap).toFixed(0)}}`,
  `\\def\\gapx{${gapPt[0].toFixed(3)}}`,
  `\\def\\gapy{${gapPt[1].toFixed(3)}}`,
  `\\def\\kwithin{${(within / nw).toFixed(2)}}`,
  `\\def\\kbetween{${(between / nb).toFixed(2)}}`,
  '',
].join('\n'));

console.log({ seed, frac, gapPt, kWithin: within / nw, kBetween: between / nb });
