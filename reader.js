// Sound Stamp mark reader for the browser — a port of the Python reference (Tools/ref: core.py, decode.py,
// localfit.py). Input: a grayscale image (Uint8Array, width, height). Output: the decoded payload or null.
// No dependencies; works in browsers and in Node (for the tests).

// ---------------- GF(256), poly 0x11D ----------------
const EXP = new Uint8Array(512), LOG = new Uint8Array(256);
{
  let x = 1;
  for (let i = 0; i < 255; i++) { EXP[i] = x; LOG[x] = i; x <<= 1; if (x & 0x100) x ^= 0x11d; }
  for (let i = 255; i < 512; i++) EXP[i] = EXP[i - 255];
}
const gmul = (a, b) => (a === 0 || b === 0) ? 0 : EXP[LOG[a] + LOG[b]];
const gdiv = (a, b) => a === 0 ? 0 : EXP[(LOG[a] + 255 - LOG[b]) % 255];
const gpow = (a, n) => EXP[(LOG[a] * n) % 255];
const ginv = a => EXP[255 - LOG[a]];
function peval(p, x) { let y = p[0]; for (let i = 1; i < p.length; i++) y = gmul(y, x) ^ p[i]; return y; }

// ---------------- Reed-Solomon RS(255,127), fcr=0 ----------------
const RS_N = 255, RS_K = 127, NSYM = 128;

function rsDecode(blockIn) {
  const block = Array.from(blockIn), n = block.length;
  const synd = new Array(NSYM);
  let any = 0;
  for (let i = 0; i < NSYM; i++) { synd[i] = peval(block, EXP[i]); any |= synd[i]; }
  if (!any) return block.slice(0, RS_K);
  let C = new Array(NSYM + 1).fill(0), B = new Array(NSYM + 1).fill(0);
  C[0] = 1; B[0] = 1;
  let L = 0, m = 1, b = 1;
  for (let r = 0; r < NSYM; r++) {
    let d = synd[r];
    for (let i = 1; i <= L; i++) d ^= gmul(C[i], synd[r - i]);
    if (d === 0) { m++; }
    else if (2 * L <= r) {
      const T = C.slice(), coef = gdiv(d, b);
      for (let i = 0; i < NSYM + 1 - m; i++) C[i + m] ^= gmul(coef, B[i]);
      L = r + 1 - L; B = T; b = d; m = 1;
    } else {
      const coef = gdiv(d, b);
      for (let i = 0; i < NSYM + 1 - m; i++) C[i + m] ^= gmul(coef, B[i]);
      m++;
    }
  }
  if (L > NSYM / 2) return null;
  const lam = C.slice(0, L + 1);
  const pos = [];
  for (let p = 0; p < n; p++) {
    const xinv = EXP[(255 - (n - 1 - p) % 255) % 255];
    let v = 0;
    for (let i = lam.length - 1; i >= 0; i--) v = gmul(v, xinv) ^ lam[i];
    if (v === 0) pos.push(p);
  }
  if (pos.length !== L) return null;
  const omega = new Array(NSYM).fill(0);
  for (let i = 0; i < NSYM; i++) for (let j = 0; j <= Math.min(i, L); j++) omega[i] ^= gmul(synd[i - j], lam[j]);
  for (const p of pos) {
    const X = EXP[(n - 1 - p) % 255], xinv = ginv(X);
    let om = 0;
    for (let i = NSYM - 1; i >= 0; i--) om = gmul(om, xinv) ^ omega[i];
    let der = 0;
    for (let i = 1; i < lam.length; i += 2) der ^= gmul(lam[i], gpow(xinv, i - 1));
    if (der === 0) return null;
    block[p] ^= gmul(X, gdiv(om, der));
  }
  for (let i = 0; i < NSYM; i++) if (peval(block, EXP[i]) !== 0) return null;
  return block.slice(0, RS_K);
}

// ---------------- Whitening ----------------
function whiten(data) {
  let x = 0x00a0d10a >>> 0;
  const out = new Uint8Array(data.length);
  for (let i = 0; i < data.length; i++) {
    x = (x ^ (x << 13)) >>> 0;
    x = (x ^ (x >>> 17)) >>> 0;
    x = (x ^ (x << 5)) >>> 0;
    out[i] = data[i] ^ (x & 0xff);
  }
  return out;
}

// ---------------- Layout ----------------
const R0 = 0.035, R1 = 0.43, TIMING_R = 0.4355, R1_WIDE = 0.475, TIMING_R_WIDE = 0.4805;
const MARKER_OFFSET = 0.052;
const LEVELS = Array.from({ length: 8 }, (_, i) => Math.round(155 * Math.pow(324 / 155, i / 7)));
const GEOMETRY = [[R0, R1, TIMING_R], [R0, R1_WIDE, TIMING_R_WIDE]];
const modulesFor = (r, pitch) => 8 * Math.floor(2 * Math.PI * r / pitch / 8);
const ALL_LEVELS = Array.from({ length: 16 }, (_, i) => i);
const _levels = {};

function level(i) {
  if (_levels[i]) return _levels[i];
  const layout = Math.floor(i / 8), d = i % 8;
  const [r0, r1, tr] = GEOMETRY[layout];
  const p = 1 / LEVELS[d];
  const nr = Math.floor((r1 - r0) / p + 1e-9);
  const rings = [];
  for (let k = 0; k < nr; k++) { const r = r0 + (k + 0.5) * p; rings.push([r, modulesFor(r, p)]); }
  const bits = rings.reduce((s, [, n]) => s + n, 0);
  const nbytes = Math.floor(bits / 8), nb = Math.floor(nbytes / RS_N);
  return (_levels[i] = { index: i, pitch: p, rings, timing: [tr, modulesFor(tr, p)], totalBits: bits,
    totalBytes: nbytes, nBlocks: nb, capacity: nb * RS_K, layout, r0 });
}

const MARKERS = { tl: [MARKER_OFFSET, MARKER_OFFSET], tr: [1 - MARKER_OFFSET, MARKER_OFFSET],
  bl: [MARKER_OFFSET, 1 - MARKER_OFFSET], br: [1 - MARKER_OFFSET, 1 - MARKER_OFFSET] };

// ---------------- Payload ----------------
const CODEC_OPUS = 1, CODEC_AAC = 2, CODEC_LYRA = 3, CODEC_CODEC2 = 4;
const LYRA_FRAME_BYTES = { 1: 4, 2: 6, 3: 8, 6: 15, 9: 23 };
const CODEC2_FRAMES = { 32: [8, 0.02], 24: [6, 0.02], 16: [8, 0.04], 13: [7, 0.04], 12: [6, 0.04], 7: [4, 0.04] };
const LOCKED_BIT = 0x80, VERSION = 3;

function frameBytes(codec, kbps) {
  if (codec === CODEC_CODEC2) { if (!(kbps in CODEC2_FRAMES)) throw new Error('codec2'); return CODEC2_FRAMES[kbps][0]; }
  if (codec !== CODEC_LYRA) return null;
  if (!(kbps in LYRA_FRAME_BYTES)) throw new Error('lyra');
  return LYRA_FRAME_BYTES[kbps];
}
const frameSeconds = (codec, kbps) => codec === CODEC_CODEC2 ? CODEC2_FRAMES[kbps][1] : 0.02;

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
function crc32(buf, len) {
  let c = 0xffffffff;
  for (let i = 0; i < len; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
const u16 = (d, i) => (d[i] << 8) | d[i + 1];
const u32 = (d, i) => ((d[i] << 24) >>> 0) + (d[i + 1] << 16) + (d[i + 2] << 8) + d[i + 3];
const UTF8 = new TextDecoder('utf-8', { fatal: true });

function payloadDecode(data) {
  try {
    if (data[0] !== 0x41 || data[1] !== 0x4d) return null;
    if (data[2] !== VERSION) return data[2] > VERSION && data[2] < 20 ? { newer: true } : null;
    const locked = !!(data[3] & LOCKED_BIT);
    const codec = data[3] & ~LOCKED_BIT, sr = data[4], kbps = data[5];
    const recorded = u32(data, 6);
    const tl = data[10];
    let i = 11;
    const titleBytes = data.slice(i, i + tl);
    if (titleBytes.length !== tl) return null;
    const title = UTF8.decode(titleBytes);
    i += tl;
    const packets = [];
    let sealed = null;
    if (locked) {
      const sl = u16(data, i);
      sealed = data.slice(i + 2, i + 2 + sl);
      if (sealed.length !== sl) return null;
      i += 2 + sl;
    } else {
      const np = u16(data, i);
      i += 2;
      const fb = frameBytes(codec, kbps);
      for (let k = 0; k < np; k++) {
        if (fb !== null) {
          if (i + fb > data.length) return null;
          packets.push(data.slice(i, i + fb)); i += fb; continue;
        }
        const ln = data[i];
        packets.push(data.slice(i + 1, i + 1 + ln)); i += 1 + ln;
      }
    }
    if (i + 4 > data.length) return null;
    if (u32(data, i) !== crc32(data, i)) return null;
    return { codec, sr, kbps, recorded, title, packets, locked, sealed, aad: data.slice(0, 11 + tl), bytes: i + 4 };
  } catch (e) { return null; }
}

function payloadFromBits(bits, lv) {
  const stream = new Uint8Array(lv.totalBytes);
  for (let i = 0; i < lv.totalBytes; i++) {
    let v = 0;
    for (let s = 0; s < 8; s++) v = (v << 1) | (bits[i * 8 + s] ? 1 : 0);
    stream[i] = v;
  }
  const w = whiten(stream), nb = lv.nBlocks;
  const out = new Uint8Array(nb * RS_K);
  for (let b = 0; b < nb; b++) {
    const blk = new Array(RS_N);
    for (let j = 0; j < RS_N; j++) blk[j] = w[j * nb + b];
    const m = rsDecode(blk);
    if (m === null) return null;
    out.set(m, b * RS_K);
  }
  return out;
}

// ---------------- Geometry helpers ----------------
function solve(A, b) {  // Gaussian elimination, A: n x n (array of arrays), b: n
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    if (Math.abs(M[c][c]) < 1e-12) return null;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((r, i) => r[n] / r[i]);
}

// 3x3 homography (row-major array of 9) mapping src[i] -> dst[i]
function perspective(src, dst) {
  const A = [], b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
  }
  const h = solve(A, b);
  return h ? [...h, 1] : null;
}
function mat3(a, b) {
  const r = new Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
    r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
  return r;
}
function apply(H, x, y) {
  const w = H[6] * x + H[7] * y + H[8];
  return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
}
const UNIT = [[0, 0], [1, 0], [1, 1], [0, 1]];

// ---------------- Image ----------------
class Gray {
  constructor(data, w, h) { this.d = data; this.w = w; this.h = h; }
  // bilinear, border replicate (cv2.remap INTER_LINEAR + BORDER_REPLICATE)
  at(x, y) {
    const w = this.w, h = this.h, d = this.d;
    let x0 = Math.floor(x), y0 = Math.floor(y);
    const fx = x - x0, fy = y - y0;
    const cx = v => v < 0 ? 0 : v >= w ? w - 1 : v, cy = v => v < 0 ? 0 : v >= h ? h - 1 : v;
    const xa = cx(x0), xb = cx(x0 + 1), ya = cy(y0) * w, yb = cy(y0 + 1) * w;
    return (d[ya + xa] * (1 - fx) + d[ya + xb] * fx) * (1 - fy) + (d[yb + xa] * (1 - fx) + d[yb + xb] * fx) * fy;
  }
}
// sample at Q-coord points (flat [x0,y0,x1,y1,...]) mapped by H
function sample(g, H, pts) {
  const n = pts.length / 2, out = new Float64Array(n);
  for (let i = 0; i < n; i++) { const [x, y] = apply(H, pts[2 * i], pts[2 * i + 1]); out[i] = g.at(x, y); }
  return out;
}

function percentile(arr, p) {  // numpy linear interpolation
  const a = Float64Array.from(arr).sort();
  const k = (a.length - 1) * p / 100, f = Math.floor(k), c = Math.min(f + 1, a.length - 1);
  return a[f] + (a[c] - a[f]) * (k - f);
}

function otsu(vals) {  // vals: Uint8 values; returns threshold (cv2 semantics: v > t is light)
  const hist = new Float64Array(256);
  for (const v of vals) hist[v]++;
  const total = vals.length;
  let sum = 0;
  for (let i = 0; i < 256; i++) sum += i * hist[i];
  let sumB = 0, wB = 0, best = -1, t = 0;
  for (let i = 0; i < 256; i++) {
    wB += hist[i]; if (wB === 0) continue;
    const wF = total - wB; if (wF === 0) break;
    sumB += i * hist[i];
    const mB = sumB / wB, mF = (sum - sumB) / wF, between = wB * wF * (mB - mF) * (mB - mF);
    if (between > best) { best = between; t = i; }
  }
  return t;
}

// 8-connected components of a binary n x n grid: {labels, stats:[{x,y,w,h,area,cx,cy}]}
function components(bin, n) {
  const lab = new Int32Array(n * n), stats = [null];
  let k = 0;
  const stack = new Int32Array(n * n);
  for (let s = 0; s < n * n; s++) {
    if (!bin[s] || lab[s]) continue;
    k++;
    let top = 0; stack[top++] = s; lab[s] = k;
    let minx = n, miny = n, maxx = -1, maxy = -1, area = 0, sx = 0, sy = 0;
    while (top) {
      const p = stack[--top], x = p % n, y = (p - x) / n;
      area++; sx += x; sy += y;
      if (x < minx) minx = x; if (x > maxx) maxx = x; if (y < miny) miny = y; if (y > maxy) maxy = y;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= n || yy >= n) continue;
        const q = yy * n + xx;
        if (bin[q] && !lab[q]) { lab[q] = k; stack[top++] = q; }
      }
    }
    stats.push({ x: minx, y: miny, w: maxx - minx + 1, h: maxy - miny + 1, area, cx: sx / area, cy: sy / area });
  }
  return { lab, stats };
}

// ---------------- Markers ----------------
const MARKER_WINDOW = 0.065;

function windowVals(g, H, center, half, n) {
  const pts = new Float64Array(n * n * 2), U = new Float64Array(n * n), V = new Float64Array(n * n);
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const i = r * n + c;
    U[i] = center[0] - half + (2 * half) * c / (n - 1);
    V[i] = center[1] - half + (2 * half) * r / (n - 1);
    pts[2 * i] = U[i]; pts[2 * i + 1] = V[i];
  }
  return { vals: sample(g, H, pts), U, V };
}

function findMarkerAll(g, H, center, half = 0.045, n = 100) {
  const { vals, U, V } = windowVals(g, H, center, half, n);
  const v8 = Uint8Array.from(vals, v => Math.max(0, Math.min(255, v)));
  const t = otsu(v8);
  let cnt = 0, su = 0, sv = 0, mn = 1e9, mx = -1e9;
  for (let i = 0; i < vals.length; i++) {
    if (vals[i] < mn) mn = vals[i]; if (vals[i] > mx) mx = vals[i];
    if (vals[i] > t) { cnt++; su += U[i]; sv += V[i]; }
  }
  if (cnt < 10 || mx - mn < 25) return [1, null];
  return [cnt / vals.length, [su / cnt, sv / cnt]];
}

function findMarker(g, H, center, half = MARKER_WINDOW, n = 120, retry = true) {
  const { vals, U, V } = windowVals(g, H, center, half, n);
  const v8 = Uint8Array.from(vals, v => Math.max(0, Math.min(255, v)));
  const t = otsu(v8);
  const bin = new Uint8Array(n * n);
  let cnt = 0, mn = 1e9, mx = -1e9;
  for (let i = 0; i < vals.length; i++) {
    if (vals[i] < mn) mn = vals[i]; if (vals[i] > mx) mx = vals[i];
    if (vals[i] > t) { bin[i] = 1; cnt++; }
  }
  if (cnt < 10 || mx - mn < 25) return [1, null];
  const { lab, stats } = components(bin, n);
  let best = 0, bestArea = 0, nearest = 0, nearestD = 1e9;
  for (let i = 1; i < stats.length; i++) {
    const s = stats[i];
    if (s.area < 10) continue;
    if (s.x === 0 || s.y === 0 || s.x + s.w >= n || s.y + s.h >= n) {
      const d = Math.hypot(s.cx - n / 2, s.cy - n / 2);
      if (d < nearestD) { nearest = i; nearestD = d; }
      continue;
    }
    if (s.area > bestArea) { best = i; bestArea = s.area; }
  }
  const centroid = k => {
    let su = 0, sv = 0, c = 0;
    for (let i = 0; i < lab.length; i++) if (lab[i] === k) { su += U[i]; sv += V[i]; c++; }
    return [su / c, sv / c];
  };
  if (best === 0) {
    if (nearest === 0 || !retry) return [1, null];
    return findMarker(g, H, centroid(nearest), half, n, false);
  }
  return [bestArea / (n * n), centroid(best)];
}

function shrink(quad, m) {
  const H = perspective(UNIT, quad), s = m / (1 + 2 * m);
  return [[s, s], [1 - s, s], [1 - s, 1 - s], [s, 1 - s]].map(([x, y]) => apply(H, x, y));
}

const DOT_CENTER_R = 0.008;
function orientationDot(g, H0, found) {
  const centre = found.map(([, [cu, cv]]) => {
    const pts = [];
    for (let a = 0; a < 5; a++) for (let b = 0; b < 5; b++)
      pts.push(cu - DOT_CENTER_R + DOT_CENTER_R * b / 2, cv - DOT_CENTER_R + DOT_CENTER_R * a / 2);
    const v = sample(g, H0, pts);
    return v.reduce((s, x) => s + x, 0) / v.length;
  });
  const lo = Math.min(...centre), hi = Math.max(...centre);
  if (hi - lo > 40) {
    const mid = (lo + hi) / 2;
    if (centre.filter(c => c > mid).length === 1) return centre.indexOf(hi);
  }
  const fr = found.map(f => f[0]);
  const j = fr.indexOf(Math.min(...fr));
  const others = fr.filter((_, i) => i !== j).sort((a, b) => a - b);
  return fr[j] > 0.75 * others[0] ? null : j;
}

const ORDER = ['tl', 'tr', 'br', 'bl'];
function tryQuad(g, quad, method) {
  const find = method === 'blob' ? findMarker : findMarkerAll;
  const H0 = perspective(UNIT, quad);
  if (!H0) return null;
  const pos = [[MARKER_OFFSET, MARKER_OFFSET], [1 - MARKER_OFFSET, MARKER_OFFSET],
    [1 - MARKER_OFFSET, 1 - MARKER_OFFSET], [MARKER_OFFSET, 1 - MARKER_OFFSET]];
  let found = pos.map(p => find(g, H0, p));
  if (found.some(f => f[1] === null)) return null;
  found = found.map(f => { const r = find(g, H0, f[1]); return r[1] !== null ? r : f; });
  const j = orientationDot(g, H0, found);
  if (j === null) return null;
  const src = [], dst = [];
  for (let p = 0; p < 4; p++) {
    src.push(MARKERS[ORDER[(p - j + 2 + 4) % 4]]);
    dst.push(apply(H0, found[p][1][0], found[p][1][1]));
  }
  return perspective(src, dst);
}

// ---------------- Timing ring / levels ----------------
function ringPts(r, n) {
  const pts = new Float64Array(2 * n);
  for (let k = 0; k < n; k++) { const th = (k + 0.5) * 2 * Math.PI / n; pts[2 * k] = 0.5 + r * Math.sin(th); pts[2 * k + 1] = 0.5 - r * Math.cos(th); }
  return pts;
}
function timingScore(g, H, lv) {
  const v = sample(g, H, ringPts(...lv.timing));
  let s = 0;
  for (let k = 0; k < v.length; k++) s += k % 2 === 0 ? v[k] : -v[k];
  return s;
}
const T_ = [1, 0, 0.5, 0, 1, 0.5, 0, 0, 1], TI = [1, 0, -0.5, 0, 1, -0.5, 0, 0, 1];
function rot(H, deg) {
  const a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  return mat3(mat3(mat3(H, T_), [c, -s, 0, s, c, 0, 0, 0, 1]), TI);
}
function scale(H, s) { return mat3(mat3(mat3(H, T_), [s, 0, 0, 0, s, 0, 0, 0, 1]), TI); }
function align(g, H, scales, lv) {
  let best = null;
  for (const s of scales) {
    const Hs = scale(H, s);
    for (let k = 0; k <= 16; k++) {
      const d = -0.2 + 0.025 * k, Hr = rot(Hs, d), sc = timingScore(g, Hr, lv);
      if (best === null || sc > best[0]) best = [sc, Hr];
    }
  }
  return best;
}
function timingNorm(g, H, lv) {
  const v = sample(g, H, ringPts(...lv.timing));
  const spread = percentile(v, 90) - percentile(v, 10);
  if (spread < 1) return 0;
  let e = 0, o = 0, ne = 0, no = 0;
  for (let k = 0; k < v.length; k++) if (k % 2 === 0) { e += v[k]; ne++; } else { o += v[k]; no++; }
  return (e / ne - o / no) / spread;
}
function detectLevels(g, H) {
  return ALL_LEVELS.map(i => { const lv = level(i), Ha = align(g, H, [1], lv)[1]; return [timingNorm(g, Ha, lv), i, Ha]; })
    .sort((a, b) => b[0] - a[0]);
}

// ---------------- Module tables ----------------
const _tables = {};
function tables(lv) {
  if (_tables[lv.index]) return _tables[lv.index];
  const MOD = [], THETA = [], RADIUS = [], RING = [], SECT = [];
  lv.rings.forEach(([r, n], ri) => {
    for (let k = 0; k < n; k++) {
      const th = (k + 0.5) * 2 * Math.PI / n;
      MOD.push(0.5 + r * Math.sin(th), 0.5 - r * Math.cos(th));
      THETA.push(th); RADIUS.push(r); RING.push(ri); SECT.push(Math.floor(k * 8 / n));
    }
  });
  const p = lv.pitch, OFFS = [];
  for (const dx of [-0.15, 0, 0.15]) for (const dy of [-0.15, 0, 0.15]) OFFS.push([dx * p, dy * p]);
  const groups = new Map();
  for (let i = 0; i < RING.length; i++) {
    const key = RING[i] * 8 + SECT[i];
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(i);
  }
  return (_tables[lv.index] = { MOD, THETA, RADIUS, RING, OFFS, GROUPS: [...groups.values()], n: RING.length });
}

const THRESH_FRAC = 0.5, TOP_LEVELS = 2;
function toBits(vals, lv) {
  const T = tables(lv), bits = new Uint8Array(T.n);
  for (const m of T.GROUPS) {
    const v = m.map(i => vals[i]);
    const lo = percentile(v, 20), hi = percentile(v, 80), t = lo + THRESH_FRAC * (hi - lo);
    for (const i of m) bits[i] = vals[i] > t ? 1 : 0;
  }
  return bits;
}
function finish(data, i) {
  const p = data !== null ? payloadDecode(data) : null;
  if (p) p.level = i;
  return p;
}
function readDirect(g, H, i) {
  const lv = level(i), T = tables(lv), no = T.OFFS.length;
  const pts = new Float64Array(T.n * no * 2);
  for (let m = 0; m < T.n; m++) for (let o = 0; o < no; o++) {
    pts[2 * (m * no + o)] = T.MOD[2 * m] + T.OFFS[o][0];
    pts[2 * (m * no + o) + 1] = T.MOD[2 * m + 1] + T.OFFS[o][1];
  }
  const s = sample(g, H, pts), vals = new Float64Array(T.n);
  for (let m = 0; m < T.n; m++) { let a = 0; for (let o = 0; o < no; o++) a += s[m * no + o]; vals[m] = a / no; }
  return finish(payloadFromBits(toBits(vals, lv), lv), i);
}

// ---------------- Local mesh (lens bending) ----------------
const N_SECT = 16, BAND = 6;
const _cells = {};
function cells(lv) {
  if (_cells[lv.index]) return _cells[lv.index];
  const T = tables(lv), nBand = Math.ceil(lv.rings.length / BAND);
  const CELL = Array.from({ length: N_SECT }, () => Array.from({ length: nBand }, () => []));
  for (let i = 0; i < T.n; i++) {
    const s = Math.min(Math.floor(T.THETA[i] / (2 * Math.PI) * N_SECT), N_SECT - 1);
    CELL[s][Math.floor(T.RING[i] / BAND)].push(i);
  }
  return (_cells[lv.index] = { T, nBand, CELL });
}
function sampleMod(g, H, C, idx, dt, dr, offs) {
  const no = offs.length, pts = new Float64Array(idx.length * no * 2);
  idx.forEach((m, j) => {
    const r = C.T.RADIUS[m] + dr, th = C.T.THETA[m] + dt / r;
    const px = 0.5 + r * Math.sin(th), py = 0.5 - r * Math.cos(th);
    for (let o = 0; o < no; o++) { pts[2 * (j * no + o)] = px + offs[o][0]; pts[2 * (j * no + o) + 1] = py + offs[o][1]; }
  });
  const s = sample(g, H, pts), out = new Float64Array(idx.length);
  for (let j = 0; j < idx.length; j++) { let a = 0; for (let o = 0; o < no; o++) a += s[j * no + o]; out[j] = a / no; }
  return out;
}
function sep(v) {
  if (v.length === 0) return 0;
  const lo = percentile(v, 20), hi = percentile(v, 80), t = (lo + hi) / 2;
  let na = 0, nb = 0, sa = 0, sb = 0, s = 0, s2 = 0;
  for (const x of v) { s += x; s2 += x * x; if (x > t) { na++; sa += x; } else { nb++; sb += x; } }
  if (na < 3 || nb < 3) return 0;
  const n = v.length, mean = s / n, variance = s2 / n - mean * mean;
  return na * nb / (n * n) * Math.pow(sa / na - sb / nb, 2) / (variance + 1e-9);
}
function fitMesh(g, H, lv) {
  const C = cells(lv), p = lv.pitch, center = [[0, 0]];
  const dts = [], drs = [];
  for (let k = 0; k <= 10; k++) dts.push((-0.35 + 0.07 * k) * p);
  for (let k = 0; k <= 6; k++) drs.push((-0.3 + 0.1 * k) * p);
  const mesh = Array.from({ length: N_SECT }, () => Array.from({ length: C.nBand }, () => [0, 0]));
  for (let s = 0; s < N_SECT; s++) {
    let pdt = 0, pdr = 0;
    for (let b = 0; b < C.nBand; b++) {
      const idx = C.CELL[s][b];
      let best = [-1, pdt, pdr];
      for (const dt0 of dts) for (const dr0 of drs) {
        const dt = pdt + dt0, dr = pdr + dr0, sc = sep(sampleMod(g, H, C, idx, dt, dr, center));
        if (sc > best[0]) best = [sc, dt, dr];
      }
      pdt = best[1]; pdr = best[2];
      mesh[s][b] = [pdt, pdr];
    }
  }
  return mesh.map((row, s) => row.map((v, b) => {
    const a = mesh[(s + N_SECT - 1) % N_SECT][b], c = mesh[(s + 1) % N_SECT][b];
    return [(a[0] + 2 * v[0] + c[0]) / 4, (a[1] + 2 * v[1] + c[1]) / 4];
  }));
}
function readMesh(g, Hs, i) {
  const lv = level(i), C = cells(lv);
  for (const H of Hs) {
    const mesh = fitMesh(g, H, lv), vals = new Float64Array(C.T.n);
    for (let s = 0; s < N_SECT; s++) for (let b = 0; b < C.nBand; b++) {
      const idx = C.CELL[s][b];
      const v = sampleMod(g, H, C, idx, mesh[s][b][0], mesh[s][b][1], C.T.OFFS);
      idx.forEach((m, j) => { vals[m] = v[j]; });
    }
    const p = finish(payloadFromBits(toBits(vals, lv), lv), i);
    if (p) return p;
  }
  return null;
}

// ---------------- Decode ----------------
const MARGIN = 96 / 1856, MESH_MIN_TIMING = 0.3, MESH_TRIES_PER_LEVEL = 2;
const CHECK = [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]];

function decode(g, quads, opts = {}) {
  const aligned = [], tried = [];
  for (const method of ['blob', 'all']) for (const q of quads) for (const cand of [q, shrink(q, MARGIN)]) {
    const H = tryQuad(g, cand, method);
    if (H === null) continue;
    const dup = tried.some(h => CHECK.every(([x, y]) => {
      const a = apply(H, x, y), b = apply(h, x, y);
      return Math.abs(a[0] - b[0]) < 0.5 && Math.abs(a[1] - b[1]) < 0.5;
    }));
    if (dup) continue;
    tried.push(H);
    const levels = detectLevels(g, H).slice(0, TOP_LEVELS);
    for (const [, i, Ha] of levels) { const p = readDirect(g, Ha, i); if (p) { p.H = Ha; return p; } }
    aligned.push([levels[0][0], H]);
  }
  if (!aligned.length || opts.noMesh) return null;
  const scales = [];
  for (let s = 0.96; s <= 1.0401; s += 0.002) scales.push(s);
  const ranked = [];
  for (const [, H] of aligned) for (const i of ALL_LEVELS) {
    const lv = level(i), Hs = align(g, H, scales, lv)[1];
    ranked.push([Math.max(timingNorm(g, H, lv), timingNorm(g, Hs, lv)), H, Hs, i]);
  }
  ranked.sort((a, b) => b[0] - a[0]);
  const levels = [], perLevel = {};
  for (const [t, H, Hs, i] of ranked) {
    if (t < MESH_MIN_TIMING) break;
    if (!(i in perLevel)) {
      if (levels.length >= TOP_LEVELS) continue;
      levels.push(i); perLevel[i] = 0;
    }
    if (perLevel[i] >= MESH_TRIES_PER_LEVEL) continue;
    perLevel[i]++;
    const p = readMesh(g, [H, Hs], i);
    if (p) { p.H = H; return p; }
  }
  return null;
}

// ---------------- Finding the dark square in a photo ----------------
// The mark is a dark square on light paper or a light screen. Threshold a small copy, take the large dark
// connected regions and fit a quad to each one's outline (extreme points along the two diagonals and the
// two axes). The decoder's marker search fixes small errors in the corners.
function findQuads(g, maxSide = 480) {
  const s = Math.min(1, maxSide / Math.max(g.w, g.h));
  const w = Math.max(1, Math.round(g.w * s)), h = Math.max(1, Math.round(g.h * s));
  const small = new Uint8Array(w * h);
  // box-average downscale
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const x0 = Math.floor(x / s), x1 = Math.max(x0 + 1, Math.floor((x + 1) / s));
    const y0 = Math.floor(y / s), y1 = Math.max(y0 + 1, Math.floor((y + 1) / s));
    let a = 0, c = 0;
    for (let yy = y0; yy < y1 && yy < g.h; yy += 1) for (let xx = x0; xx < x1 && xx < g.w; xx += 1) { a += g.d[yy * g.w + xx]; c++; }
    small[y * w + x] = c ? a / c : 0;
  }
  const quads = [];
  const t0 = otsu(small);
  for (const t of [t0, t0 * 0.75, Math.min(250, t0 * 1.25)]) {
    const bin = new Uint8Array(w * h);
    for (let i = 0; i < bin.length; i++) bin[i] = small[i] <= t ? 1 : 0;
    const cand = darkRegions(bin, w, h);
    for (const q of cand) quads.push(q.map(([x, y]) => [(x + 0.5) / s - 0.5, (y + 0.5) / s - 0.5]));
  }
  // drop near-duplicates (the three thresholds often find the same square)
  const tol = 0.012 * Math.max(g.w, g.h), uniq = [];
  for (const q of quads) if (!uniq.some(u => u.every((p, i) => Math.hypot(p[0] - q[i][0], p[1] - q[i][1]) < tol))) uniq.push(q);
  return uniq;
}

function darkRegions(bin, w, h) {
  // components on a w x h grid (4-connected is enough here)
  const lab = new Int32Array(w * h), out = [];
  const stack = new Int32Array(w * h);
  let k = 0;
  for (let s0 = 0; s0 < w * h; s0++) {
    if (!bin[s0] || lab[s0]) continue;
    k++;
    let top = 0; stack[top++] = s0; lab[s0] = k;
    const pts = [];
    let touches = false;
    while (top) {
      const p = stack[--top], x = p % w, y = (p - x) / w;
      pts.push(p);
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1) touches = true;
      if (x > 0 && bin[p - 1] && !lab[p - 1]) { lab[p - 1] = k; stack[top++] = p - 1; }
      if (x < w - 1 && bin[p + 1] && !lab[p + 1]) { lab[p + 1] = k; stack[top++] = p + 1; }
      if (y > 0 && bin[p - w] && !lab[p - w]) { lab[p - w] = k; stack[top++] = p - w; }
      if (y < h - 1 && bin[p + w] && !lab[p + w]) { lab[p + w] = k; stack[top++] = p + w; }
    }
    if (pts.length < w * h * 0.01) continue;
    // quad from extreme points; try diagonal directions and axis directions (for a 45° turned mark)
    for (const dirs of [[[-1, -1], [1, -1], [1, 1], [-1, 1]], [[0, -1], [1, 0], [0, 1], [-1, 0]]]) {
      const q = dirs.map(([dx, dy]) => {
        let best = -1e9, bp = 0;
        for (const p of pts) { const x = p % w, y = (p - x) / w, v = x * dx + y * dy; if (v > best) { best = v; bp = p; } }
        return [bp % w, Math.floor(bp / w)];
      });
      const area = Math.abs(polyArea(q));
      if (area < w * h * 0.02) continue;
      const sides = q.map((p, i) => Math.hypot(p[0] - q[(i + 1) % 4][0], p[1] - q[(i + 1) % 4][1]));
      if (Math.min(...sides) / Math.max(...sides) < 0.45) continue;
      // order clockwise starting top-left as seen
      out.push({ q: orderQuad(q), area, touches });
    }
  }
  out.sort((a, b) => (a.touches - b.touches) || (b.area - a.area));
  return out.slice(0, 4).map(o => o.q);
}
function polyArea(q) { let a = 0; for (let i = 0; i < 4; i++) { const [x1, y1] = q[i], [x2, y2] = q[(i + 1) % 4]; a += x1 * y2 - x2 * y1; } return a / 2; }
function orderQuad(q) {
  const cx = q.reduce((s, p) => s + p[0], 0) / 4, cy = q.reduce((s, p) => s + p[1], 0) / 4;
  const sorted = q.slice().sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx));
  // atan2 order is clockwise on screen (y down) starting from the left; rotate so the first is top-left-most
  let start = 0, best = 1e18;
  sorted.forEach((p, i) => { const v = p[0] + p[1]; if (v < best) { best = v; start = i; } });
  return [0, 1, 2, 3].map(i => sorted[(start + i) % 4]);
}

// ---------------- Live guidance ----------------
// For the live camera: find the mark on a small frame (a few ms), confirm it by its corner circles and say
// what to fix before a photo is worth reading. Sizes are relative to the frame's short side.
const GUIDE = { minSide: 0.45, maxSide: 0.88, edge: 0.02, center: 0.12, tilt: 0.12, dark: 70 };
function guide(gray, w, h) {
  const g = new Gray(gray, w, h);
  for (const q of findQuads(g, 320)) {
    if (!tryQuad(g, q, 'blob') && !tryQuad(g, shrink(q, MARGIN), 'blob')) continue;
    const S = Math.min(w, h), sides = q.map((p, i) => Math.hypot(p[0] - q[(i + 1) % 4][0], p[1] - q[(i + 1) % 4][1]));
    const side = sides.reduce((a, b) => a + b) / 4 / S;
    const cx = q.reduce((a, p) => a + p[0], 0) / 4, cy = q.reduce((a, p) => a + p[1], 0) / 4;
    const off = Math.hypot(cx - w / 2, cy - h / 2) / S;
    const edge = Math.min(...q.map(([x, y]) => Math.min(x, y, w - 1 - x, h - 1 - y))) / S;
    const tilt = Math.max(Math.abs(sides[0] - sides[2]) / Math.max(sides[0], sides[2]), Math.abs(sides[1] - sides[3]) / Math.max(sides[1], sides[3]));
    const H = perspective(UNIT, q), pts = [];
    for (let a = 1; a < 16; a++) for (let b = 1; b < 16; b++) pts.push(a / 16, b / 16);
    const light = percentile(Array.from(sample(g, H, pts)), 90);
    const hint = light < GUIDE.dark ? 'dark' : side < GUIDE.minSide ? 'closer' : (side > GUIDE.maxSide || edge < GUIDE.edge) ? 'further'
      : off > GUIDE.center ? 'center' : tilt > GUIDE.tilt ? 'tilt' : 'ok';
    return { found: true, quad: q, hint, side, off, edge, tilt, light };
  }
  return { found: false, hint: 'none' };
}

// ---------------- Public ----------------
const CODEC_NAMES = { 1: 'Opus', 2: 'AAC', 3: 'Lyra', 4: 'Codec 2' };
function describe(p) {
  const seconds = p.locked ? null : p.packets.length * frameSeconds(p.codec, p.kbps);
  const lv = level(p.level);
  return { title: p.title, codec: CODEC_NAMES[p.codec] || `#${p.codec}`, voice: p.codec === CODEC_LYRA || p.codec === CODEC_CODEC2,
    kbps: p.codec === CODEC_LYRA ? { 1: 1.6, 2: 2.4, 3: 3.2, 6: 6, 9: 9.2 }[p.kbps] : p.kbps,
    seconds, locked: p.locked, layout: lv.layout === 0 ? 'ring' : 'wide', level: p.level,
    recorded: p.recorded ? new Date(Date.UTC(2020, 0, 1) + p.recorded * 60000) : null };
}

// gray: Uint8Array (w*h). Returns {payload, info, quad} or {newer:true} or null.
// Lens barrel distortion (wide phone cameras, e.g. old Android): build an image where
// ideal point p is sampled at c + (p-c)*(1 + k*r^2), r normalised by the half-diagonal.
function undistort(g, k) {
  const w = g.w, h = g.h, cx = w / 2, cy = h / 2, R = Math.hypot(cx, cy), out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const dy = (y - cy) / R;
    for (let x = 0; x < w; x++) {
      const dx = (x - cx) / R, f = 1 + k * (dx * dx + dy * dy);
      out[y * w + x] = g.at(cx + dx * f * R, cy + dy * f * R) + 0.5;
    }
  }
  return new Gray(out, w, h);
}
function undistortPoint(g, k, [x, y]) {  // inverse of the mapping above (fixed point)
  const cx = g.w / 2, cy = g.h / 2, R = Math.hypot(cx, cy);
  const ux = (x - cx) / R, uy = (y - cy) / R; let px = ux, py = uy;
  for (let i = 0; i < 8; i++) { const f = 1 + k * (px * px + py * py); px = ux / f; py = uy / f; }
  return [cx + px * R, cy + py * R];
}
const LENS_K = [0.03, 0.015];

function readMark(gray, w, h, opts = {}) {
  const g = new Gray(gray, w, h);
  const quads = opts.quads || findQuads(g);
  if (!quads.length) return null;
  // Without a lens fix first, then with it. opts.lensK picks the variants (the page runs them in parallel workers).
  const ks = opts.lensK || (opts.lens === false ? [0] : [0, ...LENS_K]);
  let p = null;
  for (const k of ks) {
    p = k ? decode(undistort(g, k), quads.map(q => q.map(pt => undistortPoint(g, k, pt))), opts) : decode(g, quads, opts);
    if (p) { p.lens = k; break; }
  }
  if (!p) return null;
  if (p.newer) return { newer: true };
  return { payload: p, info: describe(p), H: p.H };
}

function toGray(rgba, w, h) {  // from canvas ImageData (same weights as cv2 RGB2GRAY)
  const g = new Uint8Array(w * h);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = (rgba[j] * 299 + rgba[j + 1] * 587 + rgba[j + 2] * 114 + 500) / 1000;
  return g;
}

const SoundStampReader = { readMark, guide, toGray, findQuads: (d, w, h) => findQuads(new Gray(d, w, h)),
  decode: (d, w, h, quads, opts) => decode(new Gray(d, w, h), quads, opts), payloadDecode, level, rsDecode, whiten, apply };
if (typeof module !== 'undefined') module.exports = SoundStampReader;
if (typeof window !== "undefined") window.SoundStampReader = SoundStampReader;
if (typeof self !== "undefined") self.SoundStampReader = SoundStampReader;
