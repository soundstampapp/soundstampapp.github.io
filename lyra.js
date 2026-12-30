// Lyra model and codebooks: © Google LLC, Apache License 2.0 (see LICENSE-lyra.txt).
// Lyra 1.3.2 decoder (the «lyragan» network + Lyra's residual vector quantizer) in plain JavaScript.
// The network is the app's own lyragan.tflite, exported to lyragan.json (graph) + lyragan.bin (weights) by
// Tools/lyra-web/export.py and run here by a small interpreter for the 17 operators it uses. Quantized (int8)
// layers are computed in float on their dequantized values and re-quantized after each op, which tracks the
// integer kernels to within one quantization step.
// Frame format on a mark (same as lyra_ref.py / LyraCodec.swift): one 4-bit codebook index per quantizer,
// first quantizer in the high nibble; 20 ms of 16 kHz audio (320 samples) per frame.

(function (root) {
  const FEATURES = 64, FRAME = 320;
  const BYTES = { 1: 4, 2: 6, 3: 8, 6: 15, 9: 23 };

  function typedView(bin, t) {
    const b = bin.slice(t.off, t.off + t.len);
    switch (t.type) {
      case 'FLOAT32': return new Float32Array(b);
      case 'INT32': return new Int32Array(b);
      case 'INT8': return new Int8Array(b);
      default: throw new Error('tensor type ' + t.type);
    }
  }
  const size = shape => shape.reduce((a, b) => a * b, 1);

  // Constant tensor -> Float32Array of real values (int8/int32 dequantized per channel when quantized).
  function constFloat(bin, t) {
    const raw = typedView(bin, t);
    if (!t.scale || t.type === 'FLOAT32') return t.type === 'FLOAT32' ? raw : Float32Array.from(raw);
    const out = new Float32Array(raw.length);
    if (t.scale.length === 1) { const s = t.scale[0], z = t.zp[0]; for (let i = 0; i < raw.length; i++) out[i] = (raw[i] - z) * s; return out; }
    const dim = t.qdim, sh = t.shape, inner = size(sh.slice(dim + 1)), n = sh[dim];
    for (let i = 0; i < raw.length; i++) { const c = Math.floor(i / inner) % n; out[i] = (raw[i] - t.zp[c]) * t.scale[c]; }
    return out;
  }

  class Graph {
    constructor(json, bin) {
      this.g = json; this.bin = bin; this.vars = new Map();
      this.subs = json.subgraphs.map(sg => ({
        sg, consts: sg.tensors.map(t => t.off !== undefined && t.type !== 'RESOURCE' ? (t.type === 'INT32' && !t.scale ? typedView(bin, t) : constFloat(bin, t)) : null)
      }));
      this.initDone = false;
    }
    reset() { this.vars.clear(); this.initDone = false; }

    run(subIndex, input) {
      const { sg, consts } = this.subs[subIndex];
      const T = sg.tensors, val = new Array(T.length), handle = new Array(T.length);
      for (let i = 0; i < T.length; i++) if (consts[i]) val[i] = consts[i];
      if (input) val[sg.inputs[0]] = input;
      const q = (i, x) => requant(T[i], x);   // keep int8 tensors on their quantization grid
      for (const op of sg.ops) {
        const I = op.i, O = op.o, P = op.opts, sh = k => T[I[k]].shape, osh = O.length ? T[O[0]].shape : null;
        switch (op.op) {
          case 'CALL_ONCE':
            if (!this.initDone) { this.initDone = true; this.run(P.init); }
            break;
          case 'VAR_HANDLE': handle[O[0]] = P.sharedName; break;
          case 'READ_VARIABLE': val[O[0]] = this.vars.get(handle[I[0]]); break;
          case 'ASSIGN_VARIABLE': this.vars.set(handle[I[0]], Float32Array.from(val[I[1]])); break;
          case 'RESHAPE': val[O[0]] = val[I[0]]; break;
          case 'QUANTIZE': val[O[0]] = q(O[0], val[I[0]]); break;
          case 'DEQUANTIZE': val[O[0]] = val[I[0]]; break;
          case 'LEAKY_RELU': {
            const x = val[I[0]], a = P.alpha, y = new Float32Array(x.length), ti = T[I[0]], to = T[O[0]];
            if (ti.type === 'INT8' && to.type === 'INT8') {
              // integer kernel: output = zp + round((q_in - zp_in) * (x >= 0 ? s_in / s_out : alpha * s_in / s_out))
              const si = ti.scale[0], so = to.scale[0], zo = to.zp[0], mp = Math.round(256 * si / so) / 256, mn = Math.round(256 * Math.fround(a) * si / so) / 256;   // XNNPACK keeps these multipliers in Q8
              for (let k = 0; k < x.length; k++) {
                const qi = Math.round(x[k] / si);
                let v = Math.round(qi * (qi >= 0 ? mp : mn)) + zo; v = v < -128 ? -128 : v > 127 ? 127 : v;
                y[k] = (v - zo) * so;
              }
              val[O[0]] = y; break;
            }
            for (let k = 0; k < x.length; k++) y[k] = x[k] >= 0 ? x[k] : a * x[k];
            val[O[0]] = q(O[0], y); break;
          }
          case 'ADD': case 'SUB': val[O[0]] = q(O[0], binary(val[I[0]], sh(0), val[I[1]], sh(1), osh, op.op === 'ADD')); break;
          case 'CONCATENATION': val[O[0]] = q(O[0], concat(I.map(k => val[k]), I.map(k => T[k].shape), P.axis, osh)); break;
          case 'STRIDED_SLICE': val[O[0]] = stridedSlice(val[I[0]], sh(0), val[I[1]], val[I[2]], val[I[3]], P, osh); break;
          case 'SPLIT': {
            const axis = val[I[0]][0], parts = split(val[I[1]], sh(1), axis, O.length);
            O.forEach((o, k) => { val[o] = parts[k]; }); break;
          }
          case 'CONV_2D': val[O[0]] = q(O[0], conv2d(val[I[0]], sh(0), val[I[1]], sh(1), I[2] >= 0 ? val[I[2]] : null, P, osh)); break;
          case 'DEPTHWISE_CONV_2D': val[O[0]] = q(O[0], depthwise(val[I[0]], sh(0), val[I[1]], sh(1), val[I[2]], P, osh)); break;
          case 'TRANSPOSE_CONV': val[O[0]] = q(O[0], transposeConv(val[I[2]], T[I[2]].shape, val[I[1]], T[I[1]].shape, I.length > 3 && I[3] >= 0 ? val[I[3]] : null, P, osh)); break;
          default: throw new Error('op ' + op.op);
        }
      }
      if (subIndex === 0) this.lastVals = val;
      return sg.outputs.map(o => val[o]);
    }
  }

  function requant(t, x) {
    if (t.type !== 'INT8' || !t.scale) return x;
    const s = t.scale[0], z = t.zp[0], y = new Float32Array(x.length);
    for (let k = 0; k < x.length; k++) { let v = Math.round(x[k] / s) + z; v = v < -128 ? -128 : v > 127 ? 127 : v; y[k] = (v - z) * s; }
    return y;
  }
  function strides(shape) { const s = new Array(shape.length); let a = 1; for (let i = shape.length - 1; i >= 0; i--) { s[i] = a; a *= shape[i]; } return s; }
  function binary(a, as, b, bs, os, add) {
    const n = size(os), out = new Float32Array(n), r = os.length;
    const pa = new Array(r - as.length).fill(1).concat(as), pb = new Array(r - bs.length).fill(1).concat(bs);
    const sa = strides(pa), sb = strides(pb), so = strides(os);
    for (let i = 0; i < n; i++) {
      let ia = 0, ib = 0, rem = i;
      for (let d = 0; d < r; d++) { const c = Math.floor(rem / so[d]); rem -= c * so[d]; if (pa[d] > 1) ia += c * sa[d]; if (pb[d] > 1) ib += c * sb[d]; }
      out[i] = add ? a[ia] + b[ib] : a[ia] - b[ib];
    }
    return out;
  }
  function concat(xs, shapes, axis, os) {
    const r = os.length; if (axis < 0) axis += r;
    const outer = size(os.slice(0, axis)), out = new Float32Array(size(os));
    let pos = 0;
    for (let o = 0; o < outer; o++) for (let k = 0; k < xs.length; k++) {
      const chunk = size(shapes[k].slice(axis)); out.set(xs[k].subarray(o * chunk, (o + 1) * chunk), pos); pos += chunk;
    }
    return out;
  }
  function split(x, shape, axis, n) {
    const r = shape.length; if (axis < 0) axis += r;
    const outer = size(shape.slice(0, axis)), part = shape[axis] / n, inner = size(shape.slice(axis + 1));
    const parts = [];
    for (let k = 0; k < n; k++) {
      const y = new Float32Array(outer * part * inner);
      for (let o = 0; o < outer; o++) y.set(x.subarray((o * shape[axis] + k * part) * inner, (o * shape[axis] + (k + 1) * part) * inner), o * part * inner);
      parts.push(y);
    }
    return parts;
  }
  function stridedSlice(x, shape, begin, end, st, P, os) {
    const r = shape.length, b = [], s = [];
    for (let d = 0; d < r; d++) {
      let bb = (P.beginMask >> d) & 1 ? (st[d] > 0 ? 0 : shape[d] - 1) : begin[d];
      if (bb < 0) bb += shape[d];
      b.push(bb); s.push(st[d]);
    }
    const so = strides(os), si = strides(shape), n = size(os), out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let rem = i, src = 0;
      for (let d = 0; d < r; d++) { const c = Math.floor(rem / so[d]); rem -= c * so[d]; src += (b[d] + c * s[d]) * si[d]; }
      out[i] = x[src];
    }
    return out;
  }
  // NHWC with W = 1 throughout this network: treat as [H, C].
  function conv2d(x, xs, w, ws, bias, P, os) {
    // Grouped convolution when the filter has fewer input channels than the input (TFLite CONV_2D groups).
    const [Co, KH, , Ci] = ws, H = xs[1], C = xs[3], OH = os[1], sh = P.strideH, dh = P.dilationHFactor || 1;
    const groups = C / Ci, perGroup = Co / groups;
    const out = new Float32Array(OH * Co);
    for (let oh = 0; oh < OH; oh++) for (let co = 0; co < Co; co++) {
      let acc = bias ? bias[co] : 0;
      const cin0 = Math.floor(co / perGroup) * Ci;
      for (let kh = 0; kh < KH; kh++) {
        const ih = oh * sh + kh * dh; if (ih < 0 || ih >= H) continue;
        const xo = ih * C + cin0, wo = (co * KH + kh) * Ci;
        for (let ci = 0; ci < Ci; ci++) acc += x[xo + ci] * w[wo + ci];
      }
      out[oh * Co + co] = acc;
    }
    return out;
  }
  function depthwise(x, xs, w, ws, bias, P, os) {
    const KH = ws[1], C = ws[3], H = xs[1], OH = os[1], sh = P.strideH, dh = P.dilationHFactor || 1;
    const out = new Float32Array(OH * C);
    for (let oh = 0; oh < OH; oh++) for (let c = 0; c < C; c++) {
      let acc = bias ? bias[c] : 0;
      for (let kh = 0; kh < KH; kh++) { const ih = oh * sh + kh * dh; if (ih >= 0 && ih < H) acc += x[ih * C + c] * w[kh * C + c]; }
      out[oh * C + c] = acc;
    }
    return out;
  }
  function transposeConv(x, xs, w, ws, bias, P, os) {
    const [Co, KH, , Ci] = ws, H = xs[1], OH = os[1], sh = P.strideH;
    const total = Math.max((H - 1) * sh + KH - OH, 0), pad = P.padding === 'SAME' ? Math.floor(total / 2) : 0;
    const out = new Float32Array(OH * Co);
    if (bias) for (let oh = 0; oh < OH; oh++) for (let co = 0; co < Co; co++) out[oh * Co + co] = bias[co];
    for (let ih = 0; ih < H; ih++) for (let kh = 0; kh < KH; kh++) {
      const oh = ih * sh + kh - pad; if (oh < 0 || oh >= OH) continue;
      for (let co = 0; co < Co; co++) {
        let acc = 0; const wo = (co * KH + kh) * Ci, xo = ih * Ci;
        for (let ci = 0; ci < Ci; ci++) acc += x[xo + ci] * w[wo + ci];
        out[oh * Co + co] += acc;
      }
    }
    return out;
  }

  // ---- Lyra decoder ----
  class LyraDecoder {
    constructor(graphJson, graphBin, codebooks) {   // codebooks: Float32Array 46*16*64
      this.graph = new Graph(graphJson, graphBin);
      this.cb = codebooks;
    }
    features(frame) {
      const f = new Float32Array(FEATURES);
      for (let b = 0; b < frame.length; b++) for (const [k, j] of [[2 * b, frame[b] >> 4], [2 * b + 1, frame[b] & 15]]) {
        const o = (k * 16 + j) * FEATURES;
        for (let i = 0; i < FEATURES; i++) f[i] += this.cb[o + i];
      }
      return f;
    }
    decodeFrame(frame) { return this.graph.run(0, this.features(frame))[0]; }
    // frames: array of Uint8Array -> Float32Array of samples (16 kHz), clipped to -1..1
    decode(frames, kbps) {
      if (BYTES[kbps] === undefined) throw new Error('Lyra bitrate');
      this.graph.reset();
      const out = new Float32Array(frames.length * FRAME);
      frames.forEach((fr, k) => {
        const y = this.decodeFrame(fr);
        for (let i = 0; i < FRAME; i++) out[k * FRAME + i] = Math.max(-1, Math.min(1, y[i]));
      });
      return out;
    }
  }
  LyraDecoder.load = async function (base) {
    const [j, b, c] = await Promise.all([
      fetch(base + 'lyragan.json').then(r => r.json()),
      fetch(base + 'lyragan.bin').then(r => r.arrayBuffer()),
      fetch(base + 'lyra_codebooks.bin').then(r => r.arrayBuffer())]);
    return new LyraDecoder(j, b, new Float32Array(c));
  };
  const api = { LyraDecoder, Graph, FRAME };
  if (typeof module !== 'undefined') module.exports = api;
  root.SoundStampLyra = api;
})(typeof self !== 'undefined' ? self : globalThis);
