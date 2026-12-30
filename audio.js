// Sound from a read mark: unlock (password), Opus (music) and Lyra (voice) playback. Mirrors Payload.swift,
// VoiceCodec.swift and LyraCodec.swift. Everything runs on the device.
(function (root) {
  const CODEC_OPUS = 1, CODEC_LYRA = 3;
  const LYRA_FRAME_BYTES = { 1: 4, 2: 6, 3: 8, 6: 15, 9: 23 };

  // ---- password: PBKDF2-SHA256 (300 000 rounds) -> AES-GCM; header + title are the associated data ----
  async function unlock(p, password) {
    const s = p.sealed;
    if (!s || s.length < 44) throw new Error('format');
    const subtle = (root.crypto || globalThis.crypto).subtle;
    const base = await subtle.importKey('raw', new TextEncoder().encode(password), 'PBKDF2', false, ['deriveKey']);
    const key = await subtle.deriveKey({ name: 'PBKDF2', hash: 'SHA-256', salt: s.slice(0, 16), iterations: 300000 },
      base, { name: 'AES-GCM', length: 256 }, false, ['decrypt']);
    let plain;
    try {
      plain = new Uint8Array(await subtle.decrypt({ name: 'AES-GCM', iv: s.slice(16, 28), additionalData: p.aad, tagLength: 128 }, key, s.slice(28)));
    } catch (e) { const err = new Error('wrong password'); err.wrongPassword = true; throw err; }
    const count = (plain[0] << 8) | plain[1], packets = [];
    const fb = p.codec === CODEC_LYRA ? LYRA_FRAME_BYTES[p.kbps] : null;
    let i = 2;
    for (let k = 0; k < count; k++) {
      if (fb) { packets.push(plain.slice(i, i + fb)); i += fb; }
      else { const n = plain[i]; packets.push(plain.slice(i + 1, i + 1 + n)); i += 1 + n; }
    }
    return packets;
  }

  // ---- Opus packets -> Ogg Opus file (RFC 7845) the browser can decode ----
  const OGG_CRC = (() => {
    const t = new Uint32Array(256);
    for (let i = 0; i < 256; i++) { let r = i << 24; for (let k = 0; k < 8; k++) r = r & 0x80000000 ? (r << 1) ^ 0x04c11db7 : r << 1; t[i] = r >>> 0; }
    return t;
  })();
  function oggCrc(b) { let c = 0; for (let i = 0; i < b.length; i++) c = ((c << 8) ^ OGG_CRC[((c >>> 24) ^ b[i]) & 0xff]) >>> 0; return c; }
  // samples (at 48 kHz) in one Opus packet, from its TOC byte
  function opusSamples(pkt) {
    if (!pkt.length) return 0;
    const toc = pkt[0], config = toc >> 3, c = toc & 3;
    let fs;   // frame size at 48 kHz
    if (config < 12) fs = [480, 960, 1920, 2880][config & 3];
    else if (config < 16) fs = [480, 960][config & 1];
    else fs = [120, 240, 480, 960][config & 3];
    const frames = c === 0 ? 1 : c === 3 ? (pkt[1] & 0x3f) : 2;
    return fs * frames;
  }
  function oggPage(segments, granule, serial, seq, flags) {
    const lacing = [];
    for (const s of segments) { let n = s.length; while (n >= 255) { lacing.push(255); n -= 255; } lacing.push(n); }
    const body = segments.reduce((a, s) => a + s.length, 0);
    const page = new Uint8Array(27 + lacing.length + body), dv = new DataView(page.buffer);
    page.set([0x4f, 0x67, 0x67, 0x53, 0, flags]);
    dv.setUint32(6, granule % 0x100000000, true); dv.setUint32(10, Math.floor(granule / 0x100000000), true);
    dv.setUint32(14, serial, true); dv.setUint32(18, seq, true);
    page[26] = lacing.length; page.set(lacing, 27);
    let o = 27 + lacing.length;
    for (const s of segments) { page.set(s, o); o += s.length; }
    dv.setUint32(22, oggCrc(page), true);
    return page;
  }
  function opusToOgg(packets, inputRate = 16000) {
    const serial = 0x53535450, pages = [];
    const head = new Uint8Array(19), hv = new DataView(head.buffer);
    head.set([0x4f, 0x70, 0x75, 0x73, 0x48, 0x65, 0x61, 0x64, 1, 1]);   // "OpusHead", version 1, 1 channel
    hv.setUint16(10, 0, true); hv.setUint32(12, inputRate, true); hv.setInt16(16, 0, true); head[18] = 0;
    pages.push(oggPage([head], 0, serial, 0, 2));
    const vendor = new TextEncoder().encode('Sound Stamp');
    const tags = new Uint8Array(8 + 4 + vendor.length + 4), tv = new DataView(tags.buffer);
    tags.set([0x4f, 0x70, 0x75, 0x73, 0x54, 0x61, 0x67, 0x73]); tv.setUint32(8, vendor.length, true); tags.set(vendor, 12); tv.setUint32(12 + vendor.length, 0, true);
    pages.push(oggPage([tags], 0, serial, 1, 0));
    let granule = 0, seq = 2;
    for (let i = 0; i < packets.length; i += 25) {   // ~0.5 s per page
      const seg = packets.slice(i, i + 25).filter(p => p.length);
      seg.forEach(p => { granule += opusSamples(p); });
      pages.push(oggPage(seg, granule, serial, seq++, i + 25 >= packets.length ? 4 : 0));
    }
    const total = pages.reduce((a, p) => a + p.length, 0), out = new Uint8Array(total);
    let o = 0; for (const p of pages) { out.set(p, o); o += p.length; }
    return out;
  }

  async function opusWebCodecs(ctx, packets) {
    if (!root.AudioDecoder) throw new Error('Opus');
    const parts = [];
    const dec = new root.AudioDecoder({
      output: a => { const n = a.numberOfFrames, f = new Float32Array(n); a.copyTo(f, { planeIndex: 0, format: 'f32-planar' }); parts.push(f); a.close(); },
      error: e => { throw e; } });
    dec.configure({ codec: 'opus', sampleRate: 48000, numberOfChannels: 1 });
    let t = 0;
    for (const p of packets) { if (!p.length) continue; dec.decode(new root.EncodedAudioChunk({ type: 'key', timestamp: t, data: p })); t += opusSamples(p) / 48 * 1000; }
    await dec.flush(); dec.close();
    const n = parts.reduce((a, f) => a + f.length, 0), buf = ctx.createBuffer(1, Math.max(1, n), 48000), ch = buf.getChannelData(0);
    let o = 0; for (const f of parts) { ch.set(f, o); o += f.length; }
    return buf;
  }

  // ---- playback ----
  class Player {
    constructor() { this.ctx = null; this.sources = []; this.onend = null; this.worker = null; }
    context() {
      // iPhone: Web Audio is silenced by the ring/silent switch unless the page declares it plays media.
      try { if (root.navigator && navigator.audioSession && navigator.audioSession.type !== 'playback') navigator.audioSession.type = 'playback'; } catch (e) {}
      if (!this.ctx) this.ctx = new (root.AudioContext || root.webkitAudioContext)();
      if (this.ctx.state === 'suspended') this.ctx.resume();
      return this.ctx;
    }
    stop() {
      this.sources.forEach(s => { try { s.onended = null; s.stop(); } catch (e) {} });
      this.sources = [];
      if (this.worker) { this.worker.terminate(); this.worker = null; }
      clearTimeout(this.endTimer);
    }
    // Must be called from a tap (browsers start audio only then). onstate(text) for progress.
    async play(p, packets, opts = {}) {
      this.stop();
      const ctx = this.context();
      const done = () => { if (this.onend) this.onend(); };
      if (p.codec === CODEC_OPUS) {
        let buf;
        try {
          const ogg = opusToOgg(packets, 16000);
          buf = await ctx.decodeAudioData(ogg.buffer.slice(0));
        } catch (e) {
          buf = await opusWebCodecs(ctx, packets);   // browsers that can't open Ogg Opus files
        }
        const src = ctx.createBufferSource(); src.buffer = buf; src.connect(ctx.destination);
        src.onended = done; src.start(); this.sources.push(src);
        return buf.duration;
      }
      if (p.codec === CODEC_LYRA) {
        // Lyra is decoded in a worker, 0.5 s at a time; playback starts after the first chunks arrive.
        const w = new Worker(opts.workerUrl || 'lyra-worker.js');
        this.worker = w;
        let t = 0, started = false, queued = [], finished = false; this.gaps = 0;
        const lead = 0.25;
        const schedule = chunk => {
          const b = ctx.createBuffer(1, chunk.length, 16000); b.getChannelData(0).set(chunk);
          const s = ctx.createBufferSource(); s.buffer = b; s.connect(ctx.destination);
          if (!started) { t = ctx.currentTime + lead; started = true; }
          if (t < ctx.currentTime) { t = ctx.currentTime + 0.02; this.gaps++; }   // fell behind anyway: small gap, keep going
          s.start(t); t += b.duration; this.sources.push(s);
          return s;
        };
        return new Promise((resolve, reject) => {
          // Slow phones decode slower than real time. From the first chunk's speed, work out how much to decode
          // before starting so the rest keeps ahead of playback, and never play with gaps.
          let last = null, buffered = 0, need = 16000 * 0.5;
          const total = packets.length * 320;
          const begin = () => {   // one buffer for everything decoded so far: no seams
            const all = new Float32Array(queued.reduce((n, c) => n + c.length, 0));
            let o = 0; queued.forEach(c => { all.set(c, o); o += c.length; });
            queued = []; if (all.length) last = schedule(all); resolve(packets.length * 0.02);
          };
          w.onmessage = e => {
            const m = e.data;
            if (m.error) { reject(new Error(m.error)); return; }
            if (m.chunk) {
              if (!started) {
                queued.push(m.chunk); buffered += m.chunk.length;
                if (m.ms) {
                  // Decode time per second of sound. A phone that needs over half the real time for it decodes the
                  // whole recording first: decoding while playing makes old phones stutter even when it keeps up.
                  const r = (m.ms / 1000) / (m.chunk.length / 16000);
                  if (r > 0.5) need = total;
                }
                if (buffered < need && buffered < total) { if (opts.onprogress) opts.onprogress(Math.min(99, Math.round(100 * buffered / need)), need >= total); return; }
                begin();
              }
              else last = schedule(m.chunk);
            }
            if (m.done) {
              finished = true; w.terminate(); this.worker = null;
              if (!started) begin();
              if (last) last.onended = done; else done();
            }
          };
          w.onerror = e => reject(new Error('worker: ' + (e.message || 'load failed')));
          const guard = setTimeout(() => { if (!started && !finished) reject(new Error('no audio from the decoder')); }, 15000);
          const _onmsg = w.onmessage; w.onmessage = e => { clearTimeout(guard); _onmsg(e); };
          w.postMessage({ base: opts.modelBase || '', frames: packets, kbps: p.kbps });
        });
      }
      throw new Error('codec');
    }
  }

  const api = { unlock, opusToOgg, opusSamples, Player, CODEC_OPUS, CODEC_LYRA };
  if (typeof module !== 'undefined') module.exports = api;
  root.SoundStampAudio = api;
})(typeof self !== 'undefined' ? self : globalThis);
