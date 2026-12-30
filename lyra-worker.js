// Decodes Lyra frames off the main thread and sends the audio back 0.5 s at a time.
importScripts('lyra.js' + self.location.search);   // ?v=… from the page: fresh after an update
let decoder = null;
self.onmessage = async e => {
  const { base, frames, kbps } = e.data;
  try {
    if (!decoder) decoder = await self.SoundStampLyra.LyraDecoder.load(base);
    decoder.graph.reset();
    const N = 25, FRAME = self.SoundStampLyra.FRAME;
    for (let i = 0; i < frames.length; i += N) {
      const part = frames.slice(i, i + N), chunk = new Float32Array(part.length * FRAME), t0 = performance.now();
      part.forEach((f, k) => {
        const y = decoder.decodeFrame(f);
        for (let j = 0; j < FRAME; j++) chunk[k * FRAME + j] = Math.max(-1, Math.min(1, y[j]));
      });
      self.postMessage({ chunk, ms: performance.now() - t0 }, [chunk.buffer]);
    }
    self.postMessage({ done: true });
  } catch (x) { self.postMessage({ error: String(x) }); }
};
