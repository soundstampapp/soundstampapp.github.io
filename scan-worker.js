// Decodes off the main thread so the camera preview stays smooth.
importScripts('reader.js');
self.onmessage = e => {
  const { id, gray, w, h, quick } = e.data;
  const t0 = performance.now();
  let res = null, err = null;
  try { res = self.SoundStampReader.readMark(new Uint8Array(gray), w, h, { noMesh: !!quick }); } catch (x) { err = String(x); }
  let out = null;
  if (res && res.newer) out = { newer: true };
  else if (res) {
    const H = res.H, A = self.SoundStampReader.apply;
    const p = res.payload;
    out = { info: res.info, corners: [[0, 0], [1, 0], [1, 1], [0, 1]].map(([x, y]) => A(H, x, y)),
      payload: { codec: p.codec, sr: p.sr, kbps: p.kbps, locked: p.locked, packets: p.packets, sealed: p.sealed, aad: p.aad } };
  }
  self.postMessage({ id, out, err, ms: Math.round(performance.now() - t0) });
};
