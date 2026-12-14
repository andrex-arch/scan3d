// Genera riferimenti/vettori.json: embedding MobileNet pre-calcolati per tutte le
// foto del catalogo (crop 1, crop 0.85 e variante "su schermo" scura).
// Replica le stesse trasformazioni che farebbe il browser (cropRect/crop/onDark).
const fs = require('fs');
const jpeg = require('jpeg-js');
const tf = require('@tensorflow/tfjs');
global.mobilenet = require('@tensorflow-models/mobilenet');
const BASE = require('path').join(__dirname, '..', 'riferimenti') + '/';
const elenco = JSON.parse(fs.readFileSync(BASE + 'elenco.json', 'utf8'));

function loadJpg(p) { const r = jpeg.decode(fs.readFileSync(p), { useTArray: true }); return { data: r.data, width: r.width, height: r.height }; }
function toTensor(c) {
  const { data, width: w, height: h } = c;
  const a = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < w * h; i++, j += 3) { a[j] = data[i*4]; a[j+1] = data[i*4+1]; a[j+2] = data[i*4+2]; }
  return tf.tensor3d(a, [h, w, 3], 'int32');
}
function cropRect(src, t) {
  const W = src.width, H = src.height;
  const x = Math.max(0, Math.round(t.x * W)), y = Math.max(0, Math.round(t.y * H));
  const w = Math.min(W - x, Math.round(t.w * W)), h = Math.min(H - y, Math.round(t.h * H));
  const k = 512 / Math.max(w, h);
  const cw = Math.max(1, Math.round(w * k)), ch = Math.max(1, Math.round(h * k));
  const out = { data: new Uint8Array(cw * ch * 4), width: cw, height: ch };
  for (let j = 0; j < ch; j++) for (let i = 0; i < cw; i++) {
    const sx = Math.min(w - 1, Math.floor(i / k)), sy = Math.min(h - 1, Math.floor(j / k));
    const si = (y + sy) * W * 4 + (x + sx) * 4, di = (j * cw + i) * 4;
    out.data[di] = src.data[si]; out.data[di+1] = src.data[si+1]; out.data[di+2] = src.data[si+2]; out.data[di+3] = 255;
  }
  return out;
}
function crop(src, aspect, scale) {
  const W = src.width, H = src.height;
  const w = Math.min(W, H * aspect) * scale, h = w / aspect;
  const x0 = (W - w) / 2, y0 = (H - h) / 2;
  const out = { data: new Uint8Array(224 * 224 * 4), width: 224, height: 224 };
  for (let j = 0; j < 224; j++) for (let i = 0; i < 224; i++) {
    const sx = Math.min(W - 1, Math.max(0, Math.floor(x0 + i / 224 * w)));
    const sy = Math.min(H - 1, Math.max(0, Math.floor(y0 + j / 224 * h)));
    const si = (sy * W + sx) * 4, di = (j * 224 + i) * 4;
    out.data[di] = src.data[si]; out.data[di+1] = src.data[si+1]; out.data[di+2] = src.data[si+2]; out.data[di+3] = 255;
  }
  return out;
}
function onDark(t, scale = 0.75) {
  const W = Math.round(t.width / scale), H = Math.round(t.height / scale);
  const out = { data: new Uint8Array(W * H * 4).fill(10), width: W, height: H };
  for (let i = 0; i < W * H; i++) out.data[i*4+3] = 255;
  const x0 = Math.round((W - t.width) / 2), y0 = Math.round((H - t.height) / 2);
  for (let j = 0; j < t.height; j++) for (let i = 0; i < t.width; i++) {
    const si = (j * t.width + i) * 4, di = ((y0 + j) * W + x0 + i) * 4;
    out.data[di] = t.data[si]; out.data[di+1] = t.data[si+1]; out.data[di+2] = t.data[si+2];
  }
  return out;
}

(async () => {
  const net = await mobilenet.load({ version: 2, alpha: 1.0, modelUrl: 'http://localhost:8000/vendor/mobilenet/model.json' });
  async function embed(cs) {
    const vals = [];
    for (let i = 0; i < cs.length; i += 8) {
      const input = tf.tidy(() => tf.stack(cs.slice(i, i + 8).map(toTensor)));
      const o = net.infer(input, true);
      const u = tf.tidy(() => o.div(o.norm(2, 1, true)));
      vals.push(...await u.array());
      tf.dispose([input, o, u]);
    }
    return vals;
  }
  const crops = [], meta = [];
  for (const r of elenco) {
    const img = loadJpg(BASE + r.file);
    const targets = r.ritagli ? r.ritagli.map(t => cropRect(img, t)) : [img];
    for (const t of targets) {
      const d = onDark(t);
      const aspect = t.width / t.height;
      crops.push(crop(t, aspect, 1), crop(t, aspect, 0.85), crop(d, d.width / d.height, 1));
      meta.push({ name: r.name, model: r.model || null, glb: r.glb || null, credit: r.glb_credit || '', file: r.file, aspect });
    }
  }
  console.log('embedding di', crops.length, 'crop...');
  const v = await embed(crops);
  const out = meta.map((m, i) => ({ ...m, vectors: [v[i*3], v[i*3+1], v[i*3+2]].map(x => x.map(y => +y.toFixed(5))) }));
  fs.writeFileSync(BASE + 'vettori.json', JSON.stringify(out));
  console.log('vettori.json scritto:', out.length, 'voci,', (fs.statSync(BASE + 'vettori.json').size / 1e6).toFixed(1), 'MB');
})().catch(e => { console.error(e); process.exit(1); });
