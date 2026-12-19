/* Plugin <scan-3d>: riconosce le immagini autorizzate -> rilievo 3D -> STL. Richiede three.js r128.
   TensorFlow.js e MobileNet vengono caricati da soli. */
// librerie e pesi del modello AI sono ospitati in locale (vendor/): niente dipendenze CDN
// (su telefono tfhub.dev e i CDN possono essere bloccati)
const AI_SCRIPTS = ['vendor/tf.min.js', 'vendor/mobilenet.min.js', 'vendor/GLTFLoader.js'];
// Unica lista autorizzata: vengono riconosciute/caricate solo categorie con un GLB
// presente nella cartella modelli-personali/. Non usare asset remoti o fallback.
const SOGLIA_VERIFICA = 0.75; // la similarità normale è ~0.83: sotto 0.65 gli embedding WebGL sono rovinati
const MODELLI_PERSONALI = new Set([
  'scheda-video', 'scheda-madre', 'alimentatore', 'ram',
  'dissipatore', 'ventola', 'hard-disk', 'case'
]);
// ---- profilo prestazioni ---------------------------------------------------
// I telefoni lenti non reggono decine di inferenze MobileNet per fotogramma:
// il riconoscimento si adatta al dispositivo (livelli full / lite / ultra).
// Parametri URL utili per le prove: ?lite=1|0, ?backend=webgl|wasm|cpu, ?tier=full|lite|ultra
const PARAMS = new URLSearchParams(location.search);
const IS_ANDROID = /Android/i.test(navigator.userAgent);
const IS_MOBILE = /Android|iPhone|iPad|Mobi/i.test(navigator.userAgent);
const LOW_END = PARAMS.has('lite') ? PARAMS.get('lite') !== '0'
  : IS_MOBILE && ((navigator.deviceMemory || 8) <= 4 || (navigator.hardwareConcurrency || 8) <= 4);
const TIERS = {
  // La precisione del riconoscimento è IDENTICA in tutti i livelli (stesse classi, ritagli
  // e conferme): i livelli cambiano solo il modo di eseguire il lavoro (batch, pause).
  // Ridurre classi/ritagli/conferme sui telefoni lenti faceva sbagliare il riconoscimento.
  // classi: classi candidate; aspetti: ritagli per classe; conferme/finestra: consenso nel tempo
  full:  { classi: 5, aspetti: 2, scale: [1, 0.7], conferme: 4, finestra: 6, pausa: 250, batch: 8 },
  lite:  { classi: 5, aspetti: 2, scale: [1, 0.7], conferme: 4, finestra: 6, pausa: 100, batch: 1 },
  ultra: { classi: 5, aspetti: 2, scale: [1, 0.7], conferme: 4, finestra: 6, pausa: 50,  batch: 1 }
};
// Istantanea del fotogramma (max 640 px): su un telefono lento un riconoscimento dura secondi
// e il video continua a scorrere; tutti i ritagli devono venire dallo STESSO fotogramma.
function snapshot(src) {
  const W = src.videoWidth || src.width, H = src.videoHeight || src.height;
  const k = Math.min(1, 640 / Math.max(W, H));
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(W * k)); c.height = Math.max(1, Math.round(H * k));
  c.getContext('2d').drawImage(src, 0, 0, c.width, c.height);
  return c;
}
// miniatura 16x16 in grigi, senza la luminosità media (resiste all'esposizione automatica)
function thumb(src) {
  const c = document.createElement('canvas'); c.width = c.height = 16;
  const x = c.getContext('2d', { willReadFrequently: true });
  x.drawImage(src, 0, 0, 16, 16);
  const d = x.getImageData(0, 0, 16, 16).data, g = new Float32Array(256);
  let m = 0;
  for (let i = 0; i < 256; i++) { g[i] = (d[i*4] * 0.3 + d[i*4+1] * 0.59 + d[i*4+2] * 0.11) / 255; m += g[i]; }
  m /= 256;
  for (let i = 0; i < 256; i++) g[i] -= m;
  return g;
}
// 0 = identiche; > ~0.08 = inquadratura cambiata (camera spostata, altro oggetto)
function diffThumb(a, b) { let s = 0; for (let i = 0; i < 256; i++) s += Math.abs(a[i] - b[i]); return s / 256; }
const SOGLIA_MOVIMENTO = 0.08;
const yieldUI = () => new Promise(ok => setTimeout(ok, 0));
function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
const loadScript = src => new Promise((ok, ko) => {
  const s = document.createElement('script');
  s.src = src; s.onload = ok; s.onerror = () => { s.remove(); ko(new Error(src)); };
  document.head.append(s);
});
const imageCache = new Map();
function loadImage(src) {
  if (!imageCache.has(src)) imageCache.set(src, new Promise((ok, ko) => {
    const i = new Image();
    try { if (new URL(src, location.href).origin !== location.origin) i.crossOrigin = 'anonymous'; } catch {}
    i.onload = () => ok(i); i.onerror = () => ko(new Error('img: ' + src)); i.src = src;
  }));
  return imageCache.get(src);
}
// ritaglio centrale con il rapporto d'aspetto richiesto, portato a 224x224
function crop(src, aspect, scale) {
  const W = src.videoWidth || src.width, H = src.videoHeight || src.height;
  const w = Math.min(W, H * aspect) * scale, h = w / aspect;
  const c = document.createElement('canvas'); c.width = c.height = 224;
  c.getContext('2d').drawImage(src, (W - w) / 2, (H - h) / 2, w, h, 0, 0, 224, 224);
  return c;
}
// ritaglia un rettangolo normalizzato (x,y,w,h in 0..1) dall'immagine, lato max 512 px
function cropRect(src, t) {
  const W = src.videoWidth || src.width, H = src.videoHeight || src.height;
  const x = Math.max(0, Math.round(t.x * W)), y = Math.max(0, Math.round(t.y * H));
  const w = Math.min(W - x, Math.round(t.w * W)), h = Math.min(H - y, Math.round(t.h * H));
  const k = 512 / Math.max(w, h);
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(w * k)); c.height = Math.max(1, Math.round(h * k));
  c.getContext('2d').drawImage(src, x, y, w, h, 0, 0, c.width, c.height);
  return c;
}
/* Modelli 3D procedurali: ogni componente riconosciuto genera dinamicamente il suo
   modello con primitive THREE dettagliate, in base al campo "model" del catalogo. */
function roundedRect(w, d, r) {
  const s = new THREE.Shape(), hw = w / 2, hd = d / 2;
  s.moveTo(-hw + r, -hd);
  s.lineTo(hw - r, -hd); s.quadraticCurveTo(hw, -hd, hw, -hd + r);
  s.lineTo(hw, hd - r); s.quadraticCurveTo(hw, hd, hw - r, hd);
  s.lineTo(-hw + r, hd); s.quadraticCurveTo(-hw, hd, -hw, hd - r);
  s.lineTo(-hw, -hd + r); s.quadraticCurveTo(-hw, -hd, -hw + r, -hd);
  return s;
}
const P3D = {
  mat(color, o = {}) {
    return new THREE.MeshStandardMaterial({
      color, roughness: o.rough ?? 0.55, metalness: o.metal ?? 0.05,
      ...(o.extra || {})
    });
  },
  mesh(geo, material, x = 0, y = 0, z = 0) {
    const m = new THREE.Mesh(geo, material); m.position.set(x, y, z); return m;
  },
  // box con bordi smussati (estruso con bevel), come i render 3D
  box(w, h, d, color, x = 0, y = 0, z = 0, o = {}) {
    const r = Math.max(0.4, Math.min(o.bevel ?? Math.min(w, h, d) * 0.08, Math.min(w, d) / 2 - 0.2));
    const g = new THREE.ExtrudeGeometry(roundedRect(w - 2 * r, d - 2 * r, r), {
      depth: Math.max(h - 2 * r, 0.2), bevelEnabled: true, bevelThickness: r,
      bevelSize: r * 0.9, bevelSegments: 2, curveSegments: 6
    });
    g.rotateX(-Math.PI / 2); g.center();
    const m = new THREE.Mesh(g, P3D.mat(color, o));
    m.position.set(x, y, z); return m;
  },
  cyl(r, h, color, x = 0, y = 0, z = 0, seg = 28, o = {}) {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, seg), P3D.mat(color, o));
    m.position.set(x, y, z); return m;
  },
  torus(r, t, color, x = 0, y = 0, z = 0, o = {}) {
    const m = new THREE.Mesh(new THREE.TorusGeometry(r, t, 10, 44), P3D.mat(color, o));
    m.position.set(x, y, z); return m;
  },
  screw(r = 1.5, x = 0, y = 0, z = 0, axis = 'y') {
    const s = P3D.cyl(r, 1.4, 0x8f959e, x, y, z, 12, { metal: 0.85, rough: 0.3 });
    if (axis === 'x') s.rotation.z = Math.PI / 2;
    if (axis === 'z') s.rotation.x = Math.PI / 2;
    return s;
  },
  tube(pts, radius, color, o = {}) {
    const curve = new THREE.CatmullRomCurve3(pts.map(p => new THREE.Vector3(p[0], p[1], p[2])));
    return P3D.mesh(new THREE.TubeGeometry(curve, 40, radius, 8), P3D.mat(color, o));
  },
  // ventola completa: pale inclinate + hub (+ griglia hinaus optional)
  fan(r, o = {}) {
    const g = new THREE.Group();
    const bladeMat = P3D.mat(o.blade ?? 0x1d2025, { rough: 0.4 });
    const n = o.blades ?? 9;
    for (let i = 0; i < n; i++) {
      const a = i / n * Math.PI * 2;
      const b = P3D.mesh(new THREE.BoxGeometry(r * 0.34, 0.7, r * 0.78), bladeMat);
      b.position.set(Math.cos(a) * r * 0.52, 0, Math.sin(a) * r * 0.52);
      b.rotation.y = -a + 0.55;
      g.add(b);
    }
    g.add(P3D.cyl(r * 0.3, 3.2, o.hubColor ?? 0x101216, 0, 0.4, 0, 24));
    if (o.grill) {
      const gm = P3D.mat(0x0b0c0f, { rough: 0.35, metal: 0.7 });
      for (let k = 1; k <= 3; k++) {
        const t = P3D.torus(r * k / 3.6, 0.42, 0x0b0c0f, 0, 1.8, 0, { metal: 0.7, rough: 0.35 });
        t.rotation.x = Math.PI / 2; g.add(t);
      }
      for (let k = 0; k < 4; k++) {
        const s = P3D.cyl(0.5, r * 2, 0x0b0c0f, 0, 1.8, 0, 8, { metal: 0.7, rough: 0.35 });
        s.rotation.z = Math.PI / 2; s.rotation.y = k * Math.PI / 4; g.add(s);
      }
    }
    return g;
  },
  gruppo(...parti) { const g = new THREE.Group(); parti.forEach(p => g.add(p)); return g; }
};
const COSTRUTTORI = {
  'case': () => { // case ATX dettagliato: telaio, vetro temperato, mesh, ventole e componenti interni
    const g = P3D.gruppo(
      // struttura e pannelli
      P3D.box(100, 3, 55, 0x242a33, 0, -60, 0, { metal: 0.55, rough: 0.32 }),
      P3D.box(100, 3, 55, 0x242a33, 0, 60, 0, { metal: 0.55, rough: 0.32 }),
      P3D.box(3, 120, 55, 0x303743, -48.5, 0, 0, { metal: 0.55, rough: 0.32 }),
      P3D.box(3, 120, 55, 0x303743, 48.5, 0, 0, { metal: 0.55, rough: 0.32 }),
      // pannello frontale con cornice e griglia ventilata
      P3D.box(94, 114, 2.2, 0x171b22, 0, 0, -27.8, { rough: 0.42, bevel: 1.5 }),
      P3D.box(78, 96, 1.1, 0x252c36, 0, 3, -29.1, { rough: 0.6 }),
      // pannello laterale in vetro fumé e cornice sottile
      P3D.box(1.2, 108, 48, 0x344452, 49.2, 1, 0, { metal: 0.25, rough: 0.18 }),
      P3D.box(1.1, 96, 42, 0x172b3a, 50, 1, 0, { metal: 0.15, rough: 0.2 }),
      // vassoio motherboard e scheda madre visibile attraverso il vetro
      P3D.box(2, 88, 42, 0x111923, 43.5, 2, 1, { rough: 0.5 }),
      P3D.box(1.5, 68, 34, 0x164b83, 42.2, 4, -1, { rough: 0.45 }),
      // GPU orizzontale, dissipatore e RAM interni
      P3D.box(5, 12, 35, 0x252b34, 38, -18, 2, { rough: 0.35, bevel: 1 }),
      P3D.box(2, 5, 30, 0x9aa3ae, 34.8, -18, 2, { metal: 0.7, rough: 0.28 }),
      P3D.box(4, 28, 4, 0x171b22, 38, 13, -10, { rough: 0.35 }),
      P3D.box(4, 28, 4, 0x171b22, 38, 13, -3, { rough: 0.35 }),
      // copertura alimentatore e dettagli estetici
      P3D.box(88, 18, 48, 0x202630, 0, -49, 0, { rough: 0.4, bevel: 1.5 }),
      P3D.box(70, 1.2, 30, 0x343d49, 0, -39.5, 0, { rough: 0.45 }),
      // piedini
      P3D.cyl(4, 5, 0x101318, -40, -64, -20, 16),
      P3D.cyl(4, 5, 0x101318, 40, -64, -20, 16),
      P3D.cyl(4, 5, 0x101318, -40, -64, 20, 16),
      P3D.cyl(4, 5, 0x101318, 40, -64, 20, 16)
    );
    // tre ventole frontali con anello, mozzo e pale
    for (const y of [-34, 0, 34]) {
      const fan = P3D.fan(13, { blades: 9, blade: 0x202a35, hubColor: 0x3a9bdc });
      fan.rotation.x = Math.PI / 2; fan.position.set(0, y, -20.5); g.add(fan);
      const ring = P3D.torus(14.5, 1.2, 0x647180, 0, y, -22, { metal: 0.7, rough: 0.28 });
      ring.rotation.x = Math.PI / 2; g.add(ring);
      for (const x of [-18, 18]) g.add(P3D.screw(1.1, x, y, -22, 'z'));
    }
    // griglia frontale a lamelle e dettagli del pannello I/O
    for (let i = 0; i < 13; i++)
      g.add(P3D.box(1.2, 88, 0.7, 0x48515d, -39 + i * 6.5, 3, -30, { metal: 0.55, rough: 0.4 }));
    g.add(P3D.box(22, 2, 7, 0x596575, 0, 56, -22, { metal: 0.6, rough: 0.3 }));
    g.add(P3D.cyl(2.2, 1.5, 0x45a8e8, -7, 56, -26, 20));
    g.add(P3D.cyl(1.8, 1.5, 0x9da6b1, 7, 56, -26, 20));
    // viti della finestra laterale
    for (const y of [-48, 48]) for (const z of [-20, 20])
      g.add(P3D.screw(1.3, 50.8, y, z, 'x'));
    return g;
  },
  'alimentatore': () => { // PSU: corpo nero, ventola con griglia sul top, etichetta, viti, cavo
    const g = P3D.gruppo(
      P3D.box(70, 45, 42, 0x17181c, 0, 0, 0, { rough: 0.35 }),
      P3D.box(64, 1.6, 36, 0x23242a, 0, 22.4, 0, { rough: 0.3 })
    );
    const f = P3D.fan(15.5, { grill: true, blade: 0x101216, hubColor: 0x3a2f22 });
    f.position.y = 24; g.add(f);
    g.add(P3D.box(46, 24, 1.2, 0xd9d9d9, 0, -2, 21.4, { rough: 0.5 })); // etichetta laterale
    for (const [sx, sz] of [[-30, -17], [30, -17], [-30, 17], [30, 17]])
      g.add(P3D.screw(1.4, sx, 24, sz));
    g.add(P3D.tube([[-35, -8, 10], [-52, -14, 14], [-58, -10, 4], [-62, -16, -6]], 2.2, 0x0c0d10)); // cavo
    return g;
  },
  'dissipatore': () => { // dissipatore tower ad alte prestazioni: pacco alette, heatpipe e ventola dettagliata
    const g = P3D.gruppo(
      // base in rame e piastra di contatto
      P3D.box(34, 5, 34, 0xb87943, 0, -25, 0, { metal: 0.88, rough: 0.24, bevel: 2 }),
      P3D.box(30, 3, 30, 0xc6cbd2, 0, -21, 0, { metal: 0.9, rough: 0.22, bevel: 1.5 })
    );
    // pacco alettato in alluminio: 19 lamelle sottili, ciascuna con bordi e tagli di ventilazione
    for (let i = 0; i < 19; i++) {
      const y = -17 + i * 1.65;
      g.add(P3D.box(42, 1.05, 48, i % 2 ? 0xb9c1cb : 0xd0d5dc, 0, y, 0, { metal: 0.82, rough: 0.28, bevel: 0.35 }));
      for (const x of [-16, -8, 0, 8, 16])
        g.add(P3D.box(0.65, 0.5, 38, 0x8995a2, x, y + 0.58, 0, { metal: 0.7, rough: 0.35 }));
    }
    // sei heatpipe in rame, curve dalla base fino alla sommità del radiatore
    for (const x of [-13, -8, -3, 3, 8, 13]) {
      g.add(P3D.tube([[x, -22, 0], [x, -15, 0], [x, 0, 0], [x, 12, 0], [x, 17, 0]], 1.25, 0xb87342, { metal: 0.85, rough: 0.25 }));
      g.add(P3D.cyl(1.45, 2.2, 0xd7a06c, x, 18.5, 0, 12, { metal: 0.85, rough: 0.22 }));
    }
    // ventola frontale 120 mm con telaio, anello interno, nove pale e quattro fissaggi
    const frame = P3D.box(54, 4, 54, 0x20252d, 0, 0, -27, { rough: 0.38, bevel: 2.5 });
    g.add(frame);
    const f = P3D.fan(21, { blades: 9, blade: 0x252b34, hubColor: 0x2d83c5 });
    f.rotation.x = Math.PI / 2; f.position.set(0, 0, -24); g.add(f);
    const rim = P3D.torus(22.5, 1.35, 0x596574, 0, 0, -29, { metal: 0.65, rough: 0.28 });
    rim.rotation.x = Math.PI / 2; g.add(rim);
    for (const x of [-23, 23]) for (const y of [-23, 23])
      g.add(P3D.screw(1.5, x, y, -30, 'z'));
    // logo centrale e quattro gommini antivibrazione
    g.add(P3D.cyl(5.2, 1.4, 0x9bc7e8, 0, 0, -27.2, 24, { metal: 0.35, rough: 0.3 }));
    for (const x of [-25, 25]) for (const y of [-25, 25])
      g.add(P3D.cyl(2, 1.2, 0x11151b, x, y, -29, 12));
    return g;
  },
  'ram': () => P3D.gruppo( // DIMM: PCB verde, dissipatore rosso smussato, contatti dorati, chip
    P3D.box(95, 3, 30, 0x0d3d1c, 0, -8, 0, { rough: 0.5 }),
    P3D.box(95, 16, 27, 0xa8121f, 0, 1.5, 0, { rough: 0.35, bevel: 2.5 }),
    P3D.box(95, 3, 5, 0xd4af37, 0, -10.5, 0, { metal: 0.9, rough: 0.25 }),
    P3D.box(8, 2, 8, 0x111318, -30, -5.5, 0, { rough: 0.4 }),
    P3D.box(8, 2, 8, 0x111318, 30, -5.5, 0, { rough: 0.4 })
  ),
  'scheda-video': () => { // GPU: PCB, scocca, doppia ventola, backplate, staffa, viti
    const g = P3D.gruppo(
      P3D.box(115, 3, 42, 0x15181d, 0, -8, 0, { rough: 0.45 }),
      P3D.box(104, 17, 38, 0x2a2e36, 0, 2, 0, { rough: 0.35, bevel: 2 }),
      P3D.box(108, 1.6, 40, 0x1b1e24, 0, -10.2, 0, { rough: 0.4 }),
      P3D.box(3, 24, 46, 0xb9bec7, -58.5, -4, 0, { metal: 0.7, rough: 0.3 })
    );
    for (const fx of [-26, 26]) {
      const f = P3D.fan(13.5, { blade: 0x14161a, hubColor: 0x454b56 });
      f.position.set(fx, 11.5, 0); g.add(f);
    }
    for (const [sx, sz] of [[-48, -16], [48, -16], [-48, 16], [48, 16]])
      g.add(P3D.screw(1.3, sx, 11.5, sz));
    return g;
  },
  'ventola': () => { // ventola case 120mm: cornice, pale, griglia frontale
    const g = P3D.gruppo(P3D.box(52, 5, 52, 0x1a1c21, 0, 0, 0, { rough: 0.4, bevel: 2 }));
    const f = P3D.fan(21, { grill: true, blade: 0x23262b });
    f.rotation.y = Math.PI / 2; f.position.z = 2.6; g.add(f); // griglia frontale
    for (const [sx, sz] of [[-23, -23], [23, -23], [-23, 23], [23, 23]])
      g.add(P3D.screw(1.5, sx, 0, sz, 'z'));
    return g;
  },
  'hard-disk': () => { // HDD 3.5": corpo alu, etichetta, viti
    const g = P3D.gruppo(
      P3D.box(62, 9, 42, 0x9aa0ab, 0, 0, 0, { metal: 0.75, rough: 0.3, bevel: 1.5 }),
      P3D.box(44, 1.2, 28, 0xe6e6e6, 0, 5.1, 0, { rough: 0.55 })
    );
    for (const [sx, sz] of [[-26, -17], [26, -17], [-26, 17], [26, 17]])
      g.add(P3D.screw(1.4, sx, 5.4, sz));
    return g;
  },
  'gabbia': () => { // gabbia 5.25": fiancate + ripiani + viti
    const g = P3D.gruppo(
      P3D.box(8, 100, 50, 0xb9bec7, -24, 0, 0, { metal: 0.6, rough: 0.35 }),
      P3D.box(8, 100, 50, 0xb9bec7, 24, 0, 0, { metal: 0.6, rough: 0.35 })
    );
    for (let i = 0; i < 6; i++)
      g.add(P3D.box(44, 2.5, 46, 0x878e99, 0, -40 + i * 16, 0, { metal: 0.6, rough: 0.4 }));
    return g;
  },
  'scheda-madre': () => { // ATX: PCB blu, socket, slot RAM/PCIe, dissipatore, condensatori, IO
    const g = P3D.gruppo(P3D.box(95, 3, 115, 0x14539e, 0, 0, 0, { rough: 0.5, bevel: 1.5 }));
    g.add(P3D.box(24, 4, 24, 0xe8e8e8, -20, 3, -28, { rough: 0.4 })); // socket CPU
    g.add(P3D.box(26, 1.2, 3, 0xc9c9c9, -20, 5.5, -38, { rough: 0.4 })); // levetta
    g.add(P3D.box(18, 8, 18, 0xc9a44a, 26, 5, -20, { metal: 0.85, rough: 0.3, bevel: 1.5 })); // chipset
    for (let i = 0; i < 4; i++) {
      g.add(P3D.box(34, 5, 5, 0xb00020, 22, 3, 6 + i * 12, { rough: 0.4 }));
      g.add(P3D.box(3, 6, 5, 0xe8e8e8, 38, 3.5, 6 + i * 12, { rough: 0.4 })); // clip
    }
    for (let i = 0; i < 3; i++)
      g.add(P3D.box(30, 4, 4, 0xe8e8e8, -25, 3, 32 + i * 14, { rough: 0.4 }));
    g.add(P3D.box(22, 9, 7, 0xb9bec7, -38, 4, -50, { metal: 0.7, rough: 0.3 })); // blocco IO
    for (let i = 0; i < 8; i++)
      g.add(P3D.cyl(2.2, 5, 0xb9bec7, -35 + (i % 4) * 9, 4, 48 + Math.floor(i / 4) * 14, 12, { metal: 0.8, rough: 0.3 }));
    return g;
  }
};
// WebGL puo mancare (browser spartani, GPU disabilitata): in quel caso niente anteprima 3D,
// ma il modello viene comunque generato e lo STL resta scaricabile.
function webglOK() {
  try {
    const c = document.createElement('canvas');
    return !!(window.WebGLRenderingContext && (c.getContext('webgl2') || c.getContext('webgl')));
  } catch { return false; }
}
// variante "su schermo": la foto di un componente mostrata su un monitor ha
// bordi scuri intorno; il riconoscimento funziona anche inquadrando lo schermo
function onDark(t, scale = 0.75) {
  const W = Math.round(t.width / scale), H = Math.round(t.height / scale);
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const x = c.getContext('2d');
  x.fillStyle = '#0a0d12'; x.fillRect(0, 0, W, H);
  x.drawImage(t, (W - t.width) / 2, (H - t.height) / 2);
  return c;
}
class Scan3D extends HTMLElement {
  connectedCallback() {
    if (this.shadowRoot) return;
    const r = this.attachShadow({ mode: 'open' });
    r.innerHTML = `<style>
      :host{display:block;font-family:Inter,ui-sans-serif,system-ui,sans-serif;max-width:900px;margin:28px auto;color:#e8eef8}
      *{box-sizing:border-box}
      .view{position:relative;overflow:hidden;border:1px solid #29435f;border-radius:22px;background:linear-gradient(145deg,#10243a,#071321);box-shadow:0 18px 48px #02081766;aspect-ratio:4/3}
      video{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:block;z-index:0;background:#071321}
      [hidden]{display:none!important}
      canvas{position:relative;z-index:1;width:100%;height:100%;aspect-ratio:4/3;background:linear-gradient(145deg,#10243a,#071321);touch-action:none;display:block}
      .view.scanning canvas{background:transparent}
      .view.ar canvas{position:absolute;inset:0;aspect-ratio:auto;height:100%;background:transparent}
      #msg{padding:12px 16px;border:1px solid #29435f;border-radius:12px;background:#10243a;color:#c5d5e8;line-height:1.5}
      label,button{display:inline-flex;align-items:center;justify-content:center;gap:8px;margin:8px 8px 0 0;padding:12px 18px;border:1px solid #3c5876;border-radius:12px;background:#18334f;color:#eef6ff;font:650 15px system-ui;cursor:pointer;transition:background .2s,transform .2s,border-color .2s}
      button:hover,label:hover{background:#245078;border-color:#65b8f5;transform:translateY(-1px)}
      #live{background:linear-gradient(120deg,#1685d5,#2563eb);border-color:#3a9bea;color:white}
      button:disabled{opacity:.45;cursor:wait;transform:none}
      input[type=file]{position:absolute;opacity:0;width:1px}
      .gesture-hint{margin:8px 0 0;color:#9fb5cc;font-size:13px;line-height:1.5}
      .tools{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-top:12px}
      @media(max-width:600px){:host{margin:14px auto}.view{border-radius:16px}label,button{padding:11px 13px;font-size:14px}}</style>
      <div class="view">
      <video muted playsinline hidden></video>
      <canvas></canvas>
      </div>
      <p id="msg" role="status">Preparazione del riconoscimento…</p>
      <button id="live">Avvia la scansione AR</button>
      <button id="xrar" hidden>Posiziona nel tuo spazio (AR WebXR)</button>
      <button id="stl" disabled>Scarica STL</button>
      <p class="gesture-hint">Gesti: trascina con un dito per ruotare il modello; usa due dita per ingrandirlo o rimpicciolirlo.</p>
`;
    this.$ = s => r.querySelector(s);
    const canvas = this.$('canvas');
    this.noGL = !webglOK();
    if (!this.noGL) {
      this.renderer = new THREE.WebGLRenderer({ canvas, antialias: !LOW_END, alpha: true });
      this.renderer.setPixelRatio(LOW_END ? 1 : Math.min(devicePixelRatio, IS_MOBILE ? 2 : 2.5));
      this.renderer.outputEncoding = THREE.sRGBEncoding;
      this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure = 1.15;
    }
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 1, 1, 1000);
    this.camera.position.z = 220; // inquadratura più ampia: modelli meno ingombranti
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x33415c, 0.85));
    const key = new THREE.DirectionalLight(0xffffff, 0.95);
    key.position.set(-1, 1.2, 1);
    const fill = new THREE.DirectionalLight(0xdfe9ff, 0.4);
    fill.position.set(2, -0.6, 1.5);
    this.scene.add(key, fill);
    // Un dito ruota il modello; due dita controllano la scala con il pinch.
    const pointers = new Map();
    let lastPoint = null, pinchStart = 0, pinchScale = 1;
    const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
    canvas.onpointerdown = e => {
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      canvas.setPointerCapture(e.pointerId);
      if (pointers.size === 1) lastPoint = { x: e.clientX, y: e.clientY };
      if (pointers.size === 2 && this.mesh) {
        const pts = [...pointers.values()];
        pinchStart = Math.max(1, distance(pts[0], pts[1]));
        pinchScale = this.mesh.scale.x;
      }
    };
    const releasePointer = e => {
      pointers.delete(e.pointerId);
      if (pointers.size === 1) {
        const p = [...pointers.values()][0];
        lastPoint = { x: p.x, y: p.y };
      } else {
        lastPoint = null;
      }
    };
    canvas.onpointerup = releasePointer;
    canvas.onpointercancel = releasePointer;
    canvas.onpointermove = e => {
      if (!pointers.has(e.pointerId)) return;
      const previous = pointers.get(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (!this.mesh || !this.renderer) return;
      if (pointers.size >= 2) {
        const pts = [...pointers.values()];
        const factor = distance(pts[0], pts[1]) / Math.max(1, pinchStart);
        const scale = THREE.MathUtils.clamp(pinchScale * factor, 0.35, 3.5);
        this.mesh.scale.setScalar(scale);
      } else if (lastPoint) {
        this.mesh.rotation.y += (e.clientX - lastPoint.x) * 0.01;
        this.mesh.rotation.x += (e.clientY - lastPoint.y) * 0.01;
        lastPoint = { x: e.clientX, y: e.clientY };
      }
      this.draw();
    };
    for (const id of ['#cam', '#gal']) { const el = this.$(id); if (el) el.onchange = e => { this.load(e.target.files[0]); e.target.value = ''; }; }
    const h = this.$('#h'), inv = this.$('#inv');
    if (h) h.oninput = () => this.img && this.build();
    if (inv) inv.onchange = () => this.img && this.build();
    this.$('#live').onclick = () => this.stream ? this.stop(true) : this.start();
    this.$('#xrar').onclick = () => this.startXR();
    // WebXR (Android Chrome): AR vera, con posizionamento nello spazio
    if (navigator.xr && navigator.xr.isSessionSupported)
      navigator.xr.isSessionSupported('immersive-ar')
        .then(ok => { this.xrOK = ok; })
        .catch(() => {});
    this.$('#stl').onclick = () => this.download();
    new ResizeObserver(() => this.draw()).observe(canvas);
    this.refs = [];
    this.ready = this.init();
    this.ready.catch(() => this.say('Modello AI non caricato. Controlla la connessione e ricarica la pagina.'));
  }
  say(text) { this.$('#msg').textContent = text; }
  async init() {
    this.say('Scarico le librerie…');
    // tf.min.js deve caricare PRIMA: mobilenet.min.js legge global.tf al caricamento
    await loadScript('vendor/tf.min.js');
    // Il backend viene scelto in base al dispositivo (webgl -> wasm -> cpu) e, su mobile,
    // verificato dopo il caricamento del catalogo (vedi verificaBackend).
    await this.cambiaBackend(PARAMS.get('backend') ? [PARAMS.get('backend'), 'wasm', 'cpu'] : ['webgl', 'wasm', 'cpu']);
    if (!this.T) this.impostaTier();
    console.info('[Scan3D] TensorFlow backend:', tf.getBackend(), '- livello:', this.tier, LOW_END ? '(dispositivo lento)' : '');
    await Promise.all([loadScript('vendor/mobilenet.min.js'), loadScript('vendor/GLTFLoader.js')]
      .map(p => p.catch(e => { throw new Error('script non caricato: ' + e.message); })));
    this.say('Scarico il modello di riconoscimento…');
    this.net = await mobilenet.load({ version: 2, alpha: 1.0, modelUrl: 'vendor/mobilenet/model.json' });
    // 1) vettori pre-calcolati: avvio immediato, niente immagini da scaricare/elaborare
    try {
      const res = await fetch(new URL('riferimenti/vettori.json', document.baseURI), { cache: 'no-cache' });
      if (res.ok) {
        for (const r of await res.json()) {
          if (!MODELLI_PERSONALI.has(r.model)) continue;
          this.refs.push({ name: r.name, model: r.model, credit: r.credit || '', aspect: r.aspect, file: r.file, vectors: r.vectors.map(v => Float32Array.from(v)) });
        }
        await this.verificaBackend();
        this.say(this.refs.length ? 'Pronto: inquadra un componente (scheda madre, scheda video, alimentatore, RAM, ventola, hard disk, case…).' : 'Riconoscimento non disponibile: nessuna immagine configurata.');
        return;
      }
    } catch (e) { console.warn('Vettori pre-calcolati non disponibili, calcolo dalle immagini', e); }
    // 2) fallback: calcola i vettori dalle immagini del catalogo
    // immagini autorizzate: le salva lo sviluppatore in riferimenti/
    const list = new URL(this.getAttribute('catalogo') || 'riferimenti/elenco.json', document.baseURI);
    try {
      const res = await fetch(list, { cache: 'no-cache' });
      if (!res.ok) throw new Error(res.status);
      const voci = await res.json();
      // carica tutte le immagini e prepara i ritagli
      const prep = [];
      let i = 0, fallite = 0;
      for (const r of voci) {
        if (!MODELLI_PERSONALI.has(r.model)) continue;
        this.say(`Carico i riferimenti… ${++i}/${voci.length}`);
        try {
          const img = await loadImage(new URL(r.file, list).href);
          const targets = r.ritagli ? r.ritagli.map(t => cropRect(img, t)) : [img];
          for (const t of targets) {
            const d = onDark(t);
            prep.push({ r, t, aspect: t.width / t.height });
            prep.push({ r, t: d, aspect: d.width / d.height });
          }
        } catch (e) { fallite++; console.warn('Immagine non caricata:', r.file, e); }
      }
      if (fallite) console.warn('Immagini fallite:', fallite, 'di', voci.length);
      // un unico embedding batch per tutti i ritagli (veloce anche su telefono)
      const allCrops = [];
      for (const p of prep) { allCrops.push(crop(p.t, p.aspect, 1), crop(p.t, p.aspect, 0.85)); }
      const vecs = allCrops.length ? await this.embed(allCrops) : [];
      prep.forEach((p, k) => this.refs.push({
        name: p.r.name, model: p.r.model,
        credit: p.r.glb_credit || '', img: p.t, aspect: p.aspect, vectors: [vecs[k * 2], vecs[k * 2 + 1]]
      }));
    } catch (e) {
      console.warn('Elenco non leggibile', e);
      this.say('Errore nel caricare il catalogo: ' + e.message);
    }
    if (this.refs.length) this.say('Pronto: inquadra un componente (scheda madre, scheda video, alimentatore, RAM, ventola, hard disk, case…).');
    else if (!this.$('#msg').textContent.startsWith('Errore')) this.say('Riconoscimento non disponibile: nessuna immagine configurata.');
  }
  // prova i backend nell'ordine dato; ritorna true se uno funziona
  async cambiaBackend(lista) {
    for (const nome of [...new Set(lista)]) {
      try {
        if (nome === 'wasm') {
          if (!tf.wasm) await loadScript('vendor/wasm/tf-backend-wasm.min.js');
          tf.wasm.setWasmPaths(new URL('vendor/wasm/', document.baseURI).href);
        }
        if (tf.getBackend() === nome || await tf.setBackend(nome)) {
          await tf.ready();
          if (tf.getBackend() === nome) { this.impostaTier(); return true; }
        }
      } catch (e) { console.warn(`[Scan3D] backend ${nome} non disponibile`, e); }
    }
    return false;
  }
  impostaTier(forza) {
    const b = tf.getBackend();
    this.tier = forza || PARAMS.get('tier') ||
      (b === 'webgl' ? (LOW_END ? 'lite' : 'full') : b === 'wasm' ? 'lite' : 'ultra');
    this.T = TIERS[this.tier];
    if (this.tier !== 'full' && this.renderer) this.renderer.setPixelRatio(1);
  }
  // su mobile controlla che gli embedding WebGL siano coerenti con il catalogo
  // (alcune GPU mobili hanno precisione ridotta): altrimenti passa a WASM/CPU
  async verificaBackend() {
    if (tf.getBackend() !== 'webgl' || !IS_MOBILE || PARAMS.has('backend')) return;
    try {
      // GPU lente: WebGL a 16 bit -> embedding alterati e riconoscimento sbagliato. Si evita del tutto.
      const prec = tf.backend().floatPrecision ? tf.backend().floatPrecision() : 32;
      console.info('[Scan3D] precisione WebGL:', prec, 'bit');
      if (prec < 32) throw new Error('WebGL a precisione ridotta (' + prec + ' bit)');
      const r = this.refs.find(x => x.file);
      if (!r) return;
      const img = await loadImage(new URL('riferimenti/' + r.file, document.baseURI).href);
      const v = (await this.embed([crop(img, r.aspect, 1)]))[0];
      const sim = Math.max(...r.vectors.map(u => dot(u, v)));
      console.info('[Scan3D] verifica WebGL, similarità con il catalogo:', sim.toFixed(3));
      if (sim < SOGLIA_VERIFICA) throw new Error('embedding WebGL non coerenti (' + sim.toFixed(2) + ')');
    } catch (e) {
      console.warn('[Scan3D] WebGL scartato:', e);
      await this.cambiaBackend(['wasm', 'cpu']);
    }
  }
  // se i fotogrammi sono troppo lenti scala a un livello più leggero (mai il contrario)
  adatta(ms) {
    if (!this.warm) { this.warm = true; return; } // il 1° fotogramma include la compilazione degli shader
    this.ms = this.ms ? this.ms * 0.6 + ms * 0.4 : ms;
    const next = { full: ['lite', 1800], lite: ['ultra', 4500] }[this.tier];
    if (next && this.ms > next[1]) {
      console.info(`[Scan3D] fotogrammi lenti (${Math.round(this.ms)} ms): livello ${next[0]}`);
      this.impostaTier(next[0]); this.ms = 0;
    }
  }
  async embed(canvases) {
    // a chunk: su telefono la GPU ha un limite di texture (es. 4096) e uno stack
    // di tante immagini supera quel limite -> errore "texture size greater than maximum".
    // Su WASM/CPU un'immagine alla volta, cedendo il controllo alla UI tra una e l'altra
    // (altrimenti la pagina si blocca per secondi).
    const values = [], size = tf.getBackend() === 'webgl' ? (this.T ? this.T.batch : 8) : 1;
    for (let i = 0; i < canvases.length; i += size) {
      const chunk = canvases.slice(i, i + size);
      let input, out, unit;
      try {
        input = tf.tidy(() => tf.stack(chunk.map(c => tf.browser.fromPixels(c))));
        out = this.net.infer(input, true);
        unit = tf.tidy(() => out.div(out.norm(2, 1, true)));
        const flat = await unit.data(), d = flat.length / chunk.length;
        for (let k = 0; k < chunk.length; k++) values.push(flat.slice(k * d, (k + 1) * d));
      } finally {
        tf.dispose([input, out, unit].filter(Boolean));
      }
      if (size === 1 && i + 1 < canvases.length) await yieldUI();
    }
    return values;
  }
  // confronta un fotogramma con le immagini autorizzate, in due stadi:
  // 1 solo embedding per scremare le classi impossibili (veloce anche su telefono),
  // poi crops multipli solo per le 5 classi candidate
  async match(source) {
    const refs = this.refs, T = this.T || TIERS.full;
    if (!refs.length) return { ok: false, score: 0 };
    const width = source.videoWidth || source.width;
    const height = source.videoHeight || source.height;
    if (!width || !height) throw new Error('Fotogramma non ancora disponibile (dimensioni video nulle).');
    source = snapshot(source);
    const miniatura = thumb(source);
    const probe = (await this.embed([crop(source, 1, 0.9)]))[0];
    const rank = refs.map(r => ({ r, s: Math.max(...r.vectors.map(u => dot(u, probe))) }))
      .sort((a, b) => b.s - a.s);
    const names = [...new Set(rank.map(x => x.r.name))].slice(0, T.classi);
    if (this.tier !== 'full') await yieldUI();
    // un ritaglio per ogni rapporto d'aspetto distinto delle migliori immagini di ogni classe
    // (prima ogni immagine del catalogo produceva i suoi ritagli: fino a ~150 inferenze a fotogramma)
    const crops = [], owner = [];
    for (const nome of names) {
      const aspects = [];
      for (const x of rank) {
        if (x.r.name !== nome) continue;
        if (!aspects.some(a => Math.abs(a - x.r.aspect) < 0.15)) aspects.push(x.r.aspect);
        if (aspects.length >= T.aspetti) break;
      }
      for (const a of aspects) for (const sc of T.scale) { crops.push(crop(source, a, sc)); owner.push(nome); }
    }
    const q = await this.embed(crops);
    // per ogni classe la media dei 3 migliori match: piu robusta del massimo singolo
    const per = {};
    q.forEach((v, n) => {
      for (const r of refs) {
        if (r.name !== owner[n]) continue;
        for (const u of r.vectors) (per[r.name] = per[r.name] || []).push({ ref: r, score: dot(u, v) });
      }
    });
    const scores = {};
    for (const [nome, lista] of Object.entries(per)) {
      lista.sort((a, b) => b.score - a.score);
      scores[nome] = { ref: lista[0].ref, score: lista.slice(0, 3).reduce((s, x) => s + x.score, 0) / Math.min(3, lista.length) };
    }
    const [best, second] = Object.values(scores).sort((a, b) => b.score - a.score);
    // serve superare la soglia e staccare nettamente la seconda candidata
    // Accetta solo corrispondenze forti con il catalogo di immagini autorizzate.
    // Soglia e margine più severi riducono i falsi positivi tra componenti simili.
    const ok = best.score * 100 >= +(this.getAttribute('soglia') || 68) &&
      (!second || best.score - second.score > +(this.getAttribute('margine') || 0.05));
    return { ...best, ok, secondScore: second ? second.score : 0, thumb: miniatura };
  }
  show(ref, score) {
    const ar = !!this.stream; // se arriva dalla livecam, resta in realta aumentata
    if (!ar) this.stop();
    else {
      const v = this.$('video');
      this.$('.view').classList.add('ar');
      this.$('canvas').style.aspectRatio = `${v.videoWidth || 4} / ${v.videoHeight || 3}`;
      this.$('#live').textContent = 'Esci dall\u2019AR';
    }
    this.ref = ref; this.img = ref.img; this.name = ref.name; this.build();
    if (ar && this.renderer) { // in AR il modello ruota lentamente da solo
      let ultimo = 0;
      const spin = t => {
        if (!this.stream || !this.mesh || this.xrSession) return;
        if (this.tier === 'full' || t - ultimo >= 33) { ultimo = t; this.mesh.rotation.y += 0.008; this.draw(); }
        requestAnimationFrame(spin);
      };
      requestAnimationFrame(spin);
    }
    // se il dispositivo supporta la AR WebXR, offri il posizionamento nello spazio
    const xr = this.$('#xrar');
    xr.hidden = !(this.xrOK && this.renderer && this.mesh);
    this.say(`Riconosciuto: ${ref.name} (${Math.round(score * 100)}%). Modello 3D in realt\u00e0 aumentata` +
      (ref.credit ? ` (${ref.credit})` : '') +
      (this.noGL ? ' — anteprima non disponibile, scarica lo STL.'
        : ar ? ': trascina il modello per ruotarlo, "Ferma la scansione" per chiudere.'
        : ': trascina per ruotarlo.'));
  }
  clear() {
    this.removeMesh();
    this.mesh = this.img = this.ref = null;
    this.$('#stl').disabled = true;
    this.$('#xrar').hidden = true;
    this.draw();
  }
  removeMesh() {
    if (!this.mesh) return;
    this.scene.remove(this.mesh);
    this.mesh.traverse(o => { if (o.isMesh) { o.geometry.dispose(); o.material.dispose(); } });
    this.mesh = null;
  }
  draw() {
    const canvas = this.$('canvas'), w = canvas.clientWidth, h = canvas.clientHeight || w;
    if (!w) return;
    if (!this.renderer) return this.drawFallback();
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
    this.renderer.render(this.scene, this.camera);
  }
  // fallback 2D quando WebGL non esiste: niente anteprima, ma lo STL resta scaricabile
  drawFallback() {
    const canvas = this.$('canvas'), w = canvas.clientWidth, h = canvas.clientHeight || w;
    if (!w) return;
    canvas.width = w; canvas.height = h;
    const x = canvas.getContext('2d');
    if (!x) return;
    x.clearRect(0, 0, w, h);
    if (!this.$('.view').classList.contains('ar')) { x.fillStyle = '#16324f'; x.fillRect(0, 0, w, h); }
    x.fillStyle = '#f2b134'; x.font = `600 ${Math.round(w / 14)}px system-ui`;
    x.textAlign = 'center';
    x.fillText(this.mesh ? `${this.name} — modello 3D pronto` : 'Inquadra un componente', w / 2, h / 2 - w / 40);
    x.fillStyle = '#ffffff'; x.font = `${Math.round(w / 22)}px system-ui`;
    if (this.mesh) x.fillText('Anteprima WebGL non disponibile: scarica lo STL', w / 2, h / 2 + w / 20);
  }
  async start() {
    const btn = this.$('#live'), v = this.$('video'), view = this.$('.view');
    btn.disabled = true;
    if (!navigator.mediaDevices?.getUserMedia) {
      this.say('Fotocamera non supportata: apri il sito in HTTPS con un browser compatibile.');
      btn.disabled = false; return;
    }
    try {
      // Apri subito la fotocamera: il caricamento AI prosegue dopo la comparsa del video.
      this.say('Attivazione della fotocamera…');
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' },
          width: { ideal: IS_ANDROID || LOW_END ? 640 : 1280 }, height: { ideal: IS_ANDROID || LOW_END ? 480 : 960 },
          frameRate: { ideal: 24, max: 30 } },
        audio: false
      });
      v.srcObject = this.stream;
      v.muted = true;
      v.playsInline = true;
      v.autoplay = true;
      v.hidden = false;
      view.classList.add('scanning');

      // Chrome Android può risolvere play() prima che il primo fotogramma
      // sia realmente disponibile (o lasciare la Promise in sospeso).
      // Avvia la riproduzione senza bloccare il flusso e attendi i frame video.
      let playError = null;
      try {
        const playResult = v.play();
        if (playResult && typeof playResult.catch === 'function') {
          playResult.catch(err => { playError = err; });
        }
      } catch (err) {
        playError = err;
      }
      await new Promise((resolve, reject) => {
        if (v.readyState >= 2 && v.videoWidth > 0 && v.videoHeight > 0) {
          resolve(); return;
        }
        let done = false;
        const finish = (err) => {
          if (done) return;
          done = true;
          clearTimeout(timer);
          v.removeEventListener('loadeddata', check);
          v.removeEventListener('canplay', check);
          v.removeEventListener('playing', check);
          if (err) reject(err); else resolve();
        };
        const check = () => {
          if (v.readyState >= 2 && v.videoWidth > 0 && v.videoHeight > 0) finish();
        };
        const timer = setTimeout(() => {
          const detail = playError ? ` Riproduzione: ${playError.name || playError.message}.` : '';
          finish(new Error(`Il video della fotocamera non ha prodotto fotogrammi entro 12 secondi.${detail}`));
        }, 12000);
        v.addEventListener('loadeddata', check);
        v.addEventListener('canplay', check);
        v.addEventListener('playing', check);
        check();
      });
      this.clear();
      btn.textContent = 'Ferma la scansione';
      this.say('Fotocamera attiva. Preparo il riconoscimento…');
      await this.ready;
      if (!this.stream) return;
      if (!this.refs.length) { this.say('Nessuna immagine configurata.'); this.stop(); return; }
      this.scan(this.stream);
    } catch (e) {
      console.warn('Avvio scansione:', e);
      this.stop();
      this.say(`La fotocamera si è aperta, ma il video non è partito correttamente: ${e.message || e.name || 'errore sconosciuto'}. Chiudi altre app che usano la fotocamera e riprova.`);
    } finally {
      btn.disabled = false;
    }
  }
  async scan(stream) {
    // consenso nel tempo: piu robusto del margine istantaneo. La stessa classe deve
    // restare al top per 3 degli ultimi 6 fotogrammi, con punteggio medio oltre la soglia
    const storia = [];
    this.ultima = null;
    let cpuFallback = false;
    while (this.stream === stream) {
      let m;
      try {
        const t0 = performance.now();
        m = await this.match(this.$('video'));
        this.adatta(performance.now() - t0);
      } catch (e) {
        console.error('[Scan3D] Errore durante il riconoscimento:', e);
        // Fallback mirato: su alcuni Android Chrome il backend WebGL può fallire
        // durante l'inferenza. Riprova con il backend CPU, più lento ma compatibile.
        if (!cpuFallback && tf.getBackend() === 'webgl' && typeof tf.setBackend === 'function') {
          cpuFallback = true;
          try {
            this.say('Ottimizzo il riconoscimento per questo dispositivo…');
            if (!await this.cambiaBackend(['wasm', 'cpu'])) throw new Error('nessun backend di riserva');
            console.info('[Scan3D] Backend di riserva attivo:', tf.getBackend());
            continue;
          } catch (fallbackError) {
            console.error('[Scan3D] Fallback CPU non disponibile:', fallbackError);
          }
        }
        this.say('Errore nel riconoscimento: ' + (e.message || 'motore AI non disponibile') + '. Ricarica la pagina e riprova.');
        this.stop();
        return;
      }
      if (this.stream !== stream) return;
      // Il risultato vale per il fotogramma di quando è iniziato il calcolo. Se nel frattempo
      // l'inquadratura è cambiata, scarta il risultato e il consenso accumulato (niente "sfasamento").
      const video = this.$('video');
      const adesso = video.videoWidth ? thumb(video) : null;
      const mosso = (adesso && m.thumb && diffThumb(adesso, m.thumb) > SOGLIA_MOVIMENTO) ||
        (this.ultima && m.thumb && diffThumb(this.ultima, m.thumb) > SOGLIA_MOVIMENTO);
      this.ultima = adesso || m.thumb;
      if (mosso) {
        storia.length = 0;
        this.say('Tieni fermo il telefono sul componente: il riconoscimento richiede qualche istante.');
        await new Promise(ok => setTimeout(ok, this.T.pausa));
        continue;
      }
      storia.push({ name: m.ok && m.ref ? m.ref.name : null, score: m.score, ref: m.ok ? m.ref : null });
      // Diagnostica: mostra il miglior candidato anche quando non supera
      // le soglie, così si distingue un punteggio basso da un margine insufficiente.
      const candidato = m.ref?.name || 'nessun candidato';
      const percentuale = Math.round((m.score || 0) * 100);
      const distacco = Math.round(((m.score || 0) - (m.secondScore || 0)) * 100);
      this.$('#msg').dataset.diagnostica = `${candidato}: ${percentuale}% (distacco ${distacco} punti; backend ${tf.getBackend()})`;
      if (storia.length > this.T.finestra) storia.shift();
      const conteggi = {};
      for (const f of storia) if (f.name) (conteggi[f.name] = conteggi[f.name] || []).push(f);
      let bestN = null, bestC = 0, bestAvg = 0;
      for (const [n, arr] of Object.entries(conteggi)) {
        const c = arr.length, avg = arr.reduce((s, x) => s + x.score, 0) / c;
        if (c > bestC || (c === bestC && avg > bestAvg)) { bestN = n; bestC = c; bestAvg = avg; }
      }
      const soglia = +(this.getAttribute('soglia') || 68) / 100;
      if (bestN && bestC >= this.T.conferme && bestAvg >= soglia) {
        const frame = storia.filter(f => f.name === bestN).pop();
        return this.show(frame.ref, bestAvg);
      }
      this.say(bestN
        ? `Verifico il riferimento… ${bestN} ${Math.round(bestAvg * 100)}% (${bestC}/${this.T.conferme} conferme). Inquadra bene l’immagine del catalogo.`
        : `Cerco… ${this.$('#msg').dataset.diagnostica || 'inquadra una delle immagini presenti nel catalogo.'}`);
      await new Promise(ok => setTimeout(ok, this.T.pausa));
    }
  }
  stop(clearModel = false) {
    if (this.stream) this.stream.getTracks().forEach(t => t.stop());
    this.stream = null;
    this.$('video').hidden = true;
    this.$('.view').classList.remove('ar', 'scanning');
    this.$('canvas').style.aspectRatio = '';
    this.$('#live').textContent = 'Avvia la scansione AR';
    if (clearModel) this.clear();
  }
  // AR WebXR: posiziona il modello riconosciuto nello spazio reale (Android Chrome).
  // Mirino sul pavimento/superficie, tocco per piazzare il modello.
  async startXR() {
    if (!this.mesh || this.noGL) return;
    const btn = this.$('#xrar');
    btn.disabled = true;
    try {
      const session = await navigator.xr.requestSession('immersive-ar', {
        requiredFeatures: ['hit-test'], optionalFeatures: ['dom-overlay'],
        domOverlay: { root: this }
      });
      this.stop(); // la fotocamera la gestisce WebXR
      const rot = this.mesh.rotation.clone();
      const wrap = new THREE.Group();
      wrap.add(this.mesh);
      wrap.scale.setScalar(0.0018); // modelli AR più piccoli (circa 18 cm sul lato maggiore)
      wrap.visible = false;
      this.mesh = wrap;
      this.scene.add(this.mesh);
      const reticle = new THREE.Mesh(
        new THREE.RingGeometry(0.06, 0.08, 32).rotateX(-Math.PI / 2),
        new THREE.MeshBasicMaterial({ color: 0xf2b134 })
      );
      reticle.matrixAutoUpdate = false; reticle.visible = false;
      this.scene.add(reticle);
      this.renderer.xr.enabled = true;
      await this.renderer.xr.setSession(session);
      this.xrSession = session;
      const viewer = await session.requestReferenceSpace('viewer');
      const hitSource = await session.requestHitTestSource({ space: viewer });
      session.addEventListener('select', () => {
        if (!reticle.visible) return;
        this.mesh.position.setFromMatrixPosition(reticle.matrix);
        this.mesh.quaternion.setFromRotationMatrix(reticle.matrix);
        this.mesh.rotateX(-Math.PI / 2); // i modelli guardano la fotocamera
        this.mesh.visible = true;
        this.say('Modello piazzato! Muovi il telefono per vederlo da ogni angolo.');
      });
      this.renderer.setAnimationLoop((t, frame) => {
        if (frame && hitSource) {
          const hits = frame.getHitTestResults(hitSource);
          if (hits.length) {
            const pose = hits[0].getPose(frame.getReferenceSpace());
            reticle.visible = !this.mesh.visible;
            reticle.matrix.fromArray(pose.transform.matrix);
          } else reticle.visible = false;
        }
        this.renderer.render(this.scene, this.camera);
      });
      session.addEventListener('end', () => {
        this.renderer.setAnimationLoop(null);
        this.renderer.xr.enabled = false;
        this.scene.remove(reticle); reticle.geometry.dispose(); reticle.material.dispose();
        this.scene.remove(this.mesh);
        this.mesh = wrap.children[0] || null;
        if (this.mesh) { this.mesh.scale.setScalar(1); this.scene.add(this.mesh); this.mesh.rotation.copy(rot); }
        this.xrSession = null;
        this.draw();
        btn.disabled = false;
      });
      this.say('Punta una superficie e tocca lo schermo per piazzare il modello.');
    } catch (e) {
      console.warn('WebXR non disponibile:', e);
      this.say('AR WebXR non disponibile su questo dispositivo: resta l\u2019AR a sovrapposizione.');
    }
    btn.disabled = false;
  }
  disconnectedCallback() { this.stop(); }
  async load(file) {
    if (!file) return;
    this.stop(); this.clear();
    const url = URL.createObjectURL(file);
    try {
      await this.ready;
      const m = await this.match(await loadImage(url));
      if (m.ok) this.show(m.ref, m.score);
      else this.say(`Immagine non riconosciuta (${Math.round(m.score * 100)}%): nessun modello creato.`);
    } catch { this.say('Impossibile analizzare l\u2019immagine.'); }
    URL.revokeObjectURL(url);
  }
  build() {
    // Nessuna geometria generata o modello alternativo: solo GLB personali autorizzati.
    if (this.ref && MODELLI_PERSONALI.has(this.ref.model)) return this.buildModel();
    this.removeMesh();
    this.$('#stl').disabled = true;
    this.say('Nessun modello personale autorizzato per questo riconoscimento.');
  }
  // carica un modello GLB locale o della libreria (una sola volta per URL),
  // normalizzato a ~95 unità mantenendo geometrie e materiali originali
  loadGLB(url) {
    if (!this.glbCache) this.glbCache = new Map();
    if (!this.glbCache.has(url))
      this.glbCache.set(url, new Promise((ok, ko) =>
        new THREE.GLTFLoader().load(url, g => ok(g.scene), undefined, ko)));
    return this.glbCache.get(url).then(scene => {
      const obj = scene.clone(true);
      const bb = new THREE.Box3().setFromObject(obj);
      const size = bb.getSize(new THREE.Vector3()), center = bb.getCenter(new THREE.Vector3());
      const s = 95 / Math.max(size.x, size.y, size.z, 1e-6);
      const wrap = new THREE.Group();
      obj.scale.setScalar(s);
      obj.position.sub(center.multiplyScalar(s));
      wrap.add(obj);
      return wrap;
    });
  }
  async buildModel() {
    const modello = this.ref && this.ref.model;
    if (!MODELLI_PERSONALI.has(modello) || !THREE.GLTFLoader) {
      this.removeMesh();
      this.say('Modello non autorizzato: sono ammessi solo i modelli in modelli-personali/.');
      return;
    }
    const rot = this.mesh ? this.mesh.rotation.clone() : new THREE.Euler(-0.4, 0.4, 0);
    this.removeMesh();
    const manuale = `modelli-personali/${modello}.glb`;
    try {
      this.say(`Carico il modello personale ${modello}.glb…`);
      const obj = await this.loadGLB(manuale);
      this.mesh = obj;
      this.mesh.rotation.copy(rot);
      this.scene.add(this.mesh);
      this.draw();
      this.say(`Modello personale caricato: ${this.ref.name}.`);
      this.$('#stl').disabled = false;
    } catch (e) {
      console.warn(`Modello personale non disponibile: ${manuale}`, e);
      this.removeMesh();
      this.$('#stl').disabled = true;
      this.say(`Modello personale mancante: aggiungi ${modello}.glb in modelli-personali/. Nessun altro modello verrà caricato.`);
    }
  }
  download() {
    // raccoglie i triangoli: mesh singola (rilievo) oppure intero gruppo (modello procedurale)
    const tris = [];
    const push = g => {
      const p = g.attributes.position;
      if (g.index) for (let i = 0; i < g.index.count; i++) tris.push(p.getX(g.index.array[i]), p.getY(g.index.array[i]), p.getZ(g.index.array[i]));
      else for (let i = 0; i < p.count; i++) tris.push(p.getX(i), p.getY(i), p.getZ(i));
    };
    if (this.mesh.isMesh) push(this.mesh.geometry);
    else {
      this.mesh.updateWorldMatrix(true, true);
      this.mesh.traverse(o => { if (o.isMesh) push(o.geometry.clone().applyMatrix4(o.matrixWorld)); });
    }
    const count = tris.length / 9, v = new DataView(new ArrayBuffer(84 + count * 50));
    v.setUint32(80, count, true);
    const t = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
    for (let f = 0; f < count; f++) {
      t.forEach((q, k) => q.set(tris[f*9 + k*3], tris[f*9 + k*3 + 1], tris[f*9 + k*3 + 2]));
      const norm = new THREE.Triangle(...t).getNormal(new THREE.Vector3());
      [norm, ...t].forEach((q, k) => [q.x, q.y, q.z].forEach((val, m) => v.setFloat32(84 + f*50 + k*12 + m*4, val, true)));
    }
    this.save(new Blob([v.buffer], { type: 'model/stl' }), (this.name || 'scansione') + '.stl');
  }
  save(blob, name) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
}
customElements.define('scan-3d', Scan3D);
