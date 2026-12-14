# Scan3D AR

Inquadra un **componente reale del PC** con la fotocamera: appena viene riconosciuto, il suo **modello 3D caricato da internet (GLB)** appare in **realtà aumentata** sopra la scena, direttamente nel browser. Il modello si può scaricare in STL. Non serve installare nulla.

**Provalo:** `https://github.com/andreaprattico2018-arch/scan3d-nuovo`

## Come si usa

1. Premi **Avvia la scansione AR** e consenti l’accesso alla fotocamera (serve HTTPS; in locale va bene `http://localhost`).
2. Inquadra un componente — scheda video, scheda madre, alimentatore, RAM, dissipatore, ventola, hard disk, case — centrato e ben illuminato.
3. Quando la stessa componente resta la migliore candidata per qualche fotogramma (con punteggio medio oltre la soglia), il suo modello 3D appare in AR sopra la scena: trascinalo per ruotarlo.
4. Su **Android con Chrome** (WebXR) compare anche il pulsante **"Posiziona nel tuo spazio"**: lo mette in AR vera, con mirino sul pavimento e tocco per piazzare il modello 3D nello spazio. Poi **Scarica STL** per salvarlo.

## Aggiungere le immagini autorizzate (sviluppatore)

1. Copia le immagini (JPG o PNG, circa 512 px) nella cartella `riferimenti/`.
2. Elencale in `riferimenti/elenco.json`, rispettando maiuscole e minuscole nei nomi dei file:

```json
[
  { "name": "Scheda video", "file": "reali/scheda-video-1.jpg", "model": "scheda-video" },
  { "name": "Alimentatore", "file": "reali/alimentatore-2.jpg", "model": "alimentatore" }
]
```

### Riconoscere i componenti di una foto

Per far sì che l’utente possa inquadrare un **singolo componente** di un’immagine (es. la scheda video dentro la foto di un PC), elenca i componenti con `ritagli`: rettangoli normalizzati (0–1) ritagliati dalla stessa foto, e `model`: il tipo di modello 3D procedurale da generare dinamicamente quando il componente viene riconosciuto (`case`, `alimentatore`, `dissipatore`, `ram`, `scheda-video`, `ventola`, `hard-disk`, `gabbia`, `scheda-madre`):

```json
[
  { "name": "PC completo", "file": "homebuiltpc.jpg", "model": "case",
    "ritagli": [{ "x": 0.08, "y": 0.02, "w": 0.86, "h": 0.96 }] },
  { "name": "Scheda video", "file": "homebuiltpc.jpg", "model": "scheda-video",
    "ritagli": [{ "x": 0.15, "y": 0.78, "w": 0.36, "h": 0.14 }] }
]
```

### Vettori pre-calcolati (avvio rapido)

Il sito carica `riferimenti/vettori.json`: gli embedding MobileNet di tutte le foto di riferimento, pre-calcolati. Così all'avvio scarica solo il modello AI (~14 MB, in `vendor/`) e i vettori (~2 MB): niente foto da scaricare né da elaborare, pronto in pochi secondi anche su telefono. Se `vettori.json` manca, il sito calcola i vettori dalle immagini del catalogo (più lento, ma funziona uguale).

Dopo aver modificato `riferimenti/` o `elenco.json`, rigenera i vettori (serve il server locale avviato):

```bash
npm i @tensorflow/tfjs @tensorflow-models/mobilenet jpeg-js
node strumenti/genvec.js
```

### Riconoscere i componenti

Per **riconoscere componenti reali** (non solo la foto del PC) aggiungi in `riferimenti/reali/` alcune foto reali di ogni componente (JPG, ~512 px, da Wikimedia Commons o tue) ed elenciale in `elenco.json` con lo stesso `name` e `model` dei ritagli della foto, così i punteggi si sommano per nome (con la media dei 3 migliori match). Ogni foto viene indicizzata anche in variante "su schermo" (sfondo scuro), così funziona anche inquadrando la foto del componente mostrata su un monitor.

Per mostrare in AR un **modello 3D reale preso da internet** aggiungi il campo `glb` con un URL `.glb` raggiungibile con CORS (es. Poly Pizza, CC0): il modello viene scaricato dinamicamente quando il componente viene riconosciuto, normalizzato e centrato nella scena. Se il GLB non carica, torna il modello procedurale di `model`:

```json
{ "name": "Scheda video", "file": "reali/scheda-video-1.jpg", "model": "scheda-video",
  "glb": "https://static.poly.pizza/ESEMPIO.glb", "glb_credit": "Autore (Poly Pizza, CC0)" }
```

3. Carica la cartella su GitHub insieme al resto del sito.

La soglia di somiglianza predefinita è 45 con margine 0.015 sulla seconda candidata: cambiali con `<scan-3d soglia="60" margine="0.03"></scan-3d>`. Le immagini in un repository pubblico sono visibili a tutti.

## Privacy

Le immagini vengono elaborate sul tuo dispositivo e non vengono caricate online. **Librerie e modello AI sono ospitati in locale** nella cartella `vendor/` (three.js, tfjs, MobileNet con i pesi): l'unico traffico esterno sono i modelli GLB di Poly Pizza mostrati in AR. Su GitHub Pages basta caricare anche la cartella `vendor/` (~16 MB).

## Pubblicare la tua copia con GitHub Pages

1. Crea un repository **pubblico** su GitHub.
2. Con **Add file → Upload files** carica `index.html`, `scan3d.js`, `README.md` e tutta la cartella `riferimenti/` (inclusi `reali/` e `ATTRIBUZIONE.md`) nella cartella principale. In totale sono ~10 MB, ben dentro il limite di 1 GB di GitHub Pages.
3. Vai in **Settings → Pages**, scegli **Deploy from a branch**, ramo `main`, cartella `/ (root)`, poi **Save**.
4. Dopo qualche minuto l’indirizzo `https://github.com/andreaprattico2018-arch/scan3d-nuovo` è pronto: GitHub Pages serve in **HTTPS**, quindi la fotocamera funziona senza configurazioni aggiuntive. Le immagini di riferimento vengono caricate dal repository stesso e restano sul dispositivo dell’utente.

## Inserire lo scanner in un altro sito

```html
<scan-3d></scan-3d>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/gh/panellavallauri-eng/scan3d@main/scan3d.js"></script>
```

La livecam richiede una pagina in HTTPS.


## Asset 3D locali ad alta definizione (versione 20)

- `modelli/case.glb`: case ATX con telaio, pannello in vetro fumé, griglia frontale,
  tre ventole, I/O, scheda madre, slot, GPU, copertura PSU, ventola posteriore,
  piedini e viti.
- `modelli/dissipatore.glb`: dissipatore tower con pacco alettato ad alta densità,
  heatpipe in rame, piastra di contatto, telaio ventola, pale, mozzo e fissaggi.

Il riconoscimento continua a selezionare il componente tramite `ref.model`. Per
case e dissipatore viene caricato prima il GLB locale incluso nel progetto; in
caso di errore o file mancante viene usato il costruttore procedurale integrato.
Gli altri componenti mantengono i rispettivi costruttori procedurali.


## Libreria di modelli 3D

Scan3D seleziona modelli GLB pre-generati in base alla categoria riconosciuta. Il caricamento segue questo ordine:

1. GLB locale in `modelli/` (attualmente case e dissipatore).
2. GLB associato alla categoria nel catalogo `riferimenti/elenco.json` (Poly Pizza, CC0).
3. Modello procedurale di riserva se l'asset non è disponibile.

I modelli GLB della libreria non vengono generati durante la scansione. Le categorie che usano URL esterni richiedono Internet per scaricare il modello al primo utilizzo; i modelli caricati restano nella cache della sessione.


## Inserire manualmente i propri modelli 3D

Copia i file `.glb` nella cartella `modelli-personali/`, usando esattamente questi nomi:
`scheda-video.glb`, `scheda-madre.glb`, `alimentatore.glb`, `ram.glb`,
`dissipatore.glb`, `ventola.glb`, `hard-disk.glb`, `case.glb`.

I file personali hanno priorità sugli asset inclusi e sui modelli remoti del catalogo.
Non occorre modificare JavaScript o JSON: basta copiare il GLB nella cartella e
ricaricare Scan3D. È preferibile usare GLB perché contiene in un unico file mesh,
materiali e texture.
