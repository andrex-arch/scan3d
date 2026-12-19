# Scan3D AR

Scan3D è un'applicazione web che riconosce componenti hardware per PC tramite la fotocamera e mostra il relativo modello 3D nel browser. Il progetto usa un catalogo di immagini autorizzate e un modello AI eseguito localmente.

**Regola fondamentale sui modelli 3D:** Scan3D carica esclusivamente i file `.glb` presenti nella cartella `modelli-personali/`. Non scarica modelli 3D da Internet e non usa modelli alternativi, procedurali o di fallback. Se il file personale richiesto non è disponibile, il modello 3D non viene mostrato.

## Funzionalità

- Riconoscimento dei componenti tramite fotocamera e catalogo di immagini autorizzate.
- Elaborazione delle immagini sul dispositivo con TensorFlow.js e MobileNet.
- Visualizzazione del modello GLB personale associato alla categoria riconosciuta.
- Rotazione del modello tramite trascinamento con un dito o il mouse.
- Ridimensionamento tramite gesto pinch con due dita sui dispositivi touch.
- Esportazione del modello visualizzato in formato STL.
- Arresto della scansione: spegne la fotocamera, nasconde il video e rimuove il modello 3D dalla scena.
- Librerie e pesi AI inclusi localmente nella cartella `vendor/`.

## Avvio

1. Scarica o clona il repository mantenendo la struttura delle cartelle.
2. Avvia un server web locale dalla cartella del progetto, ad esempio:

   ```bash
   python -m http.server 8000
   ```

3. Apri `http://localhost:8000` nel browser.
4. Premi **Avvia la scansione AR** e autorizza l'accesso alla fotocamera.

Per usare la fotocamera da un dispositivo o da un sito pubblicato è necessario HTTPS. `localhost` è consentito dai browser per lo sviluppo locale.

## Utilizzo

1. Inquadra una delle immagini presenti nel catalogo `riferimenti/`, mantenendola ben visibile e illuminata.
2. Scan3D confronta l'inquadratura con i riferimenti autorizzati. Per confermare una corrispondenza richiede una somiglianza media almeno del 68%, un margine rispetto alla seconda candidata e almeno 4 conferme negli ultimi 6 fotogrammi.
3. Se la categoria è autorizzata e il relativo file esiste in `modelli-personali/`, il modello viene caricato nella scena.
4. Trascina il modello per ruotarlo. Su touchscreen usa due dita per modificarne la scala (pinch).
5. Premi **Scarica STL** per esportare il modello visualizzato.
6. Premi **Ferma la scansione** per spegnere la fotocamera e rimuovere dalla scena il modello 3D. Per riprendere, premi nuovamente **Avvia la scansione AR**.

Il riconoscimento è basato su similarità visiva e soglie: può non riconoscere immagini non presenti nel catalogo o rifiutare inquadrature poco nitide, parziali o con illuminazione sfavorevole.

## Modelli 3D personali

La cartella `modelli-personali/` è l'unica origine consentita per i modelli 3D. Inserisci direttamente al suo interno i file GLB con questi nomi esatti:

| Categoria | Nome file |
|---|---|
| Scheda video | `scheda-video.glb` |
| Scheda madre | `scheda-madre.glb` |
| Alimentatore | `alimentatore.glb` |
| RAM | `ram.glb` |
| Dissipatore | `dissipatore.glb` |
| Ventola | `ventola.glb` |
| Hard disk | `hard-disk.glb` |
| Case | `case.glb` |

Indicazioni:

- Usa il formato `.glb` e non rinominare i file in modo diverso.
- Non creare sottocartelle dentro `modelli-personali/`.
- Per sostituire un modello, sovrascrivi il file corrispondente e ricarica la pagina.
- Se manca il GLB della categoria riconosciuta, Scan3D mostra un messaggio e non carica un altro modello.
- Le categorie senza un modello personale valido non producono un modello 3D.

La cartella contiene anche `LEGGIMI.txt` con le istruzioni sintetiche per aggiungere i modelli.

## Catalogo delle immagini di riconoscimento

Il catalogo è contenuto in `riferimenti/`:

- `elenco.json` contiene l'elenco dei riferimenti e la categoria (`model`) associata.
- `reali/` contiene le immagini di riferimento.
- `vettori.json` contiene i vettori pre-calcolati usati per velocizzare il riconoscimento.
- `ATTRIBUZIONE.md` contiene le attribuzioni delle risorse del catalogo.

Per aggiungere o sostituire immagini, aggiorna `riferimenti/elenco.json` usando percorsi relativi validi e assegna a ogni voce una categoria `model` coerente con uno dei nomi autorizzati sopra. Il modello 3D associato viene cercato esclusivamente in `modelli-personali/`.

Se modifichi le immagini o il catalogo, aggiorna anche `riferimenti/vettori.json` con la procedura di generazione prevista dal tuo ambiente di sviluppo. Non eliminare il file dei vettori se vuoi mantenere il caricamento rapido del catalogo.

## Struttura del progetto

```text
scan3d/
├── index.html
├── scan3d.js
├── README.md
├── LICENSE
├── modelli-personali/
│   ├── LEGGIMI.txt
│   └── *.glb
├── riferimenti/
│   ├── elenco.json
│   ├── vettori.json
│   ├── ATTRIBUZIONE.md
│   └── reali/
└── vendor/
    ├── three.min.js
    ├── GLTFLoader.js
    ├── tf.min.js
    ├── mobilenet.min.js
    └── mobilenet/
        ├── model.json
        └── pesi del modello (*.bin)
```

Mantieni questi file e cartelle: sono usati dall'applicazione per la visualizzazione 3D, il caricamento dei GLB e il riconoscimento AI. Non è necessario installare dipendenze npm per eseguire la versione già pronta contenuta nel progetto.

## Privacy e requisiti

- La fotocamera viene attivata solo dopo il consenso dell'utente.
- Le immagini della fotocamera vengono analizzate nel browser e non vengono inviate a un servizio di riconoscimento remoto.
- Le librerie e il modello AI sono inclusi nella cartella `vendor/`.
- È necessario un browser moderno con supporto a `getUserMedia`, WebGL e JavaScript.
- Per l'accesso alla fotocamera fuori da `localhost` è richiesto HTTPS.

## Pubblicazione

È possibile pubblicare l'intera cartella su un hosting statico compatibile, ad esempio GitHub Pages. Carica la struttura completa, comprese `vendor/`, `riferimenti/` e `modelli-personali/`, senza spostare o rinominare i file. Attiva HTTPS e verifica che la pagina possa accedere alla fotocamera.

## Risoluzione dei problemi

- **La fotocamera non parte:** verifica i permessi del browser e che la pagina sia aperta su HTTPS o `localhost`.
- **Il componente non viene riconosciuto:** controlla luce, messa a fuoco e inquadratura; il sistema riconosce solo i riferimenti presenti nel catalogo.
- **Il modello 3D non appare:** verifica che esista il file `.glb` con il nome esatto in `modelli-personali/` e che il file sia valido.
- **Il modello non si aggiorna dopo la sostituzione:** ricarica la pagina, eventualmente con aggiornamento forzato (`Ctrl+F5` su Windows/Linux).
- **L'esportazione STL non è disponibile:** prima deve essere caricato correttamente un modello personale.

## Licenza e attribuzioni

Consulta `LICENSE` e `riferimenti/ATTRIBUZIONE.md` per le informazioni sulle licenze e le attribuzioni delle risorse incluse.

## Prestazioni sui telefoni lenti

Il riconoscimento si adatta al dispositivo:

- **Backend AI**: prova WebGL, poi WASM (incluso in `vendor/wasm/`), poi CPU. Su mobile gli embedding WebGL vengono verificati contro il catalogo; se non sono coerenti si passa automaticamente a WASM.
- **Livelli** `full` / `lite` / `ultra`: cambiano solo batch e pause, non la precisione: classi, ritagli e conferme sono identici su tutti i dispositivi. I telefoni lenti sono più lenti ma riconoscono come gli altri.
- WebGL a precisione ridotta (16 bit, tipico delle GPU lente) viene scartato a favore di WASM.
- **Meno inferenze per fotogramma**: un ritaglio per rapporto d'aspetto distinto, non uno per ogni immagine del catalogo (prima fino a ~150 inferenze a fotogramma).
- **Nessuno sfasamento**: ogni riconoscimento lavora su un'istantanea unica del fotogramma e il risultato viene scartato se nel frattempo l'inquadratura è cambiata (sui telefoni lenti ogni calcolo dura secondi). Tieni fermo il telefono sul componente.
- Fotocamera a 640×480 su Android, rendering 3D senza antialiasing sui telefoni lenti, interfaccia che non si blocca durante l'inferenza.
- Parametri per le prove: `?lite=1`, `?backend=webgl|wasm|cpu`, `?tier=full|lite|ultra`.
