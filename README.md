# Block Matching Motion Estimation and Backward Warping

In questo documento viene descritto il percorso di sviluppo
del progetto, partendo dall'implementazione sequenziale e
discutendo le decisioni progettuali e le ottimizzazioni
introdotte nelle successive implementazioni CUDA sulla base
dei risultati ottenuti attraverso il profiling.

Sono presenti due versioni del programma:
* **image**: è la versione su cui ci si è incentrati per lo sviluppo e le ottimizzazioni incrementali del programma CUDA. Va considerata come l'oggetto di interesse principale di questo progetto.
* **video**: realizzata per capire come la versione per immagini, (con il massimo delle ottimizzazioni), si comportasse qualora venisse estesa al caso d'uso dell'interpolazione di frame nel contesto video.  

## Indice

- [Come compilare](#come-compilare)
- [Implementazione naive con il linguaggio C](#implementazione-naive-con-il-linguaggio-c)
- [Implementazione naive con CUDA C](#implementazione-naive-con-cuda-c)
- [Prime ottimizzazioni](#prime-ottimizzazioni)

## TODO - Come compilare
Per far funzionare video_framegen se vuoi vederlo in
azione devi installare un pacchetto

	winget install -e --id Gyan.FFmpeg


Il file compile.bat serve a compilare tutto in
maniera automatica, immagino tu stia lavorando su
windows (niente bash :/ ), nello specifico:
- .\compile.bat 		// compila tutto
- .\compile.bat algo 	// compila solo la "nostra
		 				// libreria" nella cartella
		  				// algorithms
- .\compile.bat img		// compila solo image_framegen.c
- .\compile.bat vid		// compila solo video_framegen.c

###########################################################

Infine, gli eseguibili stanno nella cartella bin.
Affinché i programmi funzionino devi lanciarli dalla
root ("block-matching-motion-estimation") includendo
il bin nel percorso, quindi per esempio:

.\bin\image_framegen.exe	// al costo di un tab...

altrimenti non trova la cartella frames

## Implementazione naive con il linguaggio C

TODO: Descrivere le scelte algoritmiche alla base delle
implementazioni di block matching e backward warping,
motivando in particolare la scelta della ricerca esaustiva
(Full Search) e del backward warping.

### Dataset di partenza

Per gran parte dei test sono stati utilizzati tre frame
consecutivi a colori, con risoluzione 1920x1080.

Il frame 0 e il frame 2 costituiscono gli input
dell'algoritmo, mentre il frame 1 viene utilizzato come
ground truth per valutare la qualità del frame interpolato.

Il block matching viene effettuato sulle corrispondenti
immagini in scala di grigi.

TODO: Inserire i frame 0 e 2 della sequenza della pallina
da tennis.

### Risultati

TODO: Riportare i tempi di esecuzione della versione
sequenziale, utilizzati come baseline per il calcolo dello
speedup delle successive implementazioni CUDA.

Riportare inoltre il confronto tra il frame interpolato
e la ground truth (frame 1), accompagnato dal valore di PSNR.

## Implementazione naive con CUDA C

La prima implementazione parallela dell'algoritmo è
contenuta nel file:

`src/image_version/parallel_img_framegen_v0.cu`

### Block Matching

Per la prima implementazione CUDA dell'algoritmo di block
matching si è optato per un mapping thread-macroblocco,
in quanto rappresenta la decomposizione più intuitiva
del problema: elaborare i macroblocchi parallelamente
anziché sequenzialmente.

Il codice della versione sequenziale è stato quindi
adattato assegnando a ciascun thread CUDA la ricerca
esaustiva del vettore di movimento associato al rispettivo
macroblocco.

La logica di tie-breaking della versione sequenziale
è stata mantenuta per garantire la confrontabilità dei
risultati tra CPU e GPU.

### Warping

TODO

### Risultati e confronto con la baseline sequenziale

#### Block Matching

Il profiling è stato effettuato mediante NVIDIA Nsight
Compute su Google Colab, utilizzando una GPU NVIDIA Tesla T4
(architettura Turing).

Il comando utilizzato è il seguente:

```bash
ncu --set full \
    --kernel-name regex:block_matching_gpu \
    --launch-count 1 \
    -o reports/v0_bm_full \
    ./bin/parallel_img_framegen_v0
```

Dall'analisi del report sono emersi alcuni aspetti
che evidenziano i limiti della prima implementazione.

**Utilizzo delle risorse**

Il tempo di esecuzione del kernel è risultato pari a
circa 970 ms, con uno SM Throughput di circa il 19%
e un Memory Throughput di circa il 35%.

Entrambi i valori risultano lontani dai rispettivi picchi
teorici. Tali metriche non sono tuttavia sufficienti
per classificare il kernel come memory-bound, poiché
è necessario verificare anche se il parallelismo
esposto sia sufficiente a sfruttare adeguatamente
le risorse della GPU.

TODO: Aggiungere il confronto con la baseline sequenziale.

**Configurazione di lancio e parallelismo**

La configurazione iniziale prevede macroblocchi da 16x16
pixel e thread block bidimensionali da 16x16 thread.

Per immagini di risoluzione 1920x1080 si ottengono:

- 8160 macroblocchi;
- 256 thread per blocco CUDA;
- una griglia di 8x5 blocchi;
- 40 blocchi CUDA complessivi.

La NVIDIA Tesla T4 dispone di 40 SM e consente
la residenza di un massimo di 32 warp per SM.

Considerando che ciascun blocco CUDA contiene 8 warp
e che vengono lanciati soltanto 40 blocchi, la quantità
di parallelismo disponibile non consente di sfruttare
pienamente la capacità di residenza dei warp della GPU.

Tale limitazione è evidenziata dalla metrica
Waves per SM, pari a 0.25

Queste osservazioni motivano la sperimentazione di diverse
dimensioni dei blocchi CUDA e, successivamente, l'adozione
di una decomposizione del problema a granularità più fine.

#### Warping

TODO: Riportare e discutere i risultati ottenuti mediante
il profiling del kernel di warping.

## Prime ottimizzazioni

In questa sezione vengono discusse le ottimizzazioni
introdotte a partire dall'implementazione naive,
contenute nel file:

`src/image_version/parallel_img_framegen_v1.cu`

TODO
### Block Matching

### Warping