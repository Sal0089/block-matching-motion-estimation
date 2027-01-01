# Block Matching Motion Estimation and Backward Warping

In questo documento viene descritto il percorso di sviluppo del progetto, partendo dall'implementazione sequenziale e discutendo le decisioni progettuali e le ottimizzazioni introdotte nelle successive implementazioni CUDA sulla base dei risultati ottenuti attraverso il profiling.

Sono presenti due versioni del programma:
* **image**: è la versione su cui ci si è incentrati per lo sviluppo e le ottimizzazioni incrementali del programma CUDA. Va considerata come l'oggetto di interesse principale di questo progetto.
* **video**: realizzata per capire come la versione per immagini, (con il massimo delle ottimizzazioni), si comportasse qualora venisse estesa al caso d'uso dell'interpolazione di frame nel contesto video.  

## Indice

- [Come compilare](#come-compilare)
- [Implementazione naive con il linguaggio C](#implementazione-naive-con-il-linguaggio-c)
- [Implementazione naive con CUDA C](#implementazione-naive-con-cuda-c)
- [Prime ottimizzazioni](#prime-ottimizzazioni)

## TODO - Come compilare
Per far funzionare video_framegen occorre installare un pacchetto esterno:

	winget install -e --id Gyan.FFmpeg


Il file compile.bat serve a compilare tutto in
maniera automatica (file batchscript per l'uso in windows) nello specifico:
- .\compile.bat 		// compila tutto
- .\compile.bat algo 	// compila solo la "nostra
		 				// libreria" nella cartella
		  				// algorithms
- .\compile.bat img		// compila solo image_framegen.c
- .\compile.bat vid		// compila solo video_framegen.c

###########################################################

Infine, gli eseguibili sono contenuti nella cartella "bin".
Affinché i programmi funzionino occorre lanciarli dalla
root ("block-matching-motion-estimation") includendo
il bin nel percorso, in modo da permettere all'eseguibile di vedere la cartella frames, quindi per esempio:

.\bin\image_framegen.exe

## Implementazione naive con il linguaggio C

TODO: Descrivere le scelte algoritmiche alla base delle implementazioni di block matching e backward warping,
motivando in particolare la scelta della ricerca esaustiva (Full Search) e del backward warping.


... la scelta del Backward Warping si deve alla facilità nell'implementazione e all'affidabilità rispetto alla sua controparte il Forward Warping. Nella variante Backward si itera sui pixel dell'immagine in output, riempiendola man mano con i dati ottenuti (interpolando quando necessario) dai pixel delle immagini al tempo t=0 (dove quella in output corrisponde al tempo t=1). Una volta ottenuto l'array di vettori di moto, prodotto della funzione di Block Matching, viene applicato ad ogni pixel dell'immagine-guida il vettore corrispondente e si ottiene così la nuova posizione, a questo punto luminanza e colori (3 canali RGB) vengono reintegrati e assegnati a questo nuovo pixel. Nella variante Forward il calcolo viene effettuato a partire dall'immagine guida, da qui si applica il campo di vettori di moto e si prova a scrivere il risultato nel pixel di destinazione dell'immagine di output. Qui sorgono due potenziali problemi:
1) dato che più vettori possono puntare allo stesso pixel nell'immagine di output (si pensi ad un libro che si chiude, in tal caso i pixel di due pagine convergono sulla stessa posizione) possono verificarsi situazione di contesa o di corsa tra thread;
2) oltre a convergere però degli oggetti in una sequenza di immagini possono anche divergere, questo crea dei buchi, nessuno dei vettori calcolati punta nella regione in cui si è verificata la divergenza e quindi non viene riempita.
I due problemi hanno radice comune, ovvero thread che provano a scrivere "ciecamente" su una tela vuota, il Backward Warping risolve questo problema spostando il punto di vista/elaborazione, infatti in questo caso è la tela vuota che tira a sé i pixel sapendo che ogni regione della sua tela va riempita. Nella nostra implementazione si è applicato un Backward Warping bidirezionale simmetrico: normalmente si può calcolare un campo di vettori di moto arbitrariamente o analizzando solo frame passati, noi abbiamo scelto di calcolarlo a partire da un frame iniziale e uno finale per poi dimezzare l'intensità di tutti i vettori per ottenere un'immagine di transizione tra le due immagini-guida. È bidirezionale perché si usano contributi pesati da entrambi i frame (frame 0 e frame 2) e ne si fa una media, è simmetrico poiché un unico vettore è applicato con stessa intensità ma verso opposto ad entrambi i frame.

### Dataset di partenza

Per gran parte dei test sono stati utilizzati tre frame consecutivi a colori, con risoluzione 1920x1080.

Il frame 0 e il frame 2 costituiscono gli input dell'algoritmo, mentre il frame 1 viene utilizzato come ground truth per valutare la qualità del frame interpolato.

Il block matching viene effettuato sulle corrispondenti immagini in scala di grigi.

TODO: Inserire i frame 0 e 2 della sequenza della pallina da tennis.

### Risultati

TODO: Riportare i tempi di esecuzione della versione sequenziale, utilizzati come baseline per il calcolo dello speedup delle successive implementazioni CUDA.

Riportare inoltre il confronto tra il frame interpolato e la ground truth (frame 1), accompagnato dal valore di PSNR.

## Implementazione naive con CUDA C: `parallel_img_framegen_v0.cu`

### Block Matching

#### Decomposizione del problema e mapping

Per la prima implementazione CUDA dell'algoritmo di block matching si è optato per un mapping **thread-macroblocco**, in quanto rappresenta la decomposizione più intuitiva del problema: elaborare i macroblocchi parallelamente anziché sequenzialmente.

Considerando i parametri scelti per la versione sequenziale:

- Dimensione dei macroblocchi: `DIM_MACRO_BLOCK = 16`
- Raggio della finestra di ricerca: `DIM_SEARCH_WINDOW = 63`
- Risoluzione delle immagini: 1920x1080

Ogni thread è responsabile del calcolo di `(2 * DIM_SEARCH_WINDOW + 1)^2 = 16129` SAD.

Il numero di unità di lavoro indipendenti corrisponde al numero di macroblocchi, pari a **8160**, disposti in una matrice 120x68.

La griglia CUDA bidimensionale viene quindi dimensionata sulla matrice dei macroblocchi, prevedendo un controllo sugli eventuali thread eccedenti.

#### Dimensionamento dei blocchi CUDA

Inizialmente si è adottata una configurazione 16x16, corrispondente a 256 thread per blocco. Dal profiling è emerso che tale configurazione, generando soltanto 40 blocchi CUDA e presentando un valore di `Waves per SM` pari a 0.25, non consentiva di sfruttare adeguatamente le risorse della GPU.

Si è quindi deciso di sperimentare diverse configurazioni, anche con blocchi di dimensioni inferiori, così da aumentare il numero di thread block distribuibili sugli SM.

| Configurazione | Thread per blocco | Grid size | Blocchi CUDA | Theoretical Occupancy |
| :---: | ---: | :---: | ---: | ---: |
| 16x16 | 256 | 8x5 | 40 | 100% |
| 8x4 | 32 | 15x17 | 255 | 50% |

La configurazione che ha restituito i migliori risultati nei test di tuning approfonditi è quella con blocchi **8x4**.

Nonostante presenti un'occupancy teorica inferiore, consente di ottenere tempi di esecuzione inferiori. Inoltre, si adatta esattamente alle dimensioni della matrice dei macroblocchi, evitando il lancio di thread eccedenti.

Si è pertanto scelto di utilizzare tale configurazione come riferimento per il successivo profiling.

#### Adattamento del codice sequenziale

Il codice della versione sequenziale è stato adattato assegnando a ciascun thread CUDA la ricerca esaustiva del vettore di movimento associato al rispettivo macroblocco.

La logica di tie-breaking è stata mantenuta invariata per garantire la confrontabilità dei risultati tra CPU e GPU.

### Warping
V0:
    Dato il limitato margine di miglioramento previsto per questa funzione si è optato per un port diretto della versione CPU, ogni thread gestisce un pixel e i 3 canali colore associati ad esso.
V1: 
    I dati che sono disponibili già dal main vengono passati come argomento e non più calcolati all'interno del kernel, le variabili che non cambiano sono etichettate come costanti ("const"), gli indirizzi e i pesi sono spostati fuori dal loop for per evitare di doverli ricalcolare ad ogni iterazione.

### Risultati e confronto con la baseline sequenziale

#### Block Matching

Il profiling è stato effettuato mediante NVIDIA Nsight Compute su Google Colab, utilizzando una GPU NVIDIA Tesla T4 (architettura Turing).

Il comando utilizzato è il seguente:

```bash
ncu --set full \
    --kernel-name regex:block_matching_gpu \
    --launch-count 1 \
    -o reports/v0_bm_full \
    ./bin/parallel_img_framegen_v0 <dim_bm_block_x> <dim_bm_block_y> <dim_warp_block_x> <dim_warp_block_y>
```

Sono stati effettuati test dapprima con configurazione 16x16 e in seguito con configurazione 8x4.

**16x16: utilizzo delle risorse**

Il tempo di esecuzione del kernel è risultato pari a circa 970 ms, con uno SM Throughput di circa il 19% e un Memory Throughput di circa il 35%.

Entrambi i valori risultano lontani dai rispettivi picchi teorici. Tali metriche non sono tuttavia sufficienti per classificare il kernel come memory-bound, poiché è necessario verificare anche se il parallelismo esposto sia sufficiente a sfruttare adeguatamente le risorse della GPU.

TODO: Aggiungere il confronto con la baseline sequenziale.

**16x16: configurazione di lancio e parallelismo**

La configurazione iniziale prevede macroblocchi da 16x16 pixel e thread block bidimensionali da 16x16 thread.

Per immagini di risoluzione 1920x1080 si ottengono:

- 8160 macroblocchi;
- 256 thread per blocco CUDA;
- una griglia di 8x5 blocchi;
- 40 blocchi CUDA complessivi.

La NVIDIA Tesla T4 dispone di 40 SM e consente la residenza di un massimo di 32 warp per SM.

Considerando che ciascun blocco CUDA contiene 8 warp e che vengono lanciati soltanto 40 blocchi, la quantità di parallelismo disponibile non consente di sfruttare pienamente la capacità di residenza dei warp della GPU.

Tale limitazione è evidenziata dalla metrica Waves per SM, pari a 0.25

Queste osservazioni motivano la sperimentazione di diverse dimensioni dei blocchi CUDA e, successivamente, l'adozione di una decomposizione del problema a granularità più fine.

**8x4: utilizzo delle risorse**

**8x4: configurazione di lancio e parallelismo**
La configurazione iniziale prevede macroblocchi da 16x16 pixel e thread block bidimensionali da 8x4 thread.

Per immagini di risoluzione 1920x1080 si ottengono:

- 8160 macroblocchi;
- 32 thread per blocco CUDA;
- una griglia di x blocchi;
- 255 blocchi CUDA complessivi.

La NVIDIA Tesla T4 dispone di 40 SM e consente la residenza di un massimo di 32 warp per SM.

Considerando che ciascun blocco CUDA contiene 1 warp e che vengono lanciati 255 blocchi, rispetto al caso precedente ... .

La metrica Waves per SM è pari a 0.40 e ... 

Queste osservazioni ...

#### Warping

TODO: Riportare e discutere i risultati ottenuti mediante
il profiling del kernel di warping.

## Prime ottimizzazioni

In questa sezione vengono discusse le ottimizzazioni introdotte a partire dall'implementazione naive, contenute nel file:

`src/image_version/parallel_img_framegen_v1.cu`

TODO
### Block Matching

### Warping