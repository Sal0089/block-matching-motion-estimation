# BLOCK MATCHING ESTIMATION AND BACKWARD WARPING

## INDICE
* [**Implementazione naive con il linguaggio C**](#implementazione-naive-con-il-linguaggio-c)
* [**Implementazione naive con CUDA C**](#implementazione-naive-con-cuda-c)

## Implementazione naive con il linguaggio C

### Risultati 

## Implementazione naive con CUDA C

### Risultati e confronto con la baseline sequenziale


## MESSAGGIO DA PARTE DI DAVIDE
Ciao Sasà, 
originariamente avevo pensato al progetto per lavorare su
video (che non sono altro che una sequenza di immagini),
dato che sono pienamente riusabili le funzioni di block
matching e interpolazione varie le ho spostate in una
cartella a parte, ho fatto un po' di pulizia.
Per far funzionare video_framegen se vuoi vederlo in
azione devi installare un pacchetto

	winget install -e --id Gyan.FFmpeg

###########################################################

Ho rinominato
naive.c -> image_framegen.c
È utile per visualizzare un singolo esempio,
video_framegen.c prende un video 30fps e lo rende 60fps,
ho usato un programma di editing video per cappare un video
scaricato in 480p 30fps (per risparmiare spazio).

###########################################################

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

###########################################################

Questo è quanto(um AI).
-D.