# Codice sorgente del progetto

Questa cartella contiene gli script principali per addestrare e utilizzare il classificatore di immagini cani vs gatti.

## modeltest.py

**Scopo**: Script principale per creare, addestrare e validare il modello di classificazione binaria (cane vs gatto) utilizzando **transfer learning** con ResNet18 pretrained.

### Cosa fa in sintesi:
- Carica il dataset da `pet/` (cartelle `Cat/` e `Dog/`)
- Applica data augmentation e normalizzazione
- Divide il dataset in train (80%), validation (10%), test (10%) con split casuale
- Usa **ResNet18** pretrained (solo il layer finale `fc` viene addestrato inizialmente)
- Addestra per **8 epoche** con:
  - Optimizer: Adam (solo parametri del classificatore)
  - Scheduler: StepLR (riduce lr ogni 4 epoche)
  - Loss: CrossEntropy
  - Batch size: 32
  - Input size: 224×224
- Salva il modello con la migliore accuracy di validation in `best_model_cats_dogs.pth`
- Alla fine esegue valutazione sul test set

### Risultati tipici ottenuti:
- Train acc finale: ~97.5%
- Migliore val acc: ~97.6%
- Test acc: **~97.96%**
- Tempo di training su CPU Intel i5-6200U: ~3.5–4.5 ore totali

## predict.py
**Scopo**: Script per fare inference (predizione) su immagini nuove, caricando il modello salvato.
### Cosa fa in sintesi:

- Carica il modello migliore (best_model_cats_dogs.pth)
- Prepara le stesse trasformazioni usate nel test set (resize 224×224 + normalizzazione ImageNet)
- Accetta il percorso di un'immagine come argomento da riga di comando
- Esegue la predizione con softmax per ottenere probabilità
- Stampa:
- Classe predetta (GATTO o CANE)
- Confidenza in %
- Probabilità dettagliate per entrambe le classi


