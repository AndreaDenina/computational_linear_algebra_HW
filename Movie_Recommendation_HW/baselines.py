import numpy as np
import pandas as pd
#import scipy.sparse as sp
from scipy.sparse.linalg import svds


# Funzione 4: Baseline basata sulle medie (predict_mean_baselines)
def predict_mean_baselines(R_csr, eval_users, eval_items, mode="global"):
    """
    Predice i voti per le coppie (eval_users, eval_items) usando le medie
    calcolate esclusivamente sulla matrice sparsa di training R_csr.
    In caso di assenza di osservazioni per un utente o un film (conteggio == 0),
    ricade sulla media globale mu.
    """

    mu = float(R_csr.data.mean()) if R_csr.nnz > 0 else 0.0

    if mode == "global":
        return np.full(len(eval_users), mu, dtype=np.float64)
    
    elif mode == "user":
        # Somma dei voti e conteggio dei voti reali per ogni utente (lungo le righe)
        user_sums = np.asarray(R_csr.sum(axis=1)).ravel() #vattore colonna di totali, uno per ogni utente
        user_counts = R_csr.getnnz(axis=1) # conta quanti voti ogni utente ha fatto

        # Calcola la media dove user_counts > 0, altrimenti usa mu
        user_means = np.where(
            user_counts > 0, # almeno un voto nel training set
            user_sums / np.maximum(user_counts, 1), #per evitare la divisone per zero
            mu # se user_counts == 0, lo sostituisce con la media globale mu
        )
        return user_means[eval_users]  
    
    elif mode == "item": # uguale ma lavoro per colonne invece che per righe
        # Somma dei voti e conteggio dei voti reali per ogni film (lungo le colonne)
        item_sums = np.asarray(R_csr.sum(axis=0)).ravel()
        item_counts = R_csr.getnnz(axis=0)

        # Calcola la media dove item_counts > 0, altrimenti usa mu
        item_means = np.where(
            item_counts > 0,
            item_sums / np.maximum(item_counts, 1),
            mu
        )
        return item_means[eval_items]
    
    else:
        raise ValueError(f"Modalità '{mode}' non riconosciuta. Usa 'global', 'user' o 'item'.")

# Input: train_data, un insieme di valutazione (val_data o test_data) e (m, n)
# Cosa deve fare: calcolare esclusivamente sul training set (per evitaare evaluation leakage)
# la media globale mu, la media di ciascun utente r_bar_u e la media di ciascun film r_bar_i.
# Generare poi le predizioni per le coppie di valutazione usando mu come valore di ripiego 
# quando un utente o un film è cold_start
# Output: i tre vettori di predizioni (media globale, media latente, media film)

# Funzione 5: SVD troncata con zero-filling (predict_zero_filled_svd)
# Input: R_train_csr, il rango f e le coppie di valutazione
# Cosa deve fare: calcolare i primi $f$ valori e vettori singolari della matrice sparsa 
# (dove le celle mancanti valgono implicitamente zero, ad esempio tramite scipy.sparse.linalg.svds) 
# e ricostruire le predizioni sulle coppie richieste, per confrontare questo approccio ingenuo con l'ALS.

def predict_zero_filled_svd(R_csr, eval_users, eval_items, rank=10):

    U, s, Vt = svds(R_csr.astype(np.float64), k=rank)
    U_scaled = U * s   # forma: (n_users, rank)
    preds = np.sum(U_scaled[eval_users] * Vt.T[eval_items], axis=1)

    return preds