"""
Questo modulo traduce i fattori latenti $U$ e $V$ in misure di qualità confrontabili.
"""

import numpy as np

def predict_ratings(U, V, users, items):
    """
    Calcola i voti predetti (prodotto scalare u_u^T v_i) 
    per le coppie (users, items) date.
    """
    return np.sum(U[users] * V[items], axis=1)
#tornerà utile in als.py

# Funzione 1: Errore di predizione (rmse)
# Input: vettore dei voti reali y_true e vettore delle predizioni y_pred
# Output: rmse
def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred)**2)))

# Funzione 2: Generazione della matrice TOP-N

# Input: U, V, R_train_csr e N (es N=10)
# Cosa deve fare: creare una matrice intera di dimensione m x N. 
# Per ciascun utente u:
    # Calcolare il vettore di tutti i punteggi previsti sul catalogo
    # r_cap_u = p_u^T V^T (vettore n)
    # Impostare a -inf i punteggi in corrispondenza degli indici già visti da u 
    # nel training set (recuperabili da R_train_csr)
    # Trovare gli indici dei $N$ punteggi più alti in ordine decrescente 
    # (puoi usare np.argsort oppure np.argpartition seguito da ordinamento dei soli primi $N$ elementi, molto più veloce) 
    # e salvarli nella riga $u$ della matrice finale.

def generate_top_n(U, V, R_train_csr, N=10):
# zio pera
    m = U.shape[0]
    top_n_matrix = np.zeros((m, N), dtype=np.int64)

    for u in range(m):
        scores = U[u] @ V.T # vettore 1D lungo quanto tutti i film del catalogo
        # escludo film già visti dall'utente
        seen_items = R_train_csr.indices[R_train_csr.indptr[u] : R_train_csr.indptr[u+1]]
        scores[seen_items] = -np.inf    
        top_items = np.argsort(scores)[::-1][:N] # inverto e prendo i primi N
        top_n_matrix[u] = top_items

    return top_n_matrix

# Funzione 3: Valutazione sul ranking (evaluate_top_n)

# Input: la matrice Top-N (m x N), test_data e una soglia di rilvanza (es thresholc=4.0)
# Cosa deve fare: per ogni utente u, estrarre l'insieme dei film nel test_data a cui ha dato voto >= 4.0. 
# Ignorare gli utenti che non hanno alcun film rilevante nel test set. 
# Per gli altri, calcolare l'intersezione tra i $N$ film raccomandati e i film rilevanti:
# Output: la media di Precision@N e Recall@N su tutti gli elementi valutabili

def evaluate_top_n(top_n_matrix, test_data, threshold=4.0):

    test_u, test_i, test_r = test_data

    user_relevant = {}
    for u, i, r in zip(test_u, test_i, test_r):
        if r >= threshold:
            user_relevant.setdefault(u, set()).add(i)

    N = top_n_matrix.shape[1]
    precisions = []
    recalls = []

    for u, rel_items in user_relevant.items():
        rec_items = set(top_n_matrix[u])
        hits = len(rec_items & rel_items)
        precisions.append(hits/N)
        recalls.append(hits/len(rel_items))
    
    mean_prec = float(np.mean(precisions)) if precisions else 0.0
    mean_rec = float(np.mean(recalls)) if recalls else 0.0

    return mean_prec, mean_rec


# Funzione 4: Diagnostica sul Popularity Bias (compute_popularity_bias)

# Input: R_train_csr e la matrice TOP-N
# Cosa deve fare: contare quante volte ciascun film viene raccomandato nella matrice Top-N e 
# confrontarlo con il numero di voti ricevuti dal film nel training set, per rispondere alla Milestone M6

def compute_popularity_bias(R_train_csr, top_n_matrix):
    n_items = R_train_csr.shape[1]
    item_popularity = R_train_csr.getnnz(axis=0)
    rec_counts = np.bincount(top_n_matrix.ravel(), minlength=n_items)

    return item_popularity, rec_counts