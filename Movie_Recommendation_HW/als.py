"""
Questo è il cuore algoritmico del progetto. Tienilo completamente indipendente da MovieLens 
(deve accettare solo matrici sparse R_csr, R_csc e iperparametri), 
così potrai testarlo subito sul toy problem sintetico.
"""
import numpy as np
from data_utils import predict_ratings
from metrics import rmse
import time

# Funzione 1: Inizializzazione (inizialize_factors)
# Input: m, n, f e seed
# Cosa deve fare: generare le matrici U (mxf) e V (nxf) con numeri casuali piccoli 
# (es. distribuzione normale con media $0$ e deviazione standard $0.01$). Mai inizializzare a zero.
def initialize_factors(n_users, n_items, rank, seed=42):
    rng = np.random.default_rng(seed)
    U = 0.1 * rng.standard_normal((n_users, rank))
    V = 0.1 * rng.standard_normal((n_items, rank))
    return U, V

# Funzione 2: Aggiornamento degli utenti (update_users)
# Input: R_csr, U, V, e lambda
# Cosa deve fare: iterare su ogni utente u in {0,...,m-1}:

    #invece di fare slicing ripetuto della matrice sparsa dentro il ciclo for, 
    # accedi direttamente ai tre array interni del formato CSR (R_csr.indptr, R_csr.indices, R_csr.data): 
    # per l'utente $u$, gli indici dei film votati $\kappa(u)$ e i voti $r_u$ si trovano esattamente nella fetta 
    # compresa tra indptr[u] e indptr[u+1]

    # Se K(u) è vuoto (utente senza voti nel training), imposta la riga p_u a zero.
    # Altrimenti estrai la sottomatrice V_{K(u)}, costruisci la matrice simmetrica A_u = V_{K(u)}^T V_{K(u)} + lambda I_f
    # e il termine noto b_u = V_{K(u)}^T r_u$, e risolvi il sistema lineare A_u p_u = b_u con un risolutore diretto 
    # (scipy.linalg.solve o np.linalg.solve), senza calcolare l'inversa.

def update_user_factors(R_train_csr, V, reg):
    m = R_train_csr.shape[0]
    rank = V.shape[1]

    U = np.zeros((m, rank), dtype=np.float64)
    reg_eye = reg * np.eye(rank)

    for u in range(m):
        start, end = R_train_csr.indptr[u], R_train_csr.indptr[u+1]
        if start == end: 
            U[u] = 0
        else:
            items = R_train_csr.indices[start:end]
            ratings = R_train_csr.data[start:end]
            V_u = V[items]
            A = V_u.T @ V_u + reg_eye
            b = V_u.T @ ratings
            U[u] = np.linalg.solve(A, b)

    return U


# Funzione 3: Aggiornamento dei film (update_items)
    # Input: R_csc, U, V e lambda
    # Cosa deve fare: esattamente la stessa logica simmetrica di update_users, 
    # ma scorrendo i in {0,..., n-1\} sugli array interni di R_csc (indptr, indices, data) 
    # per aggiornare ogni vettore q_i usando U_{K(i)}$

def update_item_factors(R_train_csc, U, reg):
    n = R_train_csc.shape[1]
    rank = U.shape[1]
    
    V = np.zeros((n, rank), dtype=np.float64)
    reg_eye = reg * np.eye(rank)
    
    for i in range(n):
        start, end = R_train_csc.indptr[i], R_train_csc.indptr[i+1]
        if start == end: 
            V[i] = 0
        else:
            users = R_train_csc.indices[start:end]
            ratings = R_train_csc.data[start:end]
            U_i = U[users]
            A = U_i.T @ U_i + reg_eye
            b = U_i.T @ ratings
            V[i] = np.linalg.solve(A, b)
    
    return V

# Funzione 4: Calcolo dell funzione obiettivo (compute_objective)

# Input: R_csr, U, V e lambda
# Cosa deve fare: calcolare la somma degli errori quadratici sulle sole voci osservate più il termine di regolarizzazione 
# di Tikhonov. Ti serve per verificare che la loss scenda in modo monotono a ogni iterazione.

def compute_objective(train_data, U, V, reg):
    train_u, train_i, train_r = train_data
    preds = predict_ratings(U, V, train_u, train_i)
    sq_err = np.sum((train_r - preds) ** 2)
    reg_term = reg * (np.sum(U ** 2) + np.sum(V ** 2))

    return float(sq_err + reg_term)

# Funzione 6: Predizione (predict_ratings)
# Input: U, V, gli array di indici (u_idx, i_idx) e la media globale mu di ripiego
# Cosa deve fare: calcolare il prodotto scalare riga per riga tra U[u_idx] e V[{i_idx]. 
# Se per qualche coppia il vettore p_u o q_i è nullo (cold-start), sostituire la predizione con mu.

def train_als(R_train_csr, R_train_csc, train_data, val_data, rank=10, reg=0.1, n_iters=15, seed=42):
    train_u, train_i, train_r = train_data
    val_u, val_i, val_r = val_data
    m, n = R_train_csr.shape
    U, V = initialize_factors(m, n, rank, seed=seed)

    history = {
        "objective": [],
        "train_rmse": [],
        "val_rmse": [],
        "iter_time": []
    }

    for _ in range(n_iters):

        t0 = time.perf_counter()
        U = update_user_factors(R_train_csr, V, reg)
        V = update_item_factors(R_train_csc, U, reg)
        elapsed = time.perf_counter() - t0

        obj = compute_objective(train_data, U, V, reg)
        train_rmse = rmse(train_r, predict_ratings(U, V, train_u, train_i))
        val_rmse = rmse(val_r, predict_ratings(U, V, val_u, val_i))

        history["objective"].append(obj)
        history["train_rmse"].append(train_rmse)
        history["val_rmse"].append(val_rmse)
        history["iter_time"].append(elapsed)

    return U, V, history


def tune_als(R_train_csr, R_train_csc, train_data, val_data, ranks, regs, n_iters=15, seed=42):
    best_val_rmse = np.inf
    best_rank = None
    best_reg = None
    results = []

    for rank in ranks:
        for reg in regs:
            _, _, history = train_als(
                R_train_csr, R_train_csc, train_data, val_data,
                rank=rank, reg=reg, n_iters=n_iters, seed=seed
            )
            val_rmse = history["val_rmse"][-1]
            train_rmse = history["train_rmse"][-1]
            total_time = float(np.sum(history["iter_time"]))

            results.append({
                "rank": rank,
                "reg": reg,
                "train_rmse": train_rmse,
                "val_rmse": val_rmse,
                "total_time": total_time
            })

            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_rank = rank
                best_reg = reg

    return best_rank, best_reg, results



