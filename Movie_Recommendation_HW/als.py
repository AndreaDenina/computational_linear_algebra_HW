"""
Questo è il cuore algoritmico del progetto. Tienilo completamente indipendente da MovieLens 
(deve accettare solo matrici sparse R_csr, R_csc e iperparametri), 
così potrai testarlo subito sul toy problem sintetico.
"""

# Funzione 1: Inizializzazione (inizialize_factors)
# Input: m, n, f e seed
# Cosa deve fare: generare le matrici U (mxf) e V (nxf) con numeri casuali piccoli 
# (es. distribuzione normale con media $0$ e deviazione standard $0.01$). Mai inizializzare a zero.
def initialize_factors(n_users, n_items, rank, seed=42):
    return 0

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
    return 0

# Funzione 3: Aggiornamento dei film (update_items)
    # Input: R_csc, U, V e lambda
    # Cosa deve fare: esattamente la stessa logica simmetrica di update_users, 
    # ma scorrendo i in {0,..., n-1\} sugli array interni di R_csc (indptr, indices, data) 
    # per aggiornare ogni vettore q_i usando U_{K(i)}$

def update_item_factors(R_train_csc, U, reg):
    return 0

# Funzione 4: Calcolo dell funzione obiettivo (compute_objective)

# Input: R_csr, U, V e lambda
# Cosa deve fare: calcolare la somma degli errori quadratici sulle sole voci osservate più il termine di regolarizzazione 
# di Tikhonov. Ti serve per verificare che la loss scenda in modo monotono a ogni iterazione.

def compute_objective(R_train_csr, U, V, reg):
    return 0

# Funzione 6: Predizione (predict_ratings)
# Input: U, V, gli array di indici (u_idx, i_idx) e la media globale mu di ripiego
# Cosa deve fare: calcolare il prodotto scalare riga per riga tra U[u_idx] e V[{i_idx]. 
# Se per qualche coppia il vettore p_u o q_i è nullo (cold-start), sostituire la predizione con mu.

def train_als(R_train_csr, R_train_csc, train_data, val_data, rank=10, reg=0.1, n_iters=15, seed=42):
    return 0

def tune_als(R_train_csr, R_train_csc, train_data, val_data, ranks, regs, n_iters=15, seed=42):
    return 0

