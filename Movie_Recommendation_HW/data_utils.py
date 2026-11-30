"""
Questo modulo si occupa esclusivamente di preparare i dati in formato numerico efficiente e di calcolare i modelli di confronto semplici.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

def remap_ids(raw_users, raw_items):

    raw_users = np.asarray(raw_users)
    raw_items = np.asarray(raw_items)

    unique_users, user_idx = np.unique(raw_users, return_inverse=True)
    unique_items, item_idx = np.unique(raw_items, return_inverse=True)

    user_idx = user_idx.astype(np.int64)
    item_idx = item_idx.astype(np.int64)
    n_users = len(unique_users)
    n_items = len(unique_items)
    
    return user_idx, item_idx, n_users, n_items, unique_users, unique_items

def load_and_remap_ratings(filepath, cols=(0, 1, 2), sep=",", has_header=True):

    df = pd.read_csv(
        filepath, 
        sep=sep, 
        header=0 if has_header else None,
        usecols=list(cols)
    )

    if isinstance(cols[0], str):
        df = df[list(cols)]
    else:
        df = df.iloc[:, np.argsort(np.argsort(cols))]

    raw_users = df.iloc[:, 0]
    raw_movies = df.iloc[:, 1]
    ratings = df.iloc[:, 2].to_numpy(dtype=np.float64)

    user_idx, item_idx, n_users, n_items, unique_users, unique_items = remap_ids(
        raw_users=raw_users, raw_items=raw_movies
    )

    return user_idx, item_idx, ratings, n_users, n_items, unique_users, unique_items

# Output: tabella o array con gli indici rimappati (u, i, r_{ui}), le dim (m,n)
# e i dizionari di mappatura inversa che serviranno alla fine per risalire
# ai titoli dei film in movies.csv
# user_idx e movie_idx = coordinate dei voti
# n_users e n_items = dimensioni delle strutture dati
# unique_users, unique_items = valori "reali" e non id


# Funzione 2: Suddivisione Train/Validation/Test (train_val_test_split)

def train_val_test_split(user_idx, item_idx, ratings, val_ratio=0.1, test_ratio=0.1, seed=42):
    """
    Divide le osservazioni (user, item, rating) in training, validation e test set
    assicurando che tutti gli utenti e gli oggetti in validation e test siano
    presenti anche nel training set (evitando cold start).
    """
    rng = np.random.default_rng(seed)
    n_ratings = len(ratings)
    train_ratio = 1.0 - val_ratio - test_ratio

    perm = rng.permutation(n_ratings)

    train_end = int(n_ratings * train_ratio)
    val_end = train_end + int(n_ratings * val_ratio)

    train_idx = perm[:train_end]
    val_idx = perm[train_end:val_end]
    test_idx = perm[val_end:]

    # 3. Identifichiamo utenti e oggetti già presenti nel training set iniziale
    train_users = np.unique(user_idx[train_idx])
    train_items = np.unique(item_idx[train_idx])

    # 4. Spostiamo in train eventuali osservazioni di validation con utenti/oggetti mai visti
    val_mask = np.isin(user_idx[val_idx], train_users) & np.isin(item_idx[val_idx], train_items)
    train_idx = np.concatenate([train_idx, val_idx[~val_mask]])
    val_idx = val_idx[val_mask] # rimuovo i cold start dal validation set, così non. ho duplicati

    # 5. Facciamo lo stesso controllo sul test set
    test_mask = np.isin(user_idx[test_idx], train_users) & np.isin(item_idx[test_idx], train_items)
    train_idx = np.concatenate([train_idx, test_idx[~test_mask]])
    test_idx = test_idx[test_mask]

    # 6. Estraiamo le triple (user_idx, item_idx, ratings) per i tre insiemi
    train_data = (user_idx[train_idx], item_idx[train_idx], ratings[train_idx])
    val_data = (user_idx[val_idx], item_idx[val_idx], ratings[val_idx])
    test_data = (user_idx[test_idx], item_idx[test_idx], ratings[test_idx])

    return train_data, val_data, test_data


# Input: le interazioni rimappate, le percentuali di split (es. 80% / 10% / 10%) 
# e un seed fisso per la riproducibilità
# Cosa deve fare: mescolare casualmente le osservazioni e dividerle nei tre insiemi. 
# Controlla esplicitamente se alcuni utenti o film del validation/test set 
# non compaiono mai nel training set (cold-start).
# Output: i tre array train_data, val_data, test_data

# Funzione 3: Costruzione delle matrici sparse (build_sparse_matrices)

def build_sparse_matrices(train_data, n_users, n_items):

    train_u, train_i, train_r = train_data
    R_csr = sp.csr_matrix((train_r, (train_u, train_i)))
    R_csc = R_csr.tocsc()

    return R_csr, R_csc

# Input: train_data e le dimensioni (m, n)
# Cosa deve fare: costruire la matrice dei rating osservati in formato CSR (scipy.sparse.csr_matrix) per accedere velocemente 
# alle righe (utenti) e convertirla in formato CSC (.tocsc()) per accedere velocemente alle colonne (film).
# Output: la coppia (R_train_csr, R_train_csc)



