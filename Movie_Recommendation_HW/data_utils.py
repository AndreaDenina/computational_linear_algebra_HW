"""
Questo modulo si occupa esclusivamente di preparare i dati in formato numerico efficiente e di calcolare i modelli di confronto semplici.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

def remap_ids(raw_users, raw_items):

    """ 
    In real datasets (like MovieLens), user and movie IDs can start at 1 or have gaps 
    (e.g., there are movies with IDs 1, 2, and 10, but not 3..9). 
    To use them as row and column coordinates of a Python matrix, 
    we need to rename them to consecutive integers from 0 to N-1.
    """

    raw_users = np.asarray(raw_users)
    raw_items = np.asarray(raw_items) 

    # extracts the sorted list of distinct user IDs (without duplicates).
    # Rebuilds the original array, replacing each ID with its position within unique_users.
    unique_users, user_idx = np.unique(raw_users, return_inverse=True) 
    # Same for movies
    unique_items, item_idx = np.unique(raw_items, return_inverse=True)

    user_idx = user_idx.astype(np.int64) # for compability with SciPy
    item_idx = item_idx.astype(np.int64)

    # Calculate the total number of distinct users (n_users) and distinct movies (n_items), 
    # which will be the number of rows and columns in the matrix, respectively.
    n_users = len(unique_users)
    n_items = len(unique_items)
    
    return user_idx, item_idx, n_users, n_items, unique_users, unique_items

def load_and_remap_ratings(filepath, cols=(0, 1, 2), sep=",", has_header=True):

    """
    Defines the function that loads the ratings.csv file. By default, 
    it reads the first 3 columns (cols=(0, 1, 2)), uses a comma as a separator (sep=","), 
    and expects the first row to contain the column names (has_header=True).
    """

    # Reads the CSV file via Pandas loading only the 3 required columns 
    # (ignoring the fourth timestamp column present in MovieLens).
    df = pd.read_csv(
        filepath, 
        sep=sep, 
        header=0 if has_header else None,
        usecols=list(cols)
    )

    # This if/else block reorders the DataFrame columns so that 
    # column 0 is always the user
    # column 1 is the movie
    # column 2 is the rating.
    if isinstance(cols[0], str):
        df = df[list(cols)]
    else:
        df = df.iloc[:, np.argsort(np.argsort(cols))]

    # Extracts three columns separately: 
    # raw users, 
    # raw movies, 
    # NumPy array of votes
    raw_users = df.iloc[:, 0]
    raw_movies = df.iloc[:, 1]
    ratings = df.iloc[:, 2].to_numpy(dtype=np.float64)

    # Call remap_ids to convert the raw IDs to contiguous indices 0, 1, 2, ... 
    # and return everything ready for use.
    user_idx, item_idx, n_users, n_items, unique_users, unique_items = remap_ids(
        raw_users=raw_users, raw_items=raw_movies
    )

    return user_idx, item_idx, ratings, n_users, n_items, unique_users, unique_items

def train_val_test_split(user_idx, item_idx, ratings, val_ratio=0.1, test_ratio=0.1, seed=42):
    """
    This function divides the individual evaluations (user, movie, vote) into three groups: 
    80% training, 10% validation (to choose the hyperparameters), and 10% test (for the final evaluation). 
    The seed=42 parameter ensures that the random split is always the same every time you run the code.
    """

    # Initialize the random generator (rng), count how many total ratings we have (n_ratings), 
    # and calculate the ratio of the training set (1.0 - 0.1 - 0.1 = 0.8).
    rng = np.random.default_rng(seed)
    n_ratings = len(ratings)
    train_ratio = 1.0 - val_ratio - test_ratio

    perm = rng.permutation(n_ratings) # Randomly shuffles all ratings from 0 to n_ratings - 1.

    # Cut this shuffled list into three slices: 
    # the first 80% go into train_idx, 
    # the next 10% into val_idx, 
    # and the last 10% into test_idx.
    train_end = int(n_ratings * train_ratio)
    val_end = train_end + int(n_ratings * val_ratio)

    train_idx = perm[:train_end]
    val_idx = perm[train_end:val_end]
    test_idx = perm[val_end:]

    # Check which users and which movies appear at least once in the initial training set.
    train_users = np.unique(user_idx[train_idx])
    train_items = np.unique(item_idx[train_idx])

    # We move any validation observations with never-before-seen users/objects into train
    # If by pure chance all the ratings of a rare movie ended up in the validation set 
    # and none in the training set, the model would know nothing about that movie during training 
    # (cold-start problem)
    val_mask = np.isin(user_idx[val_idx], train_users) & np.isin(item_idx[val_idx], train_items)
    train_idx = np.concatenate([train_idx, val_idx[~val_mask]])
    val_idx = val_idx[val_mask] # rimuovo i cold start dal validation set, così non. ho duplicati

    # It performs exactly the same check and move on the test set as well.
    test_mask = np.isin(user_idx[test_idx], train_users) & np.isin(item_idx[test_idx], train_items)
    train_idx = np.concatenate([train_idx, test_idx[~test_mask]])
    test_idx = test_idx[test_mask]

    # It uses the selected indexes to construct three tuples (users, movies, ratings) and returns them.
    train_data = (user_idx[train_idx], item_idx[train_idx], ratings[train_idx])
    val_data = (user_idx[val_idx], item_idx[val_idx], ratings[val_idx])
    test_data = (user_idx[test_idx], item_idx[test_idx], ratings[test_idx])

    return train_data, val_data, test_data

def build_sparse_matrices(train_data, n_users, n_items):

    train_u, train_i, train_r = train_data
    R_csr = sp.csr_matrix((train_r, (train_u, train_i)))
    R_csc = R_csr.tocsc()

    return R_csr, R_csc