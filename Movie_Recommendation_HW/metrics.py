"""
This file is used to evaluate the quality of the built models (Milestone M5 and M6). 
It transforms the latent factor matrices U (users) and V (films) into comparable numbers on two different fronts:
1. Rating prediction accuracy (how close are we to the exact user rating).
2. Quality of Top-N recommendations and popularity bias analysis 
   (how useful are the first N movies suggested to each user 
   and whether the algorithm tends to always recommend the same blockbusters).
"""

import numpy as np

def predict_ratings(U, V, users, items):
    """
    Given a list of pairs (users[k], items[k]), 
    compute the rating estimate as the dot product of the 
    latent vector of user u and that of movie i.
    """
    return np.sum(U[users] * V[items], axis=1)

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred)**2)))


def generate_top_n(U, V, R_train_csr, N=10):
    """
    Builds a ranking of the top N movies for each user
    For each user u, compute the matrix product of his latent vector U[u] (along rank) 
    and the transpose of V (rank x n_items). The resulting scores is a 1D vector 
    with the predicted scores for all films in the entire catalog.
    A recommender system should suggest movies the user hasn't yet seen (those in the test set), 
    not movies they've already rated in the training set.
    Using CSR pointers (indptr[u] : indptr[u+1]), it extracts the seen_items indices of movies u 
    has already rated in the training set and sets their scores to -np.inf, 
    so they can never rank in the top N.
    """
    m = U.shape[0]
    top_n_matrix = np.zeros((m, N), dtype=np.int64)

    for u in range(m):
        scores = U[u] @ V.T
        seen_items = R_train_csr.indices[R_train_csr.indptr[u] : R_train_csr.indptr[u+1]]
        scores[seen_items] = -np.inf    

        # Returns movie indexes sorted from lowest to highest (ascending order).
        #[::-1]: Reverses the order (highest to lowest).
        #[:N]: Takes only the first N indexes and saves them in row u of top_n_matrix.
        top_items = np.argsort(scores)[::-1][:N]
        top_n_matrix[u] = top_items

    return top_n_matrix


def evaluate_top_n(top_n_matrix, test_data, threshold=4.0):
    """
    Precision@N and Recall@N measurement
    Unpack the test set into three parallel arrays: users (test_u), movies (test_i), and real ratings (test_r).
    threshold=4.0 defines what we consider a "good recommendation": a movie in the test set is relevant 
    to the user only if the user has given it a rating >= 4.0.

    • Builds a user_relevant dictionary where each key u is a user 
      and the associated value is the set of movies in the test set 
      for which that user has rated at least 4.0.
    • Users who do not have even one movie in the test set with a 
      rating of >= 4.0 do not enter the dictionary and are ignored 
      (otherwise, the recall would result in division by zero).
    """

    test_u, test_i, test_r = test_data

    user_relevant = {}
    for u, i, r in zip(test_u, test_i, test_r):
        if r >= threshold:
            user_relevant.setdefault(u, set()).add(i)

    N = top_n_matrix.shape[1]
    precisions = []
    recalls = []

    """
    For each evaluable user u:
    • rec_items = set(top_n_matrix[u]): Takes the N movies recommended by the model.
    • hits = len(rec_items & rel_items): Calculates the set intersection (&), 
      i.e., how many of the N movies the user actually liked (>= 4.0) in the test set.
    • hits / N (Precision@N): Fraction of the recommendations given that proved to be accurate 
      (e.g., out of 10 recommended movies, 2 were relevant --> 0.20).
    • hits / len(rel_items) (Recall@N): Fraction of the user's relevant movies 
      in the test set that the model was able to find 
      (e.g., the user had 4 relevant movies in the test set and we guessed 2 of them right --> 0.50).
    """
    for u, rel_items in user_relevant.items():
        rec_items = set(top_n_matrix[u])
        hits = len(rec_items & rel_items)
        precisions.append(hits/N)
        recalls.append(hits/len(rel_items))

    # Compute the average of Precision@N and Recall@N over all assessable users and returns them.
    mean_prec = float(np.mean(precisions)) if precisions else 0.0
    mean_rec = float(np.mean(recalls)) if recalls else 0.0

    return mean_prec, mean_rec

def compute_popularity_bias(R_train_csr, top_n_matrix):
    """
    Check whether the algorithm makes balanced recommendations across the entire catalog 
    or whether it concentrates all its recommendations on the same few very popular films 
    (popularity bias).
    """
    n_items = R_train_csr.shape[1]

    # Count for each column (axis = 0) how many votes each film received in the training set. 
    # This is a measure of the film's actual popularity in the data.
    item_popularity = R_train_csr.getnnz(axis=0)

    # Counts how many times each movie index 0, 1, ..., n_items - 1 appears in that array (.ravel())
    # (i.e., how many users each movie has been recommended to). 
    # minlength=n_items ensures that the array has exactly n_items length 
    # even if the latest movies have never been recommended (0 times).
    rec_counts = np.bincount(top_n_matrix.ravel(), minlength=n_items)

    return item_popularity, rec_counts