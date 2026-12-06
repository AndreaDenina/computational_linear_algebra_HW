import numpy as np
import pandas as pd
#import scipy.sparse as sp
from scipy.sparse.linalg import svds


# Funzione 4: Baseline basata sulle medie (predict_mean_baselines)
def predict_mean_baselines(R_csr, eval_users, eval_items, mode="global"):
    """
    This function calculates the global mean mu, the mean of each user bar_r_u$, 
    or the mean of each movie bar_r_i exclusively on the training data (R_csr), 
    using mu as a fallback if a user or movie has no ratings.

    Input parameters:
    • R_csr: sparse matrix of training scores only (rows = users, columns = movies).
    • eval_users, eval_items: two parallel arrays containing the indices of the pairs (user, movie) 
      for which we want to predict the rating (for example, in the validation or test set).
    • mode: chooses which average to use ("global", "user", or "item").
    """

    # We calculate the global mean mu of all votes in the training set, ignoring empty values.
    mu = float(R_csr.data.mean()) if R_csr.nnz > 0 else 0.0

    if mode == "global":
        # Create a vector as long as the number of pairs to evaluate (len(eval_users)), 
        # filled entirely with the same mu value. 
        # This is the simplest possible baseline: it predicts the same average score for everyone.
        return np.full(len(eval_users), mu, dtype=np.float64)
    
    elif mode == "user":
        # Adds the votes along the rows (axis=1), obtaining the total sum of the votes cast by each user. 
        # .ravel() flattens the result into a 1D vector n_users long.
        user_sums = np.asarray(R_csr.sum(axis=1)).ravel()

        # count how many non-zero elements there are on each row, 
        # that is, how many movies each user voted for in the training set.
        user_counts = R_csr.getnnz(axis=1)

        # For users who have given at least one vote (user_counts > 0), 
        # calculate their personal average user_sums / user_counts.
        user_means = np.where(
            user_counts > 0,
            user_sums / np.maximum(user_counts, 1), # to avoid division by zero
            mu # For users with 0 votes in the training set (cold-start), insert the global mean mu as a fallback.
        )

        #extracts the average vote corresponding to each user present in eval_users.
        return user_means[eval_users]  
    
    elif mode == "item":
        # It does exactly the same thing as the "user" case, but works on columns (axis=0) 
        # instead of rows: it calculates the average of the votes received by each movie 
        # (with a fallback of mu if a movie has 0 votes) 
        # and returns the predictions for eval_items.

        item_sums = np.asarray(R_csr.sum(axis=0)).ravel()
        item_counts = R_csr.getnnz(axis=0)

        item_means = np.where(
            item_counts > 0,
            item_sums / np.maximum(item_counts, 1),
            mu
        )

        return item_means[eval_items] 
    
    else:
        raise ValueError(f"Modalità '{mode}' non riconosciuta. Usa 'global', 'user' o 'item'.")
    

def predict_zero_filled_svd(R_csr, eval_users, eval_items, rank=10):

    """
    This function serves as a negative comparison: 
    it applies classical SVD directly to the sparse matrix R_csr, 
    where all empty cells (unseen movies) 
    are implicitly treated as having a rating of 0.

    It receives the training matrix R_csr, the pairs to evaluate 
    (eval_users, eval_items) and the number of latent factors rank (f).
    """

    U, s, Vt = svds(R_csr.astype(np.float64), k=rank)
    # Multiply each column of U by the corresponding singular value in s 
    # (embedding the diagonal matrix Sigma inside U).
    U_scaled = U * s   # forma: (n_users, rank)
    preds = np.sum(U_scaled[eval_users] * Vt.T[eval_items], axis=1)

    """
    Compute the truncated SVD of rank k=rank of the matrix:
    • U has dimension (n_users, rank): it represents the users in the latent space.
    • s is a 1D vector of length rank containing the largest singular rank values sigma1 , ... , sigma_f$.
    • Vt (V^T) has dimension (rank, n_items): it represents the movies in the latent space.

    Fundamental memory optimization: Instead of reconstructing the entire dense matrix 
    (which would have millions of cells), it takes only the rows of the requested users 
    and the rows of the requested movies, multiplies them element by element (*), and adds along axis=1.
    In this way, it calculates the dot product only for the pairs 
    (eval_users, eval_items) we need, saving time and RAM, 
    and returns the prediction vector preds.
    """

    return preds