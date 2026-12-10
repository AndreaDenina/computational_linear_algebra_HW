"""
The algorithmic core of the project (Milestone M3 and M4). 
It implements the regularized Alternating Least Squares (ALS), 
the algorithm that finds two low-rank f matrices U for users and V for movies
such that their product UV^T only approximates the votes actually observed in the training matrix.
"""
import numpy as np
from metrics import rmse, predict_ratings
import time

def initialize_factors(n_users, n_items, rank, seed=42):

    """
    Random starting point
    Create the two latent factor matrices $U$ (of size n_users x rank) 
    and $V$ (of size n_items x rank) before starting the iterations.
    """

    rng = np.random.default_rng(seed)
    U = 0.1 * rng.standard_normal((n_users, rank))
    V = 0.1 * rng.standard_normal((n_items, rank))
    return U, V

def update_user_factors(R_train_csr, V, reg):

    """
    Updating Users While Keeping Movies Fixed
    The ALS objective function simultaneously contains two unknowns 
    multiplied together (u_u^T v_i), making the global problem nonconvex. 
    However, if we freeze V (the movies), finding the optimal vector u_u 
    for each user becomes a linear and independent least squares problem for each user
    """

    m = R_train_csr.shape[0]    # total number of users (matrix rows).
    rank = V.shape[1]           # number of latent factors f (columns of V).

    U = np.zeros((m, rank), dtype=np.float64)

    # constructs the diagonal matrix representing the L2 (Tikhonov) regularization
    # to avoid overfitting on the few observed votes.
    #reg_eye = reg * np.eye(rank)    

    for u in range(m):
        start, end = R_train_csr.indptr[u], R_train_csr.indptr[u+1]
        if start == end:    
            # User u has not cast any votes in the training set: 
            # his latent vector is set to zero.
            U[u] = 0
        else:
            # extracts the indexes of only the films actually voted by the user u.
            items = R_train_csr.indices[start:end]

            # extracts the corresponding votes given by user u.
            ratings = R_train_csr.data[start:end]

            # select from the matrix V only the rows relating 
            # to the films voted by the user u
            V_u = V[items]

            # Calculates the symmetric square matrix of size fxf (very small, e.g., 5x5 or 10x10). 
            # Thanks to reg_eye (lambda > 0), A is always positive definite 
            # and therefore certainly invertible.
            A = V_u.T @ V_u + reg * len(items) * np.eye(rank)   # weighted-λ: λ·n_u·I  L2 regularization multiplied by the number of movies rated 
            b = V_u.T @ ratings     # calculate the vector of known terms b

            # solves the linear system via direct LU/Cholesky factorization 
            # (faster and numerically stable than explicitly calculating the inverse) 
            # and saves the solution in row u of U
            U[u] = np.linalg.solve(A, b)

    return U


def update_item_factors(R_train_csc, U, reg):
    """
    It does exactly the same symmetric operation as update_user_factors, 
    but this time it blocks $U$ and updates every movie i (from 0 to n - 1).
    We use R_train_csc because in the CSC (Compressed Sparse Column) format, the indptr, indices, 
    and data arrays are indexed by column (i.e., by movie). 
    This way, we instantly extract all the users who voted for movie i.
    """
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
            A = U_i.T @ U_i + reg * len(users) * np.eye(rank) #weighted-λ: λ·n_i·I
            b = U_i.T @ ratings
            V[i] = np.linalg.solve(A, b)
    
    return V

def compute_objective(train_data, U, V, reg):
    """
    Value of the weighted-lambda ALS cost function J(U, V) (Zhou et al., 2008):

        J(U, V) = sum_{(u,i) in Omega} (r_ui - u_u^T v_i)^2
                  + reg * ( sum_u n_u * ||u_u||^2  +  sum_i n_i * ||v_i||^2 )

    where Omega is the set of observed training ratings, n_u is the number of
    ratings of user u and n_i the number of ratings of movie i.
    Each latent vector is penalised in proportion to how many ratings it is
    fitted on, so users/movies with few ratings are not under-regularised.
    This must be the exact function minimised by update_user_factors and
    update_item_factors (which use reg * n_u * I and reg * n_i * I).
    """
    train_u, train_i, train_r = train_data

    # Data-fit term: squared errors on the observed training pairs only
    # (missing entries of R are ignored, not treated as zeros).
    preds = predict_ratings(U, V, train_u, train_i)
    sq_err = np.sum((train_r - preds) ** 2)

    # Regularisation term: squared norm of each latent vector, weighted by
    # its number of training ratings (n_u for users, n_i for movies).
    # Users/movies with no training ratings have weight 0 (their vectors are 0 anyway).
    n_u = np.bincount(train_u, minlength=U.shape[0])   # ratings per user
    n_i = np.bincount(train_i, minlength=V.shape[0])   # ratings per movie
    reg_term = reg * (np.sum(n_u * np.sum(U**2, axis=1)) + np.sum(n_i * np.sum(V**2, axis=1)))

    # Each ALS half-step solves its quadratic subproblem exactly (global
    # minimum over U with V fixed, then over V with U fixed), so J can never
    # increase. A monotonically decreasing J is a strong sanity check of the
    # implementation; it does not prove convergence to the global optimum,
    # because J is non-convex in (U, V) jointly.
    return float(sq_err + reg_term)


def train_als(R_train_csr, R_train_csc, train_data, val_data, rank=10, reg=0.1, n_iters=15, seed=42):
    """
    It unpacks the training and validation data, reads the dimensions (m, n), 
    initializes U and V and creates the history dictionary to record 
    the training progress lap by lap.
    """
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

        """
        At the end of each iteration, it calculates and saves:
        • obj: the objective function J(U, V) (to verify that it always decreases).
        • train_rmse: the error on the training data.
        • val_rmse: the error on the validation data (to check whether the model generalizes or is overfitting).
        • elapsed: the duration of the iteration in seconds.
        • Finally, it returns the learned matrices U, V, and the history.
        """

    return U, V, history


def tune_als(R_train_csr, R_train_csc, train_data, val_data, ranks, regs, n_iters=15, seed=42):
    """
    Finding the best hyperparameters (rank and reg)
    This function performs the Grid Search: 
    it tries all possible combinations of rank values (e.g., [5, 10, 20, 40]) 
    and regularization values (e.g., [0.05, 0.1, 0.2, 0.5, 1.0]), 
    using only the validation set (never the test set, to avoid evaluation leakage).

    • For each (rank, reg) pair:
        1. Train a full ALS model by calling train_als.
        2. Read the final RMSE for validation (history["val_rmse"][-1]), training (history["train_rmse"][-1]), and the total time taken.
        3. Save everything in the results list (which we'll use in the notebook to draw the heatmap and analyze the times).
        4. If this model has the lowest val_rmse seen so far, update best_rank and best_reg.
    • Finally, return the winning combination (best_rank, best_reg) and the entire results table.
    """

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


#Pata
def compute_biases(train_data, n_users, n_items, reg_i=10.0, reg_u=10.0):
    """Regularized global mean + item and user biases (Koren et al., 2009)."""
    u, i, r = train_data
    mu = r.mean()
    # item bias: shrunk average deviation from mu
    b_i = np.bincount(i, r - mu, n_items) / (reg_i + np.bincount(i, minlength=n_items))
    # user bias: shrunk average deviation from mu + b_i
    b_u = np.bincount(u, r - mu - b_i[i], n_users) / (reg_u + np.bincount(u, minlength=n_users))
    return mu, b_u, b_i