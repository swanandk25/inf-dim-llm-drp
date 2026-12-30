import numpy as np
from scipy.linalg import eig

class DMD:

    def __init__(self, X, X_clean=None):
        # TODO : Implement initialization slicing to create X and Y that augment X
        self.X = X[:, :-1]
        self.Y = X[:, 1:]
        self.X_clean = X_clean

    def _truncated_svd(self, r=None):
        """Compute the rank-truncated SVD of self.X."""

        if r is not None:
            if not isinstance(r, (int, np.integer)) or r <= 0:
                raise ValueError("Rank must be a positive integer")

        U_old, s_old, Vh_old = np.linalg.svd(
            self.X, full_matrices=False
        )

        epsilon = 1e-10
        threshold = epsilon * s_old[0]
        q = np.count_nonzero(s_old > threshold)

        if q == 0:
            raise ValueError("Snapshot matrix has zero numerical rank")

        r_eff = q if r is None else min(r, q)

        U = U_old[:, :r_eff]
        s = s_old[:r_eff]
        Vh = Vh_old[:r_eff, :]

        return U, s, Vh

    def naive_dmd(self):
        """Exact (naive) DMD (Schmid 2010)"""
        X = self.X
        Y = self.Y
        m = X.shape[1]

        c = np.linalg.lstsq(X, Y[:, -1], rcond=None)[0]

        C = np.zeros((m,m))
        C[1:, :-1] = np.eye(m-1)
        C[:, -1] = c

        evals, W = np.linalg.eig(C)
        Phi = X @ W

        return evals, Phi



    def dmd(self, r=None):
        # TODO : Extension: use randomized SVD to speed up the computation
        """Implement truncated rank r DMD"""
        Y = self.Y
        U, s, Vh = self._truncated_svd(r)
        Sigma = np.diag(s)

        A_tilde = U.conj().T @ Y @ Vh.conj().T @ np.linalg.inv(Sigma)
        evals, W = np.linalg.eig(A_tilde)
        Phi = Y @ Vh.conj().T @ np.linalg.inv(Sigma) @ W

        return evals, Phi


    def procrustes_dmd(self, r=None):
        """Physics Informed DMD (Baddoo 2021)"""

        X = self.X
        Y = self.Y

        U, _, _ = self._truncated_svd(r)

        X_tilde = U.conj().T @ X 
        Y_tilde = U.conj().T @ Y

        M = Y_tilde @ X_tilde.conj().T

        # Orthogonal procrustes

        L, _, Rh = np.linalg.svd(M, full_matrices=False)
        A_tilde = L @ Rh

        evals, W = np.linalg.eig(A_tilde)

        Phi = U @ W

        return evals, Phi


        

    def res_dmd_filter(self, r=None, tol=0.1, physics_informed=False):
        """Residual DMD (Colbrook 2022)"""
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("Tolerance must be finite and non-negative")

        X = self.X
        Y = self.Y

        U, s, Vh = self._truncated_svd(r)
        r_eff = len(s)
        Sigma = np.diag(s)

        X_tilde = U.conj().T @ X
        Y_tilde = U.conj().T @ Y

        if physics_informed:
            M = Y_tilde @ X_tilde.conj().T
            L, _, Rh = np.linalg.svd(M, full_matrices=False)
            A_tilde = L @ Rh

        else:
            A_tilde = (Y_tilde @ Vh.conj().T @ np.linalg.inv(Sigma))

        evals, W_left, W_right = eig(A_tilde, left=True, right=True)

        if physics_informed:
            Phi = U @ W_right

        else:
            Phi = ((Y @ Vh.conj().T)/s) @ W_right

        g_X = W_left.conj().T @ X_tilde
        g_Y = W_left.conj().T @ Y_tilde

        numerator = np.linalg.norm(g_Y - evals[:, None] * g_X, axis=1)
        denominator = np.linalg.norm(g_X, axis=1)

        residuals = np.full(r_eff, np.inf)

        np.divide(numerator, denominator, out=residuals, where=denominator>0)

        keep = residuals <= tol

        return evals, Phi, residuals, keep
