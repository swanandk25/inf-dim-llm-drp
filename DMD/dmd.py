import numpy as np

class DMD:

    def __init__(self, X, X_clean=None):
        # TODO : Implement initialization slicing to create X and Y that augment X
        self.X = X[:, :-1]
        self.Y = X[:, 1:]
        self.X_clean = X_clean

    def naive_dmd(self):
        """Exact DMD (Schmid 2010)"""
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

        if r is not None:
            if not isinstance(r, (int, np.integer)) or r <= 0:
                raise ValueError("Rank must be a positive integer")

        X = self.X
        Y = self.Y

        U_old, s_old, Vh_old = np.linalg.svd(X, full_matrices=False)

        epsilon = pow(10, -10)
        threshold = epsilon * s_old[0]
        q = np.count_nonzero(s_old > threshold)

        if r is None:
            r_eff = q
        else:
            r_eff = min(r,q)

        Sigma = np.diag(s_old[:r_eff])
        U = U_old[:, :r_eff]
        Vh = Vh_old[:r_eff, :]

        A_tilde = U.conj().T @ Y @ Vh.conj().T @ np.linalg.inv(Sigma)
        evals, W = np.linalg.eig(A_tilde)
        Phi = Y @ Vh.conj().T @ np.linalg.inv(Sigma) @ W

        return evals, Phi


    def procrustes_dmd(self, r=None):
        # TODO : Adapt the DMD algorithm to find the best orthogonal matrix that maps X to Y
        """Physics Informed DMD (Baddoo 2021)"""
        pass

    def res_dmd_filter(self, r=None):
        """Residual DMD (Colbrook 2022)"""
        pass

