from dmd import DMD
from simulation import cylinder_data
import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":
    X, X_clean = cylinder_data(seed=67) # Creates noisy matrix X, and clean matrix X clean
    dmd = DMD(X, X_clean) # Creates DMD object with attributes X, Y, X_clean
    r = 40
    evals_naive, Phi_naive = dmd.naive_dmd() # Using Schmid 2010
    evals_exact, Phi_exact = dmd.dmd(r=r) # Using r-truncated method

    """Create eigenvalue plot, comparing naive and r-rank approx evals"""

    theta = np.linspace(0, 2 * np.pi, 500)
    plt.figure()
    plt.plot(np.cos(theta), np.sin(theta), '--', color="grey", label="Unit circle")

    plt.scatter(evals_naive.real, evals_naive.imag, label="Naive DMD", alpha=0.5)
    plt.scatter(evals_exact.real, evals_exact.imag, label=f"Truncated DMD (r={r})", marker="x")

    plt.xlabel('Real part')
    plt.ylabel('Imaginary part')
    plt.title('DMD eigenvalue spectrum')
    plt.axis('equal')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

    """Plot inidividual DMD mode."""
    j = 3
    mode_j = Phi_exact[:, j]
    mode_grid = mode_j.reshape((199, 449), order="F")

    plt.figure(figsize=(12,5))
    plt.imshow(mode_grid.real, cmap="RdBu_r")
    plt.colorbar(label="Mode value")
    plt.title(f"DMD mode {j}, eigenvalue = {evals_exact[j]:.4f}")
    plt.show()




    



    
