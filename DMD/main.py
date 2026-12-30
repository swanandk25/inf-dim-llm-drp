from dmd import DMD
from simulation import cylinder_data
import matplotlib.pyplot as plt
import numpy as np

"""
Progress marker: 30/12:
- Implemented the various DMD methods within DMD class.
- Next steps: Investigate eigenvalue behaviour, draw meaningful plots, questions and conclusions.
"""

if __name__ == "__main__":
    X, X_clean = cylinder_data(seed=67) # Creates noisy matrix X, and clean matrix X clean
    dmd = DMD(X, X_clean=X_clean) # Creates DMD object with attributes X, Y, X_clean
    dmd_clean = DMD(X_clean) # Creates DMD object with X = X_clean
    r = 15
    tol = 0.1

    evals_naive, Phi_naive = dmd.naive_dmd() # Using Schmid 2010
    evals_exact, Phi_exact = dmd.dmd(r=r) # Using r-truncated method
    evals_pi, Phi_pi = dmd.procrustes_dmd(r=r) # Using piDMD

    evals_res, Phi_res, res, keep = dmd.res_dmd_filter(r=r, tol=tol) # Res filter r-truncated
    evals_pi_res, Phi_pi_res, res_pi, keep_pi = dmd.res_dmd_filter(r=r, tol=tol, physics_informed=True) # Res filter physics informed
    evals_clean, Phi_clean = dmd_clean.dmd(r=r) #Clean data r-truncated


    
    

    """Create eigenvalue plot, comparing naive, rank-r truncated, piDMD and res filter with pi and rank-r DMD."""

    theta = np.linspace(0, 2 * np.pi, 500)
    plt.figure()
    plt.plot(np.cos(theta), np.sin(theta), '--', color="grey", label="Unit circle")

    plt.scatter(evals_naive.real, evals_naive.imag, label="Naive DMD", alpha=0.5)
    plt.scatter(evals_exact.real, evals_exact.imag, label=f"Truncated DMD (r={r})", marker="x")

    plt.scatter(evals_pi.real, evals_pi.imag,
            label=f'piDMD (r={r})',
            marker='+', color='green')
    plt.scatter(evals_clean.real, evals_clean.imag,
            label=f'clean DMD (r={r})',
            marker='+', color='purple')
    plt.scatter(evals_pi_res[keep_pi].real, evals_pi_res[keep_pi].imag,
                label=f'Res pi DMD (r={r})',
                marker='*', color='cyan')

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

    plt.figure()

    plt.scatter(np.abs(np.angle(evals_pi_res)), res_pi, label="piDMD")

    plt.scatter(np.abs(np.angle(evals_res)), res, label="Standard DMD")

    plt.axhline(tol, linestyle="--", color="grey")

    plt.xlabel("Absolute eigenvalue phase")
    plt.ylabel("Relative residual")
    plt.legend()
    plt.show()




    



    
