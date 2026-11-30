import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

jax.config.update("jax_enable_x64", True)

from heat_solver.finite_volume import temperature  # noqa: E402

SUBSTRATE = ((False, False), (False, False), (True, False))


def heat(rho):
    """Virtual temperature of a material distribution with the sink below the bottom face (substrate)."""
    return temperature(1e-5 + (1 - 1e-5) * rho, rho, SUBSTRATE, tol=1e-12, maxiter=200000)


def mean_T(rho):
    return jnp.mean(heat(rho))


def plot_heat(structures, y=4):
    """
    Structure (top row) and temperature (bottom row) in the x-z plane at index y. The temperature uses a log scale
    shared by all panels, the white line is the outline of the material.
    :param structures: {name: density} of the structures to compare.
    """
    fields = {name: np.asarray(heat(rho)) for name, rho in structures.items()}
    norm = LogNorm(vmin=1e-1, vmax=max(T.max() for T in fields.values()))
    fig, axes = plt.subplots(2, len(structures), figsize=(5 * len(structures), 8), constrained_layout=True,
                             squeeze=False)
    for (ax_rho, ax_T), (name, rho) in zip(axes.T, structures.items()):
        rho_slice = np.asarray(rho)[:, y, :].T
        im_rho = ax_rho.imshow(rho_slice, origin="lower", cmap="binary", vmin=0, vmax=1)
        ax_rho.set_title(f"{name}, structure")

        im_T = ax_T.imshow(fields[name][:, y, :].T, origin="lower", cmap="inferno", norm=norm)
        ax_T.contour(rho_slice, levels=[0.5], colors="white", linewidths=1)
        ax_T.set_title(f"{name}, mean T = {fields[name].mean():.3g}")

        for ax in (ax_rho, ax_T):
            ax.set_xlabel("x (cells)")
            ax.set_ylabel("z (cells)")
    fig.colorbar(im_rho, ax=axes[0], label="Density")
    fig.colorbar(im_T, ax=axes[1], label="Virtual temperature")
    plt.show()


if __name__ == "__main__":
    # 1D column, sink half a cell below the bottom, against the exact discrete solution
    n = 40
    T = temperature(jnp.ones((3, 3, n)), jnp.ones((3, 3, n)), SUBSTRATE, tol=1e-12)[1, 1]
    print("1D exact:", np.allclose(T, n / 2 + np.concatenate(([0], np.cumsum(n - np.arange(1, n))))))

    # Connectivity: column on the substrate vs the same column cut through
    column = jnp.zeros((10, 10, 10)).at[4:6, 4:6, :8].set(1)
    cut = column.at[4:6, 4:6, 3].set(0)
    print(f"connected {mean_T(column):.3g}, cut {mean_T(cut):.3g}")
    plot_heat({"connected": column, "cut": cut})

    # Adjoint gradient vs finite difference
    rho = jnp.asarray(np.random.default_rng(0).uniform(0, 1, (8, 7, 6)))
    e, eps = (3, 2, 1), 1e-6
    fd = (mean_T(rho.at[e].add(eps)) - mean_T(rho.at[e].add(-eps))) / (2 * eps)
    print(f"adjoint {jax.grad(mean_T)(rho)[e]:.8g}, FD {fd:.8g}")
