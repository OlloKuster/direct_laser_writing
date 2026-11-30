"""
Matrix-free finite volume solver for the virtual temperature (connectivity) on a regular voxel grid. Faces are heat
sinks (T = 0 half a cell outside) or insulated, so mirror planes are simply insulated faces.
"""
from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg


def _faces(kappa, ax, low, high):
    """
    Conductances of all faces along one axis (moved to the front): harmonic mean between two cells, 2·kappa for a sink
    half a cell outside, 0 for an insulated face.
    """
    k = jnp.moveaxis(kappa, ax, 0)
    inner = 2 * k[1:] * k[:-1] / (k[1:] + k[:-1])
    return jnp.concatenate([low * 2 * k[:1], inner, high * 2 * k[-1:]])


@partial(jax.jit, static_argnames="sinks")
def temperature(kappa, source, sinks, tol=1e-6, maxiter=20000):
    """
    Solves -div(kappa grad T) = source with a Jacobi-preconditioned CG, the gradient is an adjoint CG solve.
    :param kappa: Conductivity per cell [nx, ny, nz].
    :param source: Heat source per cell [nx, ny, nz].
    :param sinks: Per axis (low face, high face), True for a heat sink, False for an insulated face.
    :return: Temperature per cell [nx, ny, nz].
    """
    faces = [_faces(kappa, ax, *s) for ax, s in enumerate(sinks)]
    diag = sum(jnp.moveaxis(f[1:] + f[:-1], 0, ax) for ax, f in enumerate(faces))

    def A(T):
        out = 0.
        for ax, f in enumerate(faces):
            t = jnp.pad(jnp.moveaxis(T, ax, 0), [(1, 1), (0, 0), (0, 0)])  # T = 0 outside, only used by sinks
            out = out - jnp.moveaxis(jnp.diff(f * jnp.diff(t, axis=0), axis=0), 0, ax)
        return out

    return cg(A, source, tol=tol, maxiter=maxiter, M=lambda r: r / diag)[0]
