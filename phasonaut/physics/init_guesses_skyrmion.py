"""
GENERATE INITIAL GUESSES FOR TRIANGULAR-LATTICE SKYRMION MODEL (Spiral Ansatz)
"""

import jax
import jax.numpy as jnp
import numpy as np


def _reduced_chain_energy(phi, J1p, J2p, K, h):
    """
    Energy per site of the exact 1D reduction of the vertical-spiral ansatz
    S_i = (0, sin(phi_i), cos(phi_i)) along the NNN bond direction, with
    effective couplings J1p = 2*(J1-J2) (NN) and J2p = J2 (NNN).
    """
    phi_p1 = jnp.roll(phi, -1)
    phi_p2 = jnp.roll(phi, -2)
    e_exch = -J1p * jnp.cos(phi_p1 - phi) + J2p * jnp.cos(phi_p2 - phi)
    e_aniso = -0.5 * K * jnp.cos(phi) ** 2
    e_field = -h * jnp.cos(phi)
    return jnp.mean(e_exch + e_aniso + e_field)


def _optimize_chain(phi0, J1p, J2p, K, h, n_steps=1500, lr=0.05, beta=0.9):
    grad_fn = jax.grad(_reduced_chain_energy)

    def body(carry, _):
        phi, v = carry
        g = grad_fn(phi, J1p, J2p, K, h)
        v = beta * v + (1 - beta) * g
        phi = phi - lr * v
        return (phi, v), None

    (phi_final, _), _ = jax.lax.scan(
        body, (phi0, jnp.zeros_like(phi0)), None, length=n_steps
    )
    return phi_final


def _skeleton(P):
    n_up = -(-P // 2)  # ceil(P/2)
    n_down = P - n_up
    return jnp.concatenate([jnp.zeros(n_up), jnp.full((n_down,), jnp.pi)])


def _tile_to_2d(phi_1d, N, direction):
    P = phi_1d.shape[0]
    idx = jnp.arange(N)
    ii, jj = jnp.meshgrid(idx, idx, indexing="ij")
    if direction == "i":
        coord = ii
    elif direction == "j":
        coord = jj
    elif direction == "diag":
        coord = ii + jj
    else:
        raise ValueError(direction)
    phi_grid = phi_1d[coord % P]
    Sx = jnp.zeros_like(phi_grid)
    Sy = jnp.sin(phi_grid)
    Sz = jnp.cos(phi_grid)
    return jnp.stack([Sx, Sy, Sz], axis=-1)


def _generate_initial_guesses_spiral(
    N: int,
    K: float,
    h: float,
    J1: float = 1.0,
    J2: float = 0.5,
    periods=None,
    n_shifts: int = 2,
    n_opt_steps: int = 1500,
    lr: float = 0.05,
    max_guesses: int = 30
):
    """
    Returns
    -------
    jnp.ndarray of shape (num_guesses, N, N, 3), num_guesses <= max_guesses.
    """
    J1p = 2.0 * (J1 - J2)
    J2p = J2

    if periods is None:
        periods = list(range(1, 11))  # periods 1..10 (P=1 = uniform/FM-like)

    directions = ("i", "j", "diag")

    guesses = []
    for P in periods:
        if P > N:
            continue
        phi0 = _skeleton(P) + np.random.normal(0.0, 0.1, size=(P,))  # small random perturbation to get away from local minimum.
        phi_star = _optimize_chain(phi0, J1p, J2p, K, h,
                                    n_steps=n_opt_steps, lr=lr)

        shifts = range(1) if P <= 1 else range(min(n_shifts, P))
        dirs = ("i",) if P <= 1 else directions  # P=1 is direction-independent

        for shift in shifts:
            phi_shifted = jnp.roll(phi_star, shift)
            for direction in dirs:
                cfg = _tile_to_2d(phi_shifted, N, direction)
                guesses.append(cfg)
                if len(guesses) >= max_guesses:
                    return jnp.stack(guesses, axis=0)

    return jnp.stack(guesses, axis=0)


# --------------------------------------------------------------------------
# Call the below function

def generate_initial_guesses(
    N: int,
    K: float,
    h: float,
    J1: float = 1.0,
    J2: float = 0.5
) -> jnp.ndarray:

    return _generate_initial_guesses_spiral(N, K, h, J1, J2)