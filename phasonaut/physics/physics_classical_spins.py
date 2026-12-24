"""This script contains a class for solving classical spin models, as well as several functions for specific models defining the mapping from spin config to energy.
The solver uses projected gradient descent on the normalized spin manifold."""


import jax
from jax import vmap
import optax
import jax.numpy as jnp
import numpy as np
from functools import partial
import phasonaut.physics.init_guesses_skyrmion as init_guesses_skyrmion


class ClassicalSpinSolver:
    """Solver for classical spin models with 3D unit vector spins. Uses projected gradient descent on the sphere manifold, implemented with JAX and Optax.
    The specific model is an input to this class."""

    def __init__(self, spin_config_energy_func, spin_config_shape_func, periodic_bdry=False, num_initial_guesses=100, max_iterations=1000,
                 learning_rate=optax.cosine_decay_schedule(init_value=1, decay_steps=1000), choose_no_random=False,
                 return_all=False, additional_init_spin_config_func=None, maxN_for_additional_init_configs_saving=100,
                 finite_temperature=False, factor_for_T=1.0, skyrmion=False):
        """
        spin_config_energy_func: func that takes in a spin config, A, B, and a boolean periodic_bdry, and returns the energy of that config.
        spin_config_shape_func: function that takes in N and returns the shape of the spin configuration array for that N. Should be (..., 3) for 3D spins, where the ellipsis depends on the type of lattice and its encoding.
        periodic_bdry: whether to use periodic boundary conditions (True) or open boundary conditions (False).
        num_initial_guesses: number of random initial guesses to use for the optimization. If return_all is False (default) and choose_no_random is False (default), the final result is a random config among the lowest-energy ones.
        max_iterations: maximum number of optimization steps to take for each initial guess. Right now, we use a simple fixed number of iterations, given by this argument.
        learning_rate: if float, constant learning rate (Only for zero temperature!). Can also be an optax schedule instance (must in the case of finite temperature).
        choose_no_random: if True, always choose the numerically lowest energy config among the optimization results, even if there are others with machine precision larger energy.
        return_all: if True, return all the final spin configs and their energies for each initial guess, instead of just one. This is useful if checking for the success rate.
        additional_init_spin_config_func: a function that takes in N and returns additional initial spin configurations (educated guesses) to include in the optimization.
        """

        if finite_temperature:
            # In this case, do not scale by spin config size
            self.spin_config_energy_func = lambda spin_config, A, B: spin_config_energy_func(spin_config, A, B, periodic_bdry)
        else:
            self.spin_config_energy_func = lambda spin_config, A, B: spin_config_energy_func(spin_config, A, B, periodic_bdry) / spin_config.size * spin_config.shape[-1]

        self.spin_config_shape_func = spin_config_shape_func  # Takes N as argument and gives back shape of the spin config for that N. This is needed to generate random initial guesses of the correct shape in the solve method.
        self.periodic_bdry = periodic_bdry

        self.factor_for_T = factor_for_T

        self.skyrmion = skyrmion

        self.finite_temperature = finite_temperature

        self.num_initial_guesses = num_initial_guesses
        self.num_initial_guesses_with_add = {}

        self.max_iterations = max_iterations
        self.learning_rate = learning_rate
        self.choose_no_random = choose_no_random
        self.return_all = return_all

        self.additional_init_spin_config_func = additional_init_spin_config_func
        self.maxN_for_additional_init_configs_saving = maxN_for_additional_init_configs_saving

        # Pre-computing and saving additional educated-guess initial configs for N up to maxN_for_additional_init_configs_saving
        self.precomputed_additional_init_configs = {}
        if self.additional_init_spin_config_func is not None:
            for N in range(1, self.maxN_for_additional_init_configs_saving + 1):
                self.precomputed_additional_init_configs[N] = self.additional_init_spin_config_func(N)
                self.num_initial_guesses_with_add[N] = num_initial_guesses + self.precomputed_additional_init_configs[N].shape[0]
        else:
            pass

        self.key = jax.random.PRNGKey(42)  # Master RNG key for generating random initial guesses and for the random choice among degenerate minima if choose_no_random is False.

        self._jitted_solve_inner = self._build_jitted_solve()  # Takes as argument initial guesses array, A, B, key. This is the jax-compiled function that performs the optimization.

    def _build_jitted_solve(self):
        """The result is a function taking in (initial_guesses_array, A, B, key) that performs the optimization and returns - per default - one of the lowest-energy spin configs found, its energy, and its energy history."""

        energy_fn = self.spin_config_energy_func
        max_iterations = self.max_iterations
        learning_rate = self.learning_rate

        def single_find_ground_state(initial_spin_config, A, B, T, noise_key):

            if not self.finite_temperature:
                optimizer = optax.adam(learning_rate=learning_rate)
            else:
                optimizer = optax.sgd(learning_rate=learning_rate)

            opt_state = optimizer.init(initial_spin_config)

            def step_fn(carry, _):
                spin_config, opt_state, i = carry
                energy, grads = jax.value_and_grad(energy_fn)(spin_config, A, B)

                if self.finite_temperature:
                    current_lr = learning_rate(i)
                    key = jax.random.fold_in(noise_key, i)

                    # Typically, set factor_for_T = 1/kB, so that T is in the same units as energy.
                    std_dev = jnp.sqrt(2 * current_lr * self.factor_for_T * T) * jnp.ones_like(spin_config)
                    noise = std_dev * jax.random.normal(key, shape=spin_config.shape)

                    # Project the noise onto the tangent plane of S^2 at each spin, so it survives the tangent-plane projection below.
                    radial_noise = jnp.sum(noise * spin_config, axis=-1, keepdims=True)
                    noise_tan = noise - radial_noise * spin_config

                    grads = grads + noise_tan / current_lr  # Re-divide by learning rate to let it be multiplied back in by the optimizer update step.
                    # Plus or minus noise is irrelevant, since symmetric

                # Project gradient onto tangent plane of S^2 at each spin
                radial = jnp.sum(grads * spin_config, axis=-1, keepdims=True)
                grads_tan = grads - radial * spin_config

                # Apply optimizer update
                updates, new_opt_state = optimizer.update(grads_tan, opt_state)
                new_spin_config = optax.apply_updates(spin_config, updates)

                # Project back onto the unit sphere
                new_spin_config = new_spin_config / jnp.linalg.norm(new_spin_config, axis=-1, keepdims=True)

                new_carry = (new_spin_config, new_opt_state, i+1)

                output = energy  # With lax.scan, the output at each step is the energy of the current spin configuration.

                return new_carry, output

            (final_spin_config, final_opt_state, _), energy_history = jax.lax.scan(
                step_fn,
                (initial_spin_config, opt_state, 0),  # Initial carry
                xs=None,
                length=max_iterations,
            )
            final_energy = energy_fn(final_spin_config, A, B)

            return final_spin_config, final_energy, energy_history

        def solve_inner(initial_guesses_array, A, B, T, key):
            subkey1, subkey2 = jax.random.split(key)

            noise_batch_keys = jax.random.split(subkey1, initial_guesses_array.shape[0])  # One noise key per initial guess for the optimization

            spin_configs, energies, energy_histories = vmap(
                single_find_ground_state, in_axes=(0, None, None, None, 0)
            )(initial_guesses_array, A, B, T, noise_batch_keys)  # Same noise-key for all initial guesses

            if self.return_all:
                return spin_configs, energies, energy_histories
            
            if not self.finite_temperature:
                # Also take the initial guesses as possible ground states, for the case the optimization actually made things worse.
                # This is relevant for the case where we give educated guesses as additional initial configs.
                # It may happen that the initial stepsize is so large that it does not converge back to the good initial config.
                # That case is remedied by this step here.
                energies_start = vmap(energy_fn, in_axes=(0, None, None))(initial_guesses_array, A, B)
                spin_configs = jnp.concatenate([spin_configs, initial_guesses_array], axis=0)
                energies = jnp.concatenate([energies, energies_start], axis=0)
                energy_histories = jnp.concatenate([energy_histories, jnp.zeros((initial_guesses_array.shape[0], max_iterations))], axis=0)  # Dummy histories

            if self.choose_no_random:
                random_idx = jnp.argmin(energies)
            else:
                min_energy = jnp.min(energies)
                mask = jnp.isclose(energies, min_energy)
                probs = mask / jnp.sum(mask)  # Set prob to zero for non-ground states, and normalize
                random_idx = jax.random.choice(subkey2, spin_configs.shape[0], p=probs)
            
            return spin_configs[random_idx], energies[random_idx], energy_histories[random_idx]

        return jax.jit(solve_inner)

    def solve(self, A, B, N, key, T):
        key, subkey1, subkey2 = jax.random.split(key, 3)

        # Generate random initial guesses on the unit sphere
        initial_guesses_array = jax.random.normal(
            subkey1, shape=(self.num_initial_guesses,) + self.spin_config_shape_func(N)
        )
        initial_guesses_array = initial_guesses_array / jnp.linalg.norm(initial_guesses_array, axis=-1, keepdims=True)

        if self.additional_init_spin_config_func is not None and not self.finite_temperature:  # Don't bias with initial configs when doing temperature sampling
            if N <= self.maxN_for_additional_init_configs_saving:
                additional_init_configs = self.precomputed_additional_init_configs[N]
            else:
                additional_init_configs = self.additional_init_spin_config_func(N)  # Shape (M, ...) where M is the number of additional configs returned by the function and ... is the shape of a single spin config
            
            additional_init_configs = jnp.asarray(additional_init_configs)
            initial_guesses_array = jnp.concatenate([initial_guesses_array, additional_init_configs], axis=0)  # Now shape is (num_initial_guesses + M, ...)

            if self.skyrmion:
                _add_configs_skyrmion = init_guesses_skyrmion.generate_initial_guesses(N, A, B)
                initial_guesses_array = jnp.concatenate([initial_guesses_array, _add_configs_skyrmion], axis=0)

        return self._jitted_solve_inner(initial_guesses_array, A, B, T, subkey2) # Returns a ground state spin configuration and its energy
    

    def single_solve(self, A, B, N, T=0.0):
        """A and B are floats here, not arrays."""

        self.key, subkey = jax.random.split(self.key)
        return self.solve(A, B, N, subkey, T=T) # Returns a ground state spin configuration and its energy


    def multiple_solve(self, A_array, B_array, N, T_array=None):
        """vmap over parameters"""

        if A_array.shape != B_array.shape:
            raise ValueError(f"A_array and B_array must have the same shape, but got {A_array.shape} and {B_array.shape}.")
        
        if T_array is None:
            T_array = jnp.zeros_like(A_array)  # Default to zero temperature if not provided
        
        # Flatten to prepare for vmap
        A_flat = A_array.flatten()
        B_flat = B_array.flatten()
        T_flat = T_array.flatten()
        
        self.key, batch_key = jax.random.split(self.key)
        keys = jax.random.split(batch_key, A_flat.shape[0])  # One key per parameter pair for the batch solve

        batched_solve = jax.vmap(self.solve, in_axes=(0, 0, None, 0, 0))  # Vectorize over A_array, B_array, and keys

        results_flat = batched_solve(A_flat, B_flat, N, keys, T_flat)  # Tuple of (spin_configs, energies, energy_histories), each with shape (A_array.size, ...)

        results = jax.tree.map(
            lambda x: x.reshape(A_array.shape + x.shape[1:]),
            results_flat
        )  # Go back to original shape of A_array and B_array, with the last dimensions for spin_config, energy, and energy_history intact.

        return results   # Tuple of (spin_configs, energies, energy_histories), each with shape (A_flat.shape, ...)

# ---------------------------------------------------------------------------------------------------------------------------------------------
# Lattice-specific functions: -----------------------------------------------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("N",))
def twoD_BravaisLattice_XYstripe_config_from_q(q, N, a1=jnp.array([1.0, 0.0]), a2=jnp.array([0.5, jnp.sqrt(3)/2]), angle00=0.0):
    """Given a 2d wavevector q in cartesian coords (lattice const=1, default triangular lattice vectors a1=(1,0), a2=(1/2, sqrt(3)/2)), return the corresponding classical spin configuration
    for a stripe phase on the 2d bravais lattice that completely lies in the XY plane.
    This does not check for commensurateness with the size N in each direction, so the resulting configuration may not be perfectly periodic on the finite lattice.
    (This function simply ignores periodic boundary conditions.)
    The spins lie in the xy plane and form stripes along the direction of q, with wavevector q.
    angle00 is the angle of the spin at (0,0) with respect to the x axis, in radians."""

    i = jnp.arange(N)[:, None]  # (N, 1)
    j = jnp.arange(N)[None, :]  # (1, N)

    r = i[..., None] * a1 + j[..., None] * a2  # (N, N, 2)

    q = jnp.asarray(q)
    phase = q[0] * r[..., 0] + q[1] * r[..., 1]  # (N, N)
    
    Sx = jnp.cos(phase + angle00)
    Sy = jnp.sin(phase + angle00)
    Sz = jnp.zeros_like(Sx)

    spin_config = jnp.stack([Sx, Sy, Sz], axis=-1)  # (N, N, 3)

    return spin_config


@partial(jax.jit, static_argnames=("N", "n_per_dir"))
def triangular_lattice_additional_init_configs(N, n_per_dir=7):
    """FM, uud stripes (M), 120 degree (K), and incomm. spiral with different q in M and K directions"""

    b1 = 2 * jnp.pi * jnp.array([1, -1 / jnp.sqrt(3)])
    b2 = 2 * jnp.pi * jnp.array([0, 2 / jnp.sqrt(3)])

    a1 = jnp.array([1.0, 0.0])
    a2 = jnp.array([0.5, jnp.sqrt(3)/2])

    M_points = jnp.stack([0.5 * b1, 0.5 * b2, -0.5 * b1, -0.5 * b2, 0.5 * (b1 + b2), -0.5 * (b1 + b2)], axis=0)
    K_points = jnp.stack([1 / 3 * (2 * b1 + b2), 1 / 3 * (b1 + 2 * b2), 1 / 3 * (-b1 + b2), 1 / 3 * (-2 * b1 - b2), 1 / 3 * (-b1 - 2 * b2), 1 / 3 * (b1 - b2)], axis=0)
    G_point = jnp.array([[0.0, 0.0]])

    add_qs = jnp.concatenate([M_points, K_points, G_point], axis=0)

    # Take some commensurate guesses in K and M directions because of finite-size:
    M_extra = jnp.empty((0, 2), dtype=M_points.dtype)
    K_extra = jnp.empty((0, 2), dtype=K_points.dtype)

    if N >= 6 and n_per_dir >= 3:
        n_extra_per_dir = n_per_dir - 1  # There is already one guess at each K and M point

        max_nK = N // 3 if N % 3 != 0 else N // 3 - 1
        max_nM = N // 2 if N % 2 != 0 else N // 2 - 1

        max_nK = max(max_nK, 1)  # Ensure at least n=1 is included
        max_nM = max(max_nM, 1)  # Ensure at least n=1 is included

        ns_K = np.linspace(1, max_nK, n_extra_per_dir, dtype=int)
        ns_M = np.linspace(1, max_nM, n_extra_per_dir, dtype=int)

        if ns_M.size > 0:
            m_scales = jnp.asarray(ns_M * (2.0 / N), dtype=M_points.dtype)[:, None, None]
            M_extra = (m_scales * M_points[None, :, :]).reshape(-1, 2)

        if ns_K.size > 0:
            k_scales = jnp.asarray(ns_K * (3.0 / N), dtype=K_points.dtype)[:, None, None]
            K_extra = (k_scales * K_points[None, :, :]).reshape(-1, 2)

    add_qs = jnp.concatenate([add_qs, M_extra, K_extra], axis=0)
    additional_configs = jax.vmap(lambda q: twoD_BravaisLattice_XYstripe_config_from_q(q, N, a1=a1, a2=a2))(add_qs)

    # Add FM in z direction by hand:
    FM_z_config = jnp.ones((N, N, 3)) * jnp.array([0.0, 0.0, 1.0])[None, None, None, :]  # Shape (N, N, 3)

    final_add_configs = jnp.concatenate([additional_configs, FM_z_config], axis=0)  # Shape (num_additional_configs, N, N, 3)

    add_qs = jnp.concatenate([add_qs, jnp.array([[0.0, 0.0]])], axis=0)

    return add_qs, final_add_configs  # Shape (num_additional_configs, N, N, 3)


@partial(jax.jit, static_argnames=("N", "n_per_dir"))
def square_lattice_additional_init_configs(N, n_per_dir=7):

    b1 = jnp.array([2 * jnp.pi, 0])
    b2 = jnp.array([0, 2 * jnp.pi])

    a1 = jnp.array([1.0, 0.0])
    a2 = jnp.array([0.0, 1.0])

    X_points = jnp.stack([0.5 * b1, 0.5 * b2, -0.5 * b1, -0.5 * b2], axis=0)
    M_points = jnp.stack([0.5 * (b1 + b2), 0.5 * (b1 - b2), 0.5 * (-b1 + b2), 0.5 * (-b1 - b2)], axis=0)
    G_point = jnp.array([[0.0, 0.0]])

    add_qs = jnp.concatenate([X_points, M_points, G_point], axis=0)

    # Take some commensurate guesses in K and M directions because of finite-size:
    M_extra = jnp.empty((0, 2), dtype=M_points.dtype)
    X_extra = jnp.empty((0, 2), dtype=X_points.dtype)

    if N >= 6 and n_per_dir >= 3:
        n_extra_per_dir = n_per_dir - 1  # There is already one guess at each K and M point

        max_nX = N // 3 if N % 3 != 0 else N // 3 - 1
        max_nM = N // 2 if N % 2 != 0 else N // 2 - 1

        max_nX = max(max_nX, 1)  # Ensure at least n=1 is included
        max_nM = max(max_nM, 1)  # Ensure at least n=1 is included

        ns_X = np.linspace(1, max_nX, n_extra_per_dir, dtype=int)
        ns_M = np.linspace(1, max_nM, n_extra_per_dir, dtype=int)

        if ns_M.size > 0:
            m_scales = jnp.asarray(ns_M * (2.0 / N), dtype=M_points.dtype)[:, None, None]
            M_extra = (m_scales * M_points[None, :, :]).reshape(-1, 2)

        if ns_X.size > 0:
            x_scales = jnp.asarray(ns_X * (3.0 / N), dtype=X_points.dtype)[:, None, None]
            X_extra = (x_scales * X_points[None, :, :]).reshape(-1, 2)

    add_qs = jnp.concatenate([add_qs, M_extra, X_extra], axis=0)
    additional_configs = jax.vmap(lambda q: twoD_BravaisLattice_XYstripe_config_from_q(q, N, a1=a1, a2=a2))(add_qs)

    # Add FM in z direction by hand:
    FM_z_config = jnp.ones((N, N, 3)) * jnp.array([0.0, 0.0, 1.0])[None, None, None, :]  # Shape (N, N, 3)

    final_add_configs = jnp.concatenate([additional_configs, FM_z_config], axis=0)  # Shape (num_additional_configs, N, N, 3)

    add_qs = jnp.concatenate([add_qs, jnp.array([[0.0, 0.0]])], axis=0)

    return add_qs, final_add_configs  # Shape (num_additional_configs, N, N, 3)


@partial(jax.jit, static_argnames=("N", "n_per_dir"))
def honeycomb_lattice_additional_init_configs(N, n_per_dir=3):
    """take the same as for triangle, but add a second axis for the two sublattices, and add a version where the angle between the two sublattices is 45 degrees instead of zero.
    n_per_dir must be at least twice smaller than the one for triangular, since here we have twice the number of configs for each dir."""
    # single config shape = (N, N, 2, 3)

    # Get the same as for triangular, since that is the underlying bravais lattice:
    add_qs, additional_configs_triang = triangular_lattice_additional_init_configs(N, n_per_dir)  # Triang configs have shape (num_additional_configs, N, N, 3)

    add_configs_new_axis = additional_configs_triang[:, :, :, None, :]  # Shape (num_additional_configs, N, N, 1, 3)

    # Create one version where the two sublattices have no angle between them and one where the angle is an arbitrary pi/4:
    additional_configs_same_angle = jnp.concatenate([add_configs_new_axis] * 2, axis=3)  # Shape (num_additional_configs, N, N, 2, 3)

    theta = jnp.deg2rad(45)
    c, s = jnp.cos(theta), jnp.sin(theta)

    R = jnp.array([[c, -s],
                   [s,  c]])
    
    xy = additional_configs_triang[..., :2]  # Shape (num_additional_configs, N, N, 2)
    xy_rotated = xy @ R.T  # Shape (num_additional_configs, N, N, 2)
    additional_configs_triang_rotated = jnp.concatenate([xy_rotated, additional_configs_triang[..., 2:]], axis=-1)  # Shape (num_additional_configs, N, N, 3), get back the z component unchanged
    add_configs_new_axis_rotated = additional_configs_triang_rotated[:, :, :, None, :]  # Shape (num_additional_configs, N, N, 1, 3)
    additional_configs_rotated_angle = jnp.concatenate([add_configs_new_axis, add_configs_new_axis_rotated], axis=3)  # Shape (num_additional_configs, N, N, 2, 3)

    interm_additional_configs = jnp.concatenate([additional_configs_same_angle, additional_configs_rotated_angle], axis=0)

    # Within the above, we already have the FM and AFMstripes for the first sub-lattice, where the second sub-lattice is just a copy.
    # Now, add the same but where the second sub-lattice is flipped.

    FM_1stSL_config = jnp.ones((N, N, 1, 3)) * jnp.array([1.0, 0.0, 0.0])[None, None, None, :]  # Shape (N, N, 1, 3)
    FM_2ndSL_config = jnp.ones((N, N, 1, 3)) * jnp.array([-1.0, 0.0, 0.0])[None, None, None, :]  # Shape (N, N, 1, 3)
    FM_180_config = jnp.concatenate([FM_1stSL_config, FM_2ndSL_config], axis=2)  # Shape (N, N, 2, 3)

    b2 = 2 * jnp.pi * jnp.array([0, 2 / jnp.sqrt(3)])
    AFM_1stSL_config = twoD_BravaisLattice_XYstripe_config_from_q(0.5 * b2, N)[:, :, None, :]  # Shape (N, N, 1, 3)
    AFM_2ndSL_config = twoD_BravaisLattice_XYstripe_config_from_q(0.5 * b2, N, angle00=jnp.pi)[:, :, None, :]  # Shape (N, N, 1, 3)
    AFM_180_config = jnp.concatenate([AFM_1stSL_config, AFM_2ndSL_config], axis=2)  # Shape (N, N, 2, 3)

    # This now includes all the non-helical phases of the honeycomb planar J2J3 model.

    final_additional_configs = jnp.concatenate([interm_additional_configs, FM_180_config[None, ...], AFM_180_config[None, ...]], axis=0)

    return jnp.concatenate([add_qs]*2 + [jnp.array([[0.0, 0.0]]), jnp.array([0.5*b2])], axis=0), final_additional_configs # Shape (num_add_init_configs, N, N, 2, 3)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Model-specific functions: -------------------------------------------------------------------------------------------------------------------

def Heisenberg_J1_NN_J2_NNNaxial_SQUARE(spin_config, A, B, periodic_bdry, n_dim=1):
    """
    Energy of the classical J1-J2(axial) Heisenberg chain/lattice on square grid.

    J1 = A
    J2 = B

    H = J1 sum S_i · S_{i+1} + J2 sum S_i · S_{i+2}

    This leads to spiral waves for B > |A|/4.

    The NNN is only implemented along the same dimension (e.g. i and i+2 along x, but not diagonally in 2D). So in 2D, this is really a J1-J2 model with NNN only along x and y, but not along the diagonals.
    So this is axial NNN. THe phase diagram is the same in all dimensions, since it factorizes.
    If one takes into account "diagonal" NNN, then the phase diagram is different!

    spin_config : jnp.ndarray, shape (..., 3)
        Unit-length classical spin vectors.
        ... = (N,) for n_dim=1, (N, N) for n_dim=2, etc.
    """

    energy = 0.0

    if periodic_bdry:
        for d in range(n_dim):
            # Nearest-neighbor: S_i · S_{i+1}
            dot_nn = jnp.sum(spin_config * jnp.roll(spin_config, -1, axis=d), axis=-1)

            # Next-nearest-neighbor: S_i · S_{i+2}
            dot_nnn = jnp.sum(spin_config * jnp.roll(spin_config, -2, axis=d), axis=-1)

            energy += A * jnp.sum(dot_nn) + B * jnp.sum(dot_nnn)
    else:
        for d in range(n_dim):
            # Nearest-neighbor slices along dimension d
            sl_orig = [slice(None)] * n_dim
            sl_neighbor = [slice(None)] * n_dim
            sl_orig[d] = slice(0, spin_config.shape[d] - 1)
            sl_neighbor[d] = slice(1, spin_config.shape[d])

            dot_nn = jnp.sum(spin_config[tuple(sl_orig)] * spin_config[tuple(sl_neighbor)], axis=-1)

            # Next-nearest-neighbor slices along dimension d
            sl_orig2 = [slice(None)] * n_dim
            sl_neighbor2 = [slice(None)] * n_dim
            sl_orig2[d] = slice(0, spin_config.shape[d] - 2)
            sl_neighbor2[d] = slice(2, spin_config.shape[d])

            dot_nnn = jnp.sum(spin_config[tuple(sl_orig2)] * spin_config[tuple(sl_neighbor2)], axis=-1)

            energy += A * jnp.sum(dot_nn) + B * jnp.sum(dot_nnn)  # This sums over spin components because Heisenberg coupling

    return energy


def _Heisenberg_J1_NN_J2_NNN_J3_TNN_D_TRIANGULAR(spin_config, J1, J2, J3, D, periodic_bdry):
    """
    Energy of the classical J1-J2-J3 Heisenberg model with fixed single-ion anisotropy on the TRIANGULAR LATTICE, so this is only for 2 dimensions.
    When D > 0 (default), the spins are essentially restricted to lie in the xy plane.

    Default: J1=-1 (ferromagnetic), D=1 (easy-plane anisotropy)

    H = J1 sum S_i · S_{i+1} + J2 sum S_i · S_{i+2} + J3 sum S_i · S_{i+3} + D sum (S_i^z)^2

    where i+k loosely denotes the i-th nearest neighbors of site i.

    spin_config : jnp.ndarray, shape (N, N, 3)
        Unit-length classical spin vectors on a 2D triangular lattice.
        Element (i, j) corresponds to the spin at site i*v1 + j*v2, where v1, v2 are the basis vectors chosen as v1 = (1, 0) and v2 = (0.5, sqrt(3)/2).
    """
    
    energy = 0.0
    
    # Triangular lattice nearest neighbors (6 neighbors):
    # (±1, 0), (0, ±1), (±1, ∓1)
    nn_shifts = [
        (1, 0), (-1, 0),     # Along v1 axis
        (0, 1), (0, -1),     # Along v2 axis
        (1, -1), (-1, 1)     # Diagonal connections
    ]
    
    # Next-nearest neighbors (6 neighbors, distance sqrt(3)):
    # (±1, ±1), (±2, ∓1), (∓1, ±2)
    nnn_shifts = [
        (1, 1), (-1, -1),
        (2, -1), (-2, 1),
        (-1, 2), (1, -2)
    ]
    
    # Third-nearest neighbors (6 neighbors, distance 2):
    # (±2, 0), (0, ±2), (±2, ∓2)
    tnn_shifts = [
        (2, 0), (-2, 0),
        (0, 2), (0, -2),
        (2, -2), (-2, 2)
    ]
    
    if periodic_bdry:
        # J1 nearest-neighbor interactions
        for di, dj in nn_shifts:
            shifted = jnp.roll(jnp.roll(spin_config, -di, axis=0), -dj, axis=1)
            energy += 0.5 * J1 * jnp.sum(spin_config * shifted)  # 0.5 to avoid double counting
            # Sums over sites and spin components at the same time (Heisenberg coupling)
        
        # J2 next-nearest-neighbor interactions
        for di, dj in nnn_shifts:
            shifted = jnp.roll(jnp.roll(spin_config, -di, axis=0), -dj, axis=1)
            energy += 0.5 * J2 * jnp.sum(spin_config * shifted)
        
        # J3 third-nearest-neighbor interactions
        for di, dj in tnn_shifts:
            shifted = jnp.roll(jnp.roll(spin_config, -di, axis=0), -dj, axis=1)
            energy += 0.5 * J3 * jnp.sum(spin_config * shifted)
    
    else:
        N_i, N_j = spin_config.shape[0], spin_config.shape[1]
        
        # J1 nearest-neighbor interactions
        for di, dj in nn_shifts:
            if di > 0 or (di == 0 and dj > 0):  # Only one shift per pair to avoid double counting
                i_max = N_i - di if di > 0 else N_i
                j_max = N_j - dj if dj > 0 else N_j
                i_min = 0 if di >= 0 else -di
                j_min = 0 if dj >= 0 else -dj
                
                energy += J1 * jnp.sum(
                    spin_config[i_min:i_max, j_min:j_max] * 
                    spin_config[i_min+di:i_max+di, j_min+dj:j_max+dj]
                )
        
        # J2 next-nearest-neighbor interactions
        for di, dj in nnn_shifts:
            if di > 0 or (di == 0 and dj > 0):
                i_max = N_i - di if di > 0 else N_i
                j_max = N_j - dj if dj > 0 else N_j
                i_min = 0 if di >= 0 else -di
                j_min = 0 if dj >= 0 else -dj
                
                energy += J2 * jnp.sum(
                    spin_config[i_min:i_max, j_min:j_max] * 
                    spin_config[i_min+di:i_max+di, j_min+dj:j_max+dj]
                )
        
        # J3 third-nearest-neighbor interactions
        for di, dj in tnn_shifts:
            if di > 0 or (di == 0 and dj > 0):
                i_max = N_i - di if di > 0 else N_i
                j_max = N_j - dj if dj > 0 else N_j
                i_min = 0 if di >= 0 else -di
                j_min = 0 if dj >= 0 else -dj
                
                energy += J3 * jnp.sum(
                    spin_config[i_min:i_max, j_min:j_max] * 
                    spin_config[i_min+di:i_max+di, j_min+dj:j_max+dj]
                )
    
    # Single-ion anisotropy term
    energy += D * jnp.sum(spin_config[..., 2] ** 2)
    
    return energy


def Heisenberg_J1Fix_NN_J2_NNN_J3_TNN_DFix_TRIANGULAR(spin_config, A, B, periodic_bdry, J1=-1., D=1.0):
    """A = J2, B = J3"""
    return _Heisenberg_J1_NN_J2_NNN_J3_TNN_D_TRIANGULAR(spin_config, J1, A, B, D, periodic_bdry)


def KitaevHeisenberg_J_K_HONEYCOMB(spin_config, J, K, periodic_bdry):
    """spin_config shape: (N, N, 2, 3) where (N, N) is the unit cell grid and 2 is the sublattice index.
    v1 = (1, 0), v2 = (0.5, sqrt(3)/2) are the basis vectors of the honeycomb lattice, and the two sublattices are at (0, 0) and (0, 1/sqrt(3)) in the unit cell.
    """
    
    energy = 0.0

    # Shifts from the view of the first sublattice (0, 0):

    # Three different NN on honeycomb
    nn_shifts = [
        (0, 0, 1),  # y-bond
        (1, -1, 1),  # x-bond
        (0, -1, 1)  # z-bond
    ]

    idx_for_each_bond = [1, 0, 2]  # y-bond couples Sy, x-bond couples Sx, z-bond couples Sz
    
    if periodic_bdry:
        # J1 nearest-neighbor interactions
        for (di, dj, dk), idx in zip(nn_shifts, idx_for_each_bond):
            shifted = jnp.roll(jnp.roll(jnp.roll(spin_config, -di, axis=0), -dj, axis=1), -dk, axis=2)

            only_first_sublattice_to_be_summed = (spin_config * shifted)[:, :, 0, :]
            # Take only first sublattice and remove 1/2 factor, since the shifts are not the same for the second sublattice.
            
            energy += J * jnp.sum(only_first_sublattice_to_be_summed)
            # Sums over sites and spin components at the same time (Heisenberg coupling)

            # Kitaev term:
            kitaev_only_first_sublattice_to_be_summed = only_first_sublattice_to_be_summed[:, :, idx]
            energy += K * jnp.sum(kitaev_only_first_sublattice_to_be_summed)

    
    else:
        N_i, N_j = spin_config.shape[0], spin_config.shape[1]
        
        # J1 nearest-neighbor interactions
        for (di, dj, dk), idx in zip(nn_shifts, idx_for_each_bond):
            i_max = N_i - di if di > 0 else N_i
            j_max = N_j - dj if dj > 0 else N_j
            i_min = 0 if di >= 0 else -di
            j_min = 0 if dj >= 0 else -dj

            to_be_summed = ( spin_config[i_min:i_max, j_min:j_max] * jnp.roll(spin_config[i_min+di:i_max+di, j_min+dj:j_max+dj], -dk, axis=2) )[:, :, 0, :]
            
            energy += J * jnp.sum(to_be_summed)

            kitaev_to_be_summed = to_be_summed[:, :, idx]
            energy += K * jnp.sum(kitaev_to_be_summed)
    
    return energy


def _PhysRevX_4_031045_SkyrmionModel_SQUARE(spin_config, J, Ac, D, As, h, periodic_bdry):
    """Microscopic model from Phys. Rev. X 4, 031045 (2014) for which the variationally obtained phase diagram is shown in Fig. 1(b) of the paper.

    Eq. (9) of the paper, plus the single-ion anisotropy and Zeeman terms of the continuum free energy (4):

    H = -J  sum_{i,mu} S_i . S_{i+\\hat{mu}}
        -Ac sum_i ( S_i^y S_{i+\\hat{x}}^y + S_i^x S_{i+\\hat{y}}^x )
        -D  sum_i [ <\\hat{y}, S_i x S_{i+\\hat{x}}> - <\\hat{x}, S_i x S_{i+\\hat{y}}> ]
        +As sum_i (S_i^z)^2 - h sum_i S_i^z

    In the notation of the paper the effective anisotropy is A = Ac + As, and Fig. 1(b) is drawn for
    D/J = 0.01 and Ac*J/D^2 = 1/2, as a function of A*J/D^2 (x axis) and h*J/D^2 (y axis)."""

    energy = 0.0

    if periodic_bdry:
        # Bond partners along +x and +y. jnp.roll wraps around, i.e. bonds across the boundary are kept.
        S_i_x, S_j_x = spin_config, jnp.roll(spin_config, -1, axis=0)
        S_i_y, S_j_y = spin_config, jnp.roll(spin_config, -1, axis=1)

    else:
        # The same bonds, except that the ones crossing the boundary are dropped.
        S_i_x, S_j_x = spin_config[:-1, :], spin_config[1:, :]
        S_i_y, S_j_y = spin_config[:, :-1], spin_config[:, 1:]

    # Heisenberg exchange. Each bond appears exactly once, so there is no factor 1/2.
    energy -= J * (jnp.sum(S_i_x * S_j_x) + jnp.sum(S_i_y * S_j_y))
    # Sums over sites and spin components at the same time (Heisenberg coupling)

    # Compass anisotropy. Both bond directions enter with the same sign, since the term is
    # (\hat{n}_ij . S_i)(\hat{n}_ij . S_j) with \hat{n}_ij = \hat{z} x \hat{r}_ij, i.e. quadratic in \hat{n}_ij.
    energy -= Ac * (jnp.sum(S_i_x[..., 1] * S_j_x[..., 1]) + jnp.sum(S_i_y[..., 0] * S_j_y[..., 0]))

    # Dzyaloshinskii-Moriya term, with D_ij ~ \hat{z} x \hat{r}_ij as appropriate for Rashba spin-orbit coupling.
    energy -= D * (jnp.sum(jnp.cross(S_i_x, S_j_x)[..., 1]) - jnp.sum(jnp.cross(S_i_y, S_j_y)[..., 0]))

    energy += As * jnp.sum(spin_config[..., 2] ** 2)  # Single-ion anisotropy term
    energy -= h * jnp.sum(spin_config[..., 2])  # external field along z

    return energy


def PhysRevX_4_031045_SkyrmionModel_SQUARE(spin_config, A, B, periodic_bdry, J=1.0, D_over_J=0.5):
    """A = A*J/D^2 (horizontal axis of Fig. 1(b) of Phys. Rev. X 4, 031045), B = h*J/D^2 (vertical axis),
    where A = Ac + As is the effective anisotropy of the paper (easy-axis for A < 0, easy-plane for A > 0).

    Ac*J/D^2 = 1/2 is imposed.

    D/J sets the pitch of the modulated states. It is set higher here than in the paper to adapt to our small lattice sizes.
    The phase diagram is expected to change slightly because of this change."""

    D = D_over_J * J
    scale = D ** 2 / J  # The unit D^2/J in which the axes of Fig. 1(b) are measured.

    Ac = 0.5 * scale  # From the microscopic result Ac*J/D^2 = 1/2.
    As = A * scale - Ac  # Since A = Ac + As.
    h = B * scale

    return _PhysRevX_4_031045_SkyrmionModel_SQUARE(spin_config, J, Ac, D, As, h, periodic_bdry)


def _NatureComms9275_SkyrmionModel_TRIANGULAR(spin_config, J1, J2, K, h, periodic_bdry):
    """simply a J1-J2 Heisenberg model with h external field and K/2 single-ion anisotropy."""

    # CAREFUL: -J1 here in this model, and +J2, and -K/2 for the single-ion aniso.
    all_except_field_term = _Heisenberg_J1_NN_J2_NNN_J3_TNN_D_TRIANGULAR(spin_config, -J1, J2, 0.0, -K/2, periodic_bdry)

    return all_except_field_term - h * jnp.sum(spin_config[..., 2])  # external field along z


def NatureComms9275_SkyrmionModel_TRIANGULAR(spin_config, K, h, periodic_bdry, J1=1.0, J2=0.5):
    return _NatureComms9275_SkyrmionModel_TRIANGULAR(spin_config, J1, J2, K, h, periodic_bdry)


def scalar_chirality_SQUARE(spin_config, kappa, periodic_bdry):
    if periodic_bdry:
        S1 = spin_config
        S2 = jnp.roll(spin_config, -1, axis=0)
        S3 = jnp.roll(jnp.roll(spin_config, -1, axis=0), -1, axis=1)
        S4 = jnp.roll(spin_config, -1, axis=1)
    else:
        S1, S2 = spin_config[:-1, :-1], spin_config[1:, :-1]
        S3, S4 = spin_config[1:, 1:], spin_config[:-1, 1:]
    chi = (jnp.sum(S1 * jnp.cross(S2, S3), axis=-1)
           + jnp.sum(S1 * jnp.cross(S3, S4), axis=-1))
    return -kappa * jnp.sum(chi)


def new_model1_SQUARE(spin_config, A, B, periodic_bdry, aniso=1.0, J=1.0, D_over_J=0.5):
    """B is the same as B in PhysRevX_4_031045_SkyrmionModel_SQUARE, i.e. h*J/D^2.
    A is a kappa/J parameter for chirality.
    The A parameter in PhysRevX_4_031045_SkyrmionModel_SQUARE is fixed to aniso."""

    kappa_over_J = A
    kappa = kappa_over_J * J

    energy = PhysRevX_4_031045_SkyrmionModel_SQUARE(spin_config, aniso, B, periodic_bdry, J=J, D_over_J=D_over_J)
    energy += scalar_chirality_SQUARE(spin_config, kappa, periodic_bdry)

    return energy