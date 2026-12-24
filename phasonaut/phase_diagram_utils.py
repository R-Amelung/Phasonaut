"""Useful utilities for working with/plotting phase diagrams and some general-purpose utilities."""

import json

import jax
import matplotlib.pyplot as plt
import numpy as np
from sciexplorer.tools.tool_utils import get_image, ImageData
import os
import jax.numpy as jnp
import optax
from itertools import permutations, product
from tqdm import tqdm
from matplotlib.path import Path
from tqdm import tqdm
from matplotlib.colors import ListedColormap
import optax
import base64
from io import BytesIO
import phasonaut.pw_logging as pwl
import zipfile
import cloudpickle as pickle
import numpy


def safe_savefig(folder:str, filename: str, fig=None):
    """Save with counter if file already exists, to avoid overwriting previous results."""
    if folder is None:
        print(f"No folder specified for saving figure, skipping save for {filename}.")
        return None
    try:
        os.makedirs(folder, exist_ok=True)
        filename_final = folder + "/" + filename
        base, ext = os.path.splitext(filename_final)
        counter = 1

        while os.path.exists(filename_final):
            filename_final = f"{base}_{counter}{ext}"
            counter += 1

        if fig is None:
            plt.savefig(filename_final, dpi=300, bbox_inches="tight")
        else:
            fig.savefig(filename_final, dpi=300, bbox_inches="tight")
    except Exception as e:
        print(f"Error saving figure as file: {e}")


def first_condition_from_mask(mask_in_ring_start):
    """Set to False everything before the last True in the mask, and True after that.
    If there is no True, set all to True."""
    n = mask_in_ring_start.shape[0]
    idx = jnp.arange(n)

    # index of the last True
    last_true_idx = jnp.argmax(mask_in_ring_start[::-1])  # Reverse the array and find the first True
    last_true_idx = n - 1 - last_true_idx  # Convert back to original indexing

    condition = idx > last_true_idx  # Everything after the last True is True, everything before (including the last True) is False

    any_true = jnp.any(mask_in_ring_start)
    first_condition = jnp.where(any_true, condition, jnp.ones_like(mask_in_ring_start, dtype=bool))

    return first_condition


def signed_dist_from_edge_ring_removed(point, edge_func, params, MCP_positions, start_node, target_node, n_sampling=200, dt=1e-5, epsilon_ring=0.05, do_refine_newton=True):
    """to prevent cropping, provide None for MCP_positions, start_node, target_node, and epsilon_ring."""

    t_values = jnp.linspace(0, 1, n_sampling)
    edge_points = jnp.stack(edge_func(t_values, params), axis=-1)  # Shape [n_sampling, 2]
    distances = optax.safe_norm(edge_points - point, 0.0, axis=1)

    MCP_start = MCP_positions[start_node] if start_node is not None and MCP_positions is not None else None
    MCP_end = MCP_positions[target_node] if target_node is not None and MCP_positions is not None else None

    if MCP_start is not None and epsilon_ring is not None:
        mask_in_ring_start = optax.safe_norm(edge_points - MCP_start, 0.0, axis=1) < epsilon_ring
    else:
        mask_in_ring_start = jnp.zeros_like(distances, dtype=bool)

    if MCP_end is not None and epsilon_ring is not None:
        mask_in_ring_end = optax.safe_norm(edge_points - MCP_end, 0.0, axis=1) < epsilon_ring
    else:
        mask_in_ring_end = jnp.zeros_like(distances, dtype=bool)

    # Apply masks for cropping epsilon_ring if not None:

    first_condition = first_condition_from_mask(mask_in_ring_start)
    last_condition = first_condition_from_mask(mask_in_ring_end[::-1])[::-1]

    distances_cropped = jnp.where(first_condition & last_condition, distances, jnp.inf)  # To find the point of closest distance, we only consider the points not excluded above.

    def robust_tangent(t):
        """Analytic tangent at t, falling back to the chord between neighbouring samples if the analytic tangent (nearly) vanishes.
        This happens e.g. for parametrizations with zero speed at the ends."""
        tangent = jnp.stack(jax.jacfwd(edge_func)(jnp.atleast_1d(t), params), axis=-1).reshape(2)

        # Chord between the samples around t (one-sided at the ends of the curve):
        idx = jnp.clip(jnp.round(t * (n_sampling - 1)).astype(int), 0, n_sampling - 1)
        idx_lo = jnp.maximum(idx - 1, 0)
        idx_hi = jnp.minimum(idx + 1, n_sampling - 1)
        chord = edge_points[idx_hi] - edge_points[idx_lo]
        chord_speed = optax.safe_norm(chord, 0.0) / (t_values[idx_hi] - t_values[idx_lo])  # Estimate of |dp/dt| over this sample interval

        tangent_is_degenerate = optax.safe_norm(tangent, 0.0) < 1e-3 * chord_speed
        return jnp.where(tangent_is_degenerate, chord, tangent)

    # Get the sign: -----------------------------------------------------------------------------------------------
    if not do_refine_newton:
        def get_sign_from_closest_point(_):
            idx = jnp.argmin(distances_cropped)
            closest_point_on_edge = edge_points[idx]
            t_at_closest = t_values[idx]

            edge_tangent_at_closest = robust_tangent(t_at_closest)

            vector_to_point = point - closest_point_on_edge

            cross_product = edge_tangent_at_closest[0]*vector_to_point[1] - edge_tangent_at_closest[1]*vector_to_point[0]

            sign = jnp.where(jnp.sign(cross_product) == 0, 1, jnp.sign(cross_product))
            return sign
    else:
        def refine_t(t0, point, params, n_iters=5):
            def f(t):
                p = jnp.asarray(edge_func(jnp.atleast_1d(t), params)).reshape(2)
                tangent = jnp.stack(jax.jacfwd(edge_func)(jnp.atleast_1d(t), params), axis=-1).reshape(2)
                return jnp.dot(p - point, tangent)  # True tangent at closest point must be perpendicular. If the closest point is
                # an end of the curve, this may give an unforeseen sign, but in that case another edge should be closer anyway.

            def body(t, _):  # Newton-steps
                val, grad = jax.value_and_grad(f)(t)
                step = val / jnp.where(jnp.abs(grad) > 1e-9, grad, 1e-9)
                t_new = jnp.clip(t - step, 0.0, 1.0)
                return t_new, None

            t_final, _ = jax.lax.scan(body, t0, xs=None, length=n_iters)
            return t_final


        def get_sign_from_closest_point(_):
            idx = jnp.argmin(distances_cropped)
            t_guess = t_values[idx]

            t_refined = refine_t(t_guess, point, params)   # Refine closest point using Newton's method for a few iterations.

            closest_point_on_edge = jnp.asarray(edge_func(jnp.atleast_1d(t_refined), params)).reshape(2)
            edge_tangent_at_closest = robust_tangent(t_refined)

            vector_to_point = point - closest_point_on_edge

            cross_product = edge_tangent_at_closest[0] * vector_to_point[1]- edge_tangent_at_closest[1] * vector_to_point[0]
            sign = jnp.where(jnp.sign(cross_product) == 0, 1, jnp.sign(cross_product))
            return sign

    return_dist = jax.lax.cond(jnp.any(first_condition & last_condition), lambda: get_sign_from_closest_point(None) * jnp.min(distances_cropped), lambda: jnp.inf)
    # ---------------------------------------------------------------------------------------------------

    return return_dist


def dist_to_rectangular_curve(point, domain_bounds, smooth_abs_delta):
    xmin, xmax, ymin, ymax = domain_bounds
    x, y = point

    dx_out = jnp.maximum(jnp.maximum(xmin - x, 0.0), x - xmax)
    dy_out = jnp.maximum(jnp.maximum(ymin - y, 0.0), y - ymax)

    outside_dist = optax.safe_norm(jnp.stack([dx_out, dy_out], axis=-1), 0.0, axis=-1)

    dx_in = jnp.minimum(x - xmin, xmax - x)
    dy_in = jnp.minimum(y - ymin, ymax - y)

    inside_dist = jnp.minimum(dx_in, dy_in)

    dist = jnp.where(outside_dist > 0, outside_dist, inside_dist)

    return jnp.sqrt(dist**2 + smooth_abs_delta**2) - smooth_abs_delta


def loss_for_outside_rectangle(point, domain_bounds, epsilon):
    xmin, xmax, ymin, ymax = domain_bounds

    loss = 0

    dx = point[0] - xmax
    loss += jax.nn.softplus(dx / epsilon) * epsilon

    dy = point[1] - ymax
    loss += jax.nn.softplus(dy / epsilon) * epsilon

    dx = xmin - point[0]
    loss += jax.nn.softplus(dx / epsilon) * epsilon

    dy = ymin - point[1]
    loss += jax.nn.softplus(dy / epsilon) * epsilon

    return loss


def get_bound_for_direction(loss_wrapper_flat, theta_star_flat, max_delta_from_hessian, found_minimum_loss, max_additional_loss, n_steps=100):
    
    acceptable_loss = found_minimum_loss + max_additional_loss

    multiplier = jnp.linspace(0, 2, n_steps)  # Shape (n_steps, 1)

    # First on the "+" side:
    deltas_to_test = multiplier[:,None] * max_delta_from_hessian[None, :]  # Shape (n_steps, n_pars_total)
    samples_to_test = theta_star_flat[None, :] + deltas_to_test  # Shape (n_steps, n_pars_total)

    losses = jax.vmap(loss_wrapper_flat)(samples_to_test)  # shape (n_steps,)
    unacceptable_mask = losses > acceptable_loss
    if jnp.any(unacceptable_mask):
        first_unacceptable_index = jnp.argmax(unacceptable_mask)
        bound_index_plus = first_unacceptable_index - 1 if first_unacceptable_index > 0 else 0  # We choose one smaller for the case we overshoot even with the first index, to be safe.
    else:
        bound_index_plus = n_steps - 1  # Loss never became unacceptable in the tested range: report the largest tested multiplier instead of falsely collapsing to 0.

    # Now on the "-" side:
    deltas_to_test = -multiplier[:,None] * max_delta_from_hessian[None, :]  # Shape (n_steps, n_pars_total)
    samples_to_test = theta_star_flat[None, :] + deltas_to_test  # Shape (n_steps, n_pars_total)

    losses = jax.vmap(loss_wrapper_flat)(samples_to_test)  # shape (n_steps,)
    unacceptable_mask = losses > acceptable_loss
    if jnp.any(unacceptable_mask):
        first_unacceptable_index = jnp.argmax(unacceptable_mask)
        bound_index_minus = first_unacceptable_index - 1 if first_unacceptable_index > 0 else 0  # We choose one smaller for the case we overshoot even with the first index, to be safe.
    else:
        bound_index_minus = n_steps - 1  # Loss never became unacceptable in the tested range: report the largest tested multiplier instead of falsely collapsing to 0.

    index = bound_index_plus if bound_index_plus >= bound_index_minus else bound_index_minus

    return multiplier[index]  # Return the max of the two bounds, since then at least half the volume is acceptable.


def get_uniform_samples_loop(loss_wrapper_flat, unflatten, n_desired_samples, key, n_pars_total, scaling, V, theta_star_flat, found_minimum_loss, max_additional_loss,
                             n_samples_per_batch, max_iterations=20, k=5.0, print_debug=False):

    n_samples_per_batch = min(n_samples_per_batch, n_desired_samples)
    samples_flat_acceptable = []
    losses_for_acceptable_samples = []
    max_acceptable_loss = found_minimum_loss + max_additional_loss
    i = 0
    samples_found = 0

    if print_debug:
        print(f"Max acceptable loss: {max_acceptable_loss:.6f}")

    while samples_found < n_desired_samples and i < max_iterations:
        i += 1
        key, subkey, subkey2 = jax.random.split(key, 3)

        # Uniform sampling in k-sigma ellipsoid around the optimum
        z = jax.random.normal(subkey, (n_pars_total, n_samples_per_batch))   # shape (n_pars_total, n_samples)
        z = z / jnp.linalg.norm(z, axis=0, keepdims=True)     # Normalize to lie on unit sphere
        u = jax.random.uniform(subkey2, (n_samples_per_batch,))             # shape (n_samples,)
        radius = u ** (1/n_pars_total)                        # shape (n_samples,)
        delta_flat = k * (V @ (scaling[:, None] * z)) * radius
        samples_flat = theta_star_flat[:, None] + delta_flat    # (n_pars_total, n_samples)

        losses_for_samples = jax.vmap(loss_wrapper_flat)(samples_flat.T)  # shape (n_samples,)


        idx_acceptable = jnp.where(losses_for_samples <= max_acceptable_loss)[0]
        samples_flat_acceptable.append(samples_flat[:, idx_acceptable].T)
        losses_for_acceptable_samples.extend(list(losses_for_samples[idx_acceptable]))
        samples_found += len(idx_acceptable)

        if print_debug:
            print(f"Iteration {i}: Found {len(idx_acceptable)} acceptable samples out of {n_samples_per_batch} sampled. Total acceptable so far: {len(losses_for_acceptable_samples)}")
            print(f"Lowest loss sampled: {jnp.min(losses_for_samples):.6f}, Highest: {jnp.max(losses_for_samples):.6f}")
    
    samples_flat_acceptable = jnp.concatenate(samples_flat_acceptable, axis=0) if len(samples_flat_acceptable) > 0 else jnp.empty((0, n_pars_total))
    
    if len(samples_flat_acceptable) > n_desired_samples:
        samples_flat_acceptable = samples_flat_acceptable[:n_desired_samples]
        losses_for_acceptable_samples = losses_for_acceptable_samples[:n_desired_samples]
    
    elif len(samples_flat_acceptable) == 0:
        print(f"Warning: No acceptable samples found after {i} iterations.")
    
    elif len(samples_flat_acceptable) < n_desired_samples:
        print(f"Warning: Only found {len(samples_flat_acceptable)} acceptable samples out of desired {n_desired_samples} after {i} iterations.")
    
    sample_dicts = [unflatten(samples_flat_acceptable[i, :]) for i in range(len(samples_flat_acceptable))]
    
    return sample_dicts, losses_for_acceptable_samples


def ellipse_params(C, n_sigma=2.0):
    """Returns (width, height, angle_deg) for matplotlib's Ellipse, given covariance matrix C and number of standard deviations n_sigma."""
    vals, vecs = np.linalg.eigh(np.asarray(C))
    # vals are eigenvalues (variances along principal axes)
    # vecs are eigenvectors (principal axis directions)
    
    # Order by descending eigenvalue so 'width' is the major axis
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    
    # Width and height: 2 * n_sigma * sqrt(eigenvalue)
    # (factor of 2 because matplotlib wants full width, not radius)
    width  = 2 * n_sigma * np.sqrt(vals[0])
    height = 2 * n_sigma * np.sqrt(vals[1])
    
    # Angle of the major axis
    angle_deg = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    
    return width, height, angle_deg


def my_get_image():
    # Save to BytesIO object
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    
    # Convert to base64 and create data URL
    img_base64 = base64.b64encode(buffer.read()).decode('utf-8')
    
    # Format as data URL for OpenAI tool response
    data_url = img_base64

    return ImageData(image=data_url)


def _fill_phase_labels_vector(ax, X, Y, label_grid, label_to_rgba, zorder=0):
    """
    Vector (contourf) replacement for the imshow-based phase coloring.

    Produces filled polygons instead of a rasterized bitmap, so the result
    survives as true vector graphics in an SVG/PDF export.

    Args:
        ax: target axes.
        X, Y: 1D coordinate arrays (len ngx / ngy) or 2D meshgrids matching label_grid.
        label_grid: 2D integer array (shape (ngy, ngx)) of phase/region labels.
        label_to_rgba: dict {int label -> (r, g, b, a)}. Labels absent from the
            dict (e.g. wall label 0) are rendered fully transparent.
        zorder: draw order (kept at 0 to match the old imshow layer).
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    label_grid = np.asarray(label_grid)

    lo = int(min(label_to_rgba)) if label_to_rgba else 0
    hi = int(max(label_to_rgba)) if label_to_rgba else 0
    # One filled band per integer label; level edges sit at the half-integers.
    levels = np.arange(lo - 0.5, hi + 1.5, 1.0)
    colors = [label_to_rgba.get(lbl, (0.0, 0.0, 0.0, 0.0)) for lbl in range(lo, hi + 1)]

    ax.contourf(X, Y, label_grid.astype(float), levels=levels, colors=colors,
                zorder=zorder, antialiased=True, extend='neither')


def plot_2D_diagram_from_boundary_functions(domain_bounds, bdry_funcs, params, MCP_positions,
                                            points=None, points_labels=None, bdry_points=None, bdry_points_weights=None, show=False,
                                            title="Phase diagram from boundary functions", set_alpha_to_one_in_legend=True,
                                            do_color_the_phases=False, sample_dicts=None, node_covariances=None, do_old_uncertainty_plotting=False,
                                            rasterization_for_uncertainty_W_H=(300,300),
                                            override_use_point_colors=False, v_phase_label_func_for_coloring=None, no_alpha_if_no_points=True,
                                            n_pts_per_dir_for_phlabelfunc_coloring=150,
                                            do_legend=True, do_latex=False, xticks=None, yticks=None,
                                            linewidth_for_edges=1.3,
                                            points_size=10,
                                            pts_cmap=None,
                                            single_color_all_edges=None,
                                            MCP_marker_size=20,
                                            MCP_color='red',
                                            xtick_labels=None,
                                            ytick_labels=None,
                                            fig_ax=None,
                                            linestyle_for_edges='solid',
                                            alpha_area_if_points=0.2,
                                            alpha_area_if_no_points=0.5,
                                            xlabel=None,
                                            ylabel=None,
                                            figsize=(10, 7),
                                            alpha_edges=1.0,
                                            alpha_MCPs=1.0,
                                            do_tight_layout=True,
                                            MCP_lw=1.5,
                                            points_lw=1.5,
                                            vector_phase_coloring=False,
                                            ):
    """
    Args:
        domain_bounds: tuple (A_min, A_max, B_min, B_max) defining the rectangular domain in the (A, B) plane to plot.
        bdry_funcs: list of shape [#MCPs + 1, #boundaries starting at each MCP or domain wall for last element]
        params: list of same shape as bdry_funcs, where each element is a list/1D array of the parameters for the corresponding boundary function in bdry_funcs.
        MCP_positions: array of shape (#MCPs, 2) containing the (A, B) positions of the MCPs. Empty array if no MCPs.
        points: optional, array of shape (..., 2) containing the (A, B) positions of additional points to plot.
        points_labels: optional, array of shape (...,) containing integer labels for the additional points, which will be used for coloring. 
        bdry_points: optional, list of same shape as bdry_funcs, where each element is an array of shape (..., 2). These points are plotted distinctly.
        bdry_points_weights: optional, list of same shape as bdry_funcs, where each element is an array of shape (...,). These weights as alpha values
        show: whether to call plt.show() at the end of the function. If False, the figure and axis are returned for further manipulation before showing or saving.
        title: title for the plot.
        set_alpha_to_one_in_legend: whether to set the alpha value of the legend entries to 1 for better visibility.
        do_color_the_phases: whether to color the different regions using imshow
    """


    if fig_ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    else:
        fig, ax = fig_ax

    # Plot the additional points if provided:
    if points is not None:
        points = np.array(points).reshape(-1, 2)  # Ensure points is of shape (N, 2)
        if points_labels is not None:
            points_labels = np.array(points_labels).reshape(-1)  # Ensure labels is of shape (N,)

            # Get number of unique labels for coloring:
            unique_labels = np.unique(points_labels)
            num_labels = len(unique_labels)
            if num_labels <= 10:
                cmap_points = plt.get_cmap('tab10', num_labels)
            else:
                cmap_points = plt.get_cmap('viridis', num_labels)
            
            if pts_cmap is not None:
                cmap_points = pts_cmap

            sc = ax.scatter(points[:, 0], points[:, 1], c=points_labels, cmap=cmap_points, alpha=0.5, s=points_size, linewidths=points_lw)
        else:
            ax.scatter(points[:, 0], points[:, 1], color='green', alpha=0.7, marker='x', s=points_size, linewidths=points_lw)
    
    # Plot the samples for the uncertainty of the boundaries if provided:
    if sample_dicts is not None and rasterization_for_uncertainty_W_H is not None:
        t = np.linspace(0, 1, 200)  # Parameter for plotting the boundary functions
        n_samples = len(sample_dicts)
        total_alpha = 4.0
        alpha_per_sample = np.min((total_alpha / n_samples, 1.0))

        if do_old_uncertainty_plotting:
            for sample_dict in sample_dicts:
                sample_params = sample_dict["params"]
                for node_idx in range(len(bdry_funcs)):
                    for bdry_idx in range(len(bdry_funcs[node_idx])):
                        
                        # Retrieve the boundary function and its parameters:
                        func = bdry_funcs[node_idx][bdry_idx]
                        p = sample_params[node_idx][bdry_idx]
                        A_vals, B_vals = func(t, p)

                        line, = ax.plot(A_vals, B_vals, linewidth=1.3, alpha=alpha_per_sample, color='gray')
        else:
            t = np.linspace(0, 1, 100)  # Keep sampling moderate; rasterization is slow
            polygons = []  # Arrays of shape (N, 2) containing the vertices of the polygons
            for node_idx in range(len(bdry_funcs)):
                for bdry_idx in range(len(bdry_funcs[node_idx])):
                    func = bdry_funcs[node_idx][bdry_idx]
                    p_true = params[node_idx][bdry_idx]
                    A_vals_true, B_vals_true = func(t, p_true)

                    for sample_dict in sample_dicts:
                        sample_params = sample_dict["params"]
                        p_sample = sample_params[node_idx][bdry_idx]
                        
                        A_vals_sample, B_vals_sample = func(t, p_sample)

                        polygon = np.column_stack([np.concatenate([A_vals_true, A_vals_sample[::-1]]), np.concatenate([B_vals_true, B_vals_sample[::-1]])])
                        polygons.append(polygon)
            
            # Grid resolution for rasterization of the polygons:
            W, H = rasterization_for_uncertainty_W_H

            # Coordinate system
            xmin, xmax, ymin, ymax = domain_bounds

            # Sample grid
            dx = (xmax - xmin) / W
            dy = (ymax - ymin) / H

            x = xmin + dx/2 + np.arange(W) * dx
            y = ymin + dy/2 + np.arange(H) * dy  # Center the grid points in the middle of the pixels for better visualization

            X, Y = np.meshgrid(x, y)

            points_for_rasterization = np.column_stack([X.ravel(), Y.ravel()])

            # Accumulator
            mass = np.zeros((H, W), dtype=float)

            # Rasterize and accumulate
            for poly in tqdm(polygons, desc=f"Rasterizing uncertainty polygons over {W}x{H} grid", unit="polygons"):
                path = Path(poly)

                inside = path.contains_points(points_for_rasterization)
                inside = inside.reshape(H, W)

                mass += inside.astype(float)  # Counts how many polygons cover each pixel

            m = mass / mass.max()

            gray = 0.7  # The closer to one the whiter

            rgba_rast = np.zeros((mass.shape[0], mass.shape[1], 4))

            rgba_rast[..., 0] = gray
            rgba_rast[..., 1] = gray
            rgba_rast[..., 2] = gray

            # alpha: fully transparent at zero mass, opaque at high mass

            rgba_rast[..., 3] = m**(0.5)   # nonlinear gives sharper "binary-like" cutoff

            # Choose the following instead for a more gradual, smoother visualization of the uncertainty.
            # However, this is not always accurate since the sampling is not perfectly uniform in the low loss region,
            # and even if it were, the translation from parameter space to "curve space" is not necessarily uniform.
            # rgba_rast[..., 3] = m


            ax.imshow(
                rgba_rast,
                extent=[xmin, xmax, ymin, ymax],
                origin='lower'
            )


    # Plot the boundary functions
    lines_lists = []
    t = np.linspace(0, 1, 200)  # Parameter for plotting the boundary functions
    for node_idx in range(len(bdry_funcs)):
        lines = []
        for bdry_idx in range(len(bdry_funcs[node_idx])):
            
            # Retrieve the boundary function and its parameters:
            func = bdry_funcs[node_idx][bdry_idx]
            p = params[node_idx][bdry_idx]
            A_vals, B_vals = func(t, p)

            line, = ax.plot(A_vals, B_vals, label=f"From MCP {node_idx}, boundary {bdry_idx}" if node_idx < len(MCP_positions) else f"From domain wall, boundary {bdry_idx}", linewidth=linewidth_for_edges,
                            linestyle=linestyle_for_edges, alpha=alpha_edges)

            if single_color_all_edges is not None:
                line.set_color(single_color_all_edges)

            lines.append(line)
        lines_lists.append(lines)

    # Plot the boundary points if provided:
    if bdry_points is not None:
        zorder = max([_.zorder for _ in ax.get_children()])
        for node_idx in range(len(bdry_points)):
            for bdry_idx in range(len(bdry_points[node_idx])):
                pts = np.array(bdry_points[node_idx][bdry_idx]).reshape(-1, 2)

                if pts.shape[0] > 0:
                    # Alpha values based on weights if provided, otherwise all points have the same alpha:
                    weights = np.array(bdry_points_weights[node_idx][bdry_idx]).reshape(-1) if bdry_points_weights is not None else np.ones(pts.shape[0])
                    max_weight = np.max(weights)
                    alphas = weights / max_weight if max_weight > 0 else np.zeros_like(weights)

                    # Retrieve color of the corresponding boundary function for consistency:
                    func_color = lines_lists[node_idx][bdry_idx].get_color()

                    # Make sure the legend x shows full alpha=1 icon:
                    ax.scatter(pts[:, 0], pts[:, 1], alpha=alphas, color=func_color, marker='x', s=15, label=f"Boundary points", zorder=zorder)
    
    # Plot the MCPs:
    if len(MCP_positions) > 0:
        zorder = max([_.zorder for _ in ax.get_children()])
        ax.scatter(MCP_positions[:, 0], MCP_positions[:, 1], color=MCP_color, marker='o', s=MCP_marker_size, label='Multicritical points', zorder=zorder, alpha=alpha_MCPs, linewidths=MCP_lw)
    
    # Plot uncertainty ellipses for the MCP positions if covariances are provided:
    if node_covariances is not None and len(node_covariances) == len(MCP_positions) and node_covariances != []:
        zorder = max([_.zorder for _ in ax.get_children()])
        for i, (pos, cov) in enumerate(zip(MCP_positions, node_covariances)):
            width, height, angle = ellipse_params(cov, n_sigma=2.0)
            ellipse = plt.matplotlib.patches.Ellipse(pos, width, height, angle=angle, edgecolor='red', facecolor='none', linestyle='--', linewidth=0.9, zorder=zorder)
            ax.add_patch(ellipse)

    # If requested, color the different phases:
    if do_color_the_phases:
        use_point_colors = (points is not None and points_labels is not None) and not override_use_point_colors

        # Per default, we use the automatically generated phase_label_func for any segmentation fit result.
        # If none is provided, we use the binary wall image method to segment the phases.
        if v_phase_label_func_for_coloring is None:
            # Phase-coloring using binary rasterization of the boundary curves. Not used if a phase_label_func is provided.
            # It first decomposes the diagram into a rasterized binary image where the boundaries are walls, then labels the connected regions and colors them accordingly.
            from scipy.ndimage import label as _ndlabel
            from matplotlib.colors import Normalize

            xmin, xmax, ymin, ymax = domain_bounds
            ngx, ngy = 200, 200

            # Rasterize boundary curves and domain border as walls
            boundary_mask = np.zeros((ngy, ngx), dtype=bool)
            boundary_mask[0, :] = boundary_mask[-1, :] = True
            boundary_mask[:, 0] = boundary_mask[:, -1] = True

            def _to_grid(x_arr, y_arr):
                xi = np.clip(np.round((np.asarray(x_arr, dtype=float) - xmin) / (xmax - xmin) * (ngx - 1)).astype(int), 0, ngx - 1)
                yi = np.clip(np.round((np.asarray(y_arr, dtype=float) - ymin) / (ymax - ymin) * (ngy - 1)).astype(int), 0, ngy - 1)
                return xi, yi

            for node_lines in lines_lists:
                for line in node_lines:
                    xd, yd = line.get_data()
                    xi, yi = _to_grid(xd, yd)
                    for k in range(len(xi) - 1):
                        n = max(abs(int(xi[k + 1]) - int(xi[k])), abs(int(yi[k + 1]) - int(yi[k]))) + 1
                        xs_seg = np.round(np.linspace(xi[k], xi[k + 1], n)).astype(int)
                        ys_seg = np.round(np.linspace(yi[k], yi[k + 1], n)).astype(int)
                        boundary_mask[ys_seg, xs_seg] = True

            labeled, n_regions = _ndlabel(~boundary_mask)

            print(f"Plotting: Found {n_regions} regions in the phase diagram.")

            gx = np.linspace(xmin, xmax, ngx)
            gy = np.linspace(ymin, ymax, ngy)

            rgba_img = np.zeros((ngy, ngx, 4), dtype=float)

            region_to_rgba = {}  # label -> rgba, for the optional vector path (label 0 = walls stays transparent)
            if use_point_colors:
                from scipy.spatial import cKDTree as _KDTree
                label_norm = Normalize(vmin=points_labels.min(), vmax=points_labels.max())
                tree = _KDTree(points)
                for reg_id in range(1, n_regions + 1):
                    reg_mask = labeled == reg_id
                    ys_r, xs_r = np.where(reg_mask)
                    if len(ys_r) == 0:
                        continue
                    world_pts = np.column_stack([gx[xs_r], gy[ys_r]])
                    _, nn_idx = tree.query(world_pts)
                    nn_labels = points_labels[nn_idx]
                    unique, counts = np.unique(nn_labels, return_counts=True)
                    majority = unique[np.argmax(counts)]
                    color = np.array(cmap_points(label_norm(majority)))
                    rgba_img[reg_mask] = [*color[:3], 0.4]
                    region_to_rgba[reg_id] = (*color[:3], 0.4)
            else:
                if n_regions <= 10:
                    phase_cmap = plt.get_cmap('tab10', n_regions)
                else:
                    phase_cmap = plt.get_cmap('viridis', n_regions)
                for reg_id in range(1, n_regions + 1):
                    reg_mask = labeled == reg_id
                    color = np.array(phase_cmap(reg_id - 1))
                    rgba_img[reg_mask] = [*color[:3], 0.2]
                    region_to_rgba[reg_id] = (*color[:3], 0.2)

            if vector_phase_coloring:
                _fill_phase_labels_vector(ax, gx, gy, labeled, region_to_rgba, zorder=0)
            else:
                ax.imshow(rgba_img, extent=[xmin, xmax, ymin, ymax], origin='lower',
                        aspect='auto', zorder=0, interpolation='nearest')
        else:
            # Use the provided phase_label_func_for_coloring to color the phases
            xmin, xmax, ymin, ymax = domain_bounds
            ngx, ngy = n_pts_per_dir_for_phlabelfunc_coloring, n_pts_per_dir_for_phlabelfunc_coloring

            gx = jnp.linspace(xmin, xmax, ngx)
            gy = jnp.linspace(ymin, ymax, ngy)
            Xg, Yg = jnp.meshgrid(gx, gy)

            points_grid = jnp.stack([Xg.flatten(), Yg.flatten()], axis=-1)
            phase_labels_grid = v_phase_label_func_for_coloring(points_grid)
            phase_labels_grid = phase_labels_grid.reshape((ngy, ngx))

            n_phases = int(jnp.max(phase_labels_grid)) + 1

            if use_point_colors:
                phase_cmap = cmap_points
            else:
                if n_phases <= 10:
                    phase_cmap = plt.get_cmap('tab10', n_phases)
                else:
                    phase_cmap = plt.get_cmap('viridis', n_phases)
            
            if pts_cmap is not None:
                phase_cmap = pts_cmap  # Can override the colormap for the phases if desired

            phase_alpha = alpha_area_if_points if (points is not None) or not no_alpha_if_no_points else alpha_area_if_no_points
            rgba_img = np.zeros((ngy, ngx, 4), dtype=float)
            phase_to_rgba = {}
            for phase_id in range(n_phases):
                reg_mask = phase_labels_grid == phase_id
                color = np.array(phase_cmap(phase_id))
                rgba_img[reg_mask] = [*color[:3], phase_alpha]
                phase_to_rgba[phase_id] = (*color[:3], phase_alpha)

            if vector_phase_coloring:
                _fill_phase_labels_vector(ax, Xg, Yg, phase_labels_grid, phase_to_rgba, zorder=0)
            else:
                ax.imshow(rgba_img, extent=[xmin, xmax, ymin, ymax], origin='lower',
                        aspect='auto', zorder=0, interpolation='nearest')

    ax.set_xlim(domain_bounds[0], domain_bounds[1])
    ax.set_ylim(domain_bounds[2], domain_bounds[3])
    ax.set_aspect('equal')

    if ax.get_legend_handles_labels()[0] and do_legend:  # Only add legend if there are handles
        leg = ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        if set_alpha_to_one_in_legend and bdry_points is not None:
            for h in leg.legend_handles:
                alpha = h.get_alpha()
                if alpha is None:
                    continue
                if np.isscalar(alpha):
                    h.set_alpha(1)
                else:
                    try:
                        h.set_alpha(np.ones_like(alpha))
                    except Exception as e:
                        print(f"Debug info: Could not set alpha of legend handle {h} to 1: {e}")

    if xlabel is None:
        if do_latex:
            ax.set_xlabel(r"$A$")
        else:
            ax.set_xlabel("A")
    elif xlabel != "":
        ax.set_xlabel(xlabel)
    
    if ylabel is None:
        if do_latex:
            ax.set_ylabel(r"$B$")
        else:
            ax.set_ylabel("B")
    elif ylabel != "":
        ax.set_ylabel(ylabel)
    
    if xticks is not None:
        ax.set_xticks(xticks)
    if yticks is not None:
        ax.set_yticks(yticks)
    if xtick_labels is not None:
        ax.set_xticklabels(xtick_labels)
    if ytick_labels is not None:
        ax.set_yticklabels(ytick_labels)

    if title != "":
        ax.set_title(title)

    if do_tight_layout:
        fig.tight_layout()

    img = my_get_image()

    if show:
        plt.show()

    return fig, ax, img


def plot_2D_points_of_measurement(point_list, domain_bounds=None, show=False):
    """Plots the points of measurement (point_list) in the (A, B) plane, colored by order of measurement."""

    if len(point_list) == 0:
        pts = np.array([[0,0]])
    else:
        pts = np.array(point_list)  # shape (N, 2) where N is the number of points of measurement

    x = pts[:, 0]
    y = pts[:, 1]

    # Color progression according to order of measurement
    indices = np.arange(len(point_list), dtype=int) + 1

    # Set symmetric limits
    xmax = np.max(np.abs(x))
    ymax = np.max(np.abs(y))

    side_max = np.max((xmax, ymax))

    fig, ax = plt.subplots(figsize=(10, 7))

    if len(point_list) > 0:
        sc = ax.scatter(x, y, c=indices, cmap='viridis')
        fig.colorbar(sc, label="Order of experiments done")
    else:
        ax.scatter(x, y, color='white', label="There were no experiments.")
        ax.legend()
    
    ax.set_xlabel("A")
    ax.set_ylabel("B")
    ax.set_title("Experiments called by the agent")
    
    if domain_bounds is None:
        ax.set_xlim(-side_max*1.03, side_max*1.03)
        ax.set_ylim(-side_max*1.03, side_max*1.03)
    else:
        ax.set_xlim(domain_bounds[0], domain_bounds[1])
        ax.set_ylim(domain_bounds[2], domain_bounds[3])

    ax.set_aspect('equal')
    
    img = get_image()

    if show:
        plt.show()
    
    return fig, ax, img


def parse_segmentation_info(adjacencies:list, phases_left:list, phases_right:list, parametric_functions_for_edges:list, points:jnp.ndarray, points_labels:jnp.ndarray, params:list):
    n_nodes = len(adjacencies)  # Includes the domain wall, so n_nodes >= 1

    n_edges_starting_from_node = [len(targets) for targets in adjacencies]  # Last element is the number of edges starting from the domain wall and going to the domain wall w/o going through any node.

    edge_funcs_flattened = []  # Flattening the info
    phases_left_flattened = []
    phases_right_flattened = []
    for node in range(n_nodes):
        n_edges_this_node = n_edges_starting_from_node[node]
        for edge_idx in range(n_edges_this_node):
            edge_funcs_flattened.append(parametric_functions_for_edges[node][edge_idx])
            phases_left_flattened.append(phases_left[node][edge_idx])
            phases_right_flattened.append(phases_right[node][edge_idx])
    phases_left_flattened = jnp.array(phases_left_flattened, dtype=int)
    phases_right_flattened = jnp.array(phases_right_flattened, dtype=int)

    # Since points_labels may not contain all the phase labels, determine number of phases from the phases_left and phases_right arrays:
    n_phases = int(jnp.max(jnp.concatenate([phases_left_flattened, phases_right_flattened])) + 1)  # Assuming phase labels are integers starting from 0 and contiguous.

    # Determine the relevant edges for each phase. For each phase, list of indices into the edges (i.e. pairs of node and edge_idx)
    edges_for_phase = [[] for _ in range(n_phases)]
    for node in range(n_nodes):
        n_edges_this_node = n_edges_starting_from_node[node]
        for edge_idx in range(n_edges_this_node):
            phase_right = phases_right[node][edge_idx]
            phase_left = phases_left[node][edge_idx]
            edges_for_phase[phase_right].append((node, edge_idx))
            edges_for_phase[phase_left].append((node, edge_idx))
    
    params_flattened_interm = []
    for node in range(n_nodes):
        n_edges_this_node = n_edges_starting_from_node[node]
        for edge_idx in range(n_edges_this_node):
            params_flattened_interm.append(jnp.asarray(params[node][edge_idx]))
    
    n_params_per_edge = [len(params_flattened_interm[i]) for i in range(len(params_flattened_interm))]

    params_flattened = jnp.asarray(jnp.concatenate(params_flattened_interm))

    slices_for_parameters = []  # Will have #edges elements
    start_idx = 0
    for n_params in n_params_per_edge:
        slices_for_parameters.append([start_idx, start_idx + n_params])
        start_idx += n_params
    slices_for_parameters = jnp.array(slices_for_parameters)

    masks_for_parameters = []
    for edge_flat_idx in range(len(edge_funcs_flattened)):
        mask = jnp.zeros_like(params_flattened)
        begin, end = slices_for_parameters[edge_flat_idx]
        mask = mask.at[begin:end].set(1.0)
        masks_for_parameters.append(mask)
    masks_for_parameters = jnp.array(masks_for_parameters, dtype=jnp.bool)

    indices_params = [jnp.where(mask)[0] for mask in masks_for_parameters]

    
    def get_flattened_edge_index(node_idx, edge_idx):
        return sum(n_edges_starting_from_node[i] for i in range(node_idx)) + edge_idx
    
    edges_for_phase_flattened = []  # Concatenated lists of all flat edge indices for bordering each phase
    for phase in range(n_phases):
        edges_for_phase_flattened.extend([get_flattened_edge_index(node_idx, edge_idx) for node_idx, edge_idx in edges_for_phase[phase]])
    edges_for_phase_flattened = jnp.array(edges_for_phase_flattened, dtype=int)

    n_edges_for_phase = [len(edges) for edges in edges_for_phase]
    slices_for_edges_for_phase = []
    start_idx = 0
    for n_edges in n_edges_for_phase:
        slices_for_edges_for_phase.append([start_idx, start_idx + n_edges])
        start_idx += n_edges
    slices_for_edges_for_phase = jnp.array(slices_for_edges_for_phase)

    masks_for_edges_for_phase = []
    for phase in range(n_phases):
        mask = jnp.zeros(len(edge_funcs_flattened), dtype=jnp.bool)
        begin, end = slices_for_edges_for_phase[phase]
        relevant_edge_indices = edges_for_phase_flattened[begin:end]
        mask = mask.at[relevant_edge_indices].set(True)
        masks_for_edges_for_phase.append(mask)
    masks_for_edges_for_phase = jnp.array(masks_for_edges_for_phase, dtype=jnp.bool)

    # Get number of points in each phase:
    n_points_per_phase = []
    for phase in range(n_phases):
        n_points = jnp.sum(points_labels == phase)
        n_points_per_phase.append(n_points)
    
    n_points_per_phase = jnp.array(n_points_per_phase)

    return n_nodes, n_edges_starting_from_node, n_points_per_phase, masks_for_edges_for_phase, edge_funcs_flattened, indices_params, phases_right_flattened, phases_left_flattened, n_phases, get_flattened_edge_index, params_flattened, masks_for_parameters


def compute_correctness(adjacencies:list, phases_left:list, phases_right:list, parametric_functions_for_edges:list, points:jnp.ndarray, points_labels:jnp.ndarray, params:list, MCP_positions, n_sampling=200,
                        epsilon_ring_MCPs=0.05, do_set_margin_neg_if_closest_edge_not_relevant=True):
    """for given points, compute percentage and absolute number of correctly classified points based on the boundaries.
    points: (N, 2)
    points_labels: (N,) with integer labels for the phases
    epsilon_ring_MCPs: radius of ring around MCPs, in which we delete all sampled points of curves, for the phase_label_func, so that we have no wrong labels when it overlaps slightly.
    Set epsilon_ring_MCPs to None to disable cropping."""

    n_nodes, n_edges_starting_from_node, n_points_per_phase, masks_for_edges_for_phase, edge_funcs_flattened, indices_params, phases_right_flattened, phases_left_flattened,\
        n_phases, get_flattened_edge_index, params_flattened, masks_for_parameters = parse_segmentation_info(
            adjacencies, phases_left, phases_right, parametric_functions_for_edges, points, points_labels, params
    )

    to_non_flat_idx = {get_flattened_edge_index(node_idx, edge_idx): (node_idx, edge_idx) for node_idx in range(n_nodes) for edge_idx in range(n_edges_starting_from_node[node_idx])}

    # ---------------------------------------------------------------------
    # Define the phase_label_func based on closest edge.
    def phase_label_func(point):
        """Returns the phase label for the given point based on the given edges. This will then be compared to the desired label given in the argument points_labels, to compute the correctness."""

        distances = []
        signs = []

        for edge_flat_idx in range(len(edge_funcs_flattened)):
            edge_func = edge_funcs_flattened[edge_flat_idx]
            edge_params = params_flattened[indices_params[edge_flat_idx]]

            start_node, edge_idx = to_non_flat_idx[edge_flat_idx]

            target_node = adjacencies[start_node][edge_idx]   # is None if target is domain wall

            if start_node == n_nodes-1:
                start_node = None

            dist = signed_dist_from_edge_ring_removed(point, edge_func, edge_params, MCP_positions, start_node, target_node, n_sampling=n_sampling, epsilon_ring=epsilon_ring_MCPs)
            distances.append(jnp.abs(dist))
            signs.append(jnp.sign(dist))
        
        signs = jnp.array(signs)            
        distances = jnp.array(distances)

        idx_min = jnp.argmin(distances)  # Closest edge

        sign_min = signs[idx_min]  # If 1, point is on left side, if -1 on right side
        dist_min = distances[idx_min]
        
        phase_right = phases_right_flattened[idx_min]
        phase_left = phases_left_flattened[idx_min]

        return jax.lax.cond(sign_min >= 0, lambda: phase_left, lambda: phase_right)
    
    phase_label_func = jax.jit(phase_label_func)
    # -------------------------------------------------------------------------------------
    
    # Vectorize over points:
    v_phase_label = jax.vmap(phase_label_func, in_axes=(0,))
    
    segmented_labels = v_phase_label(points)

    # Compare to true labels:
    n_correct = jnp.sum(segmented_labels == points_labels)

    wrongly_classified_points_according_to_phase_label_func = points[segmented_labels != points_labels]

    n_total = len(points_labels)

    # ----------------------------------------------------------------------------------------
    # Also compute all the signed distances (with negative for wrong) ------------------------
    def _final_distance_to_relevant_edge(point, label):
        mask_for_edge_for_phase = masks_for_edges_for_phase[label]  # Shape [#edges]

        distances = []
        signs = []

        for edge_flat_idx in range(len(edge_funcs_flattened)):
            edge_func = edge_funcs_flattened[edge_flat_idx]
            edge_params = params_flattened[indices_params[edge_flat_idx]]

            start_node, edge_idx = to_non_flat_idx[edge_flat_idx]
            
            target_node = adjacencies[start_node][edge_idx]   # is None if target is domain wall

            if start_node == n_nodes-1:
                start_node = None

            dist = signed_dist_from_edge_ring_removed(point, edge_func, edge_params, MCP_positions, start_node, target_node, n_sampling=n_sampling, epsilon_ring=epsilon_ring_MCPs)
            distances.append(jnp.abs(dist))
            signs.append(jnp.sign(dist))
        
        signs = jnp.array(signs)            
        distances = jnp.array(distances)

        idx_min = jnp.argmin(jnp.where(mask_for_edge_for_phase, distances, jnp.inf))  # Get the index of the minimum distance ONLY among the relevant edges
        idx_min_general = jnp.argmin(distances)  # Get the index of the minimum distance among all edges

        sign_min = signs[idx_min]  # If 1, point is on the left side of the edge, if -1 on the right side
        dist_min = distances[idx_min]
        
        phase_right = phases_right_flattened[idx_min]

        target_sign = jax.lax.cond(phase_right == label, lambda: -1, lambda: 1)
        
        margin = target_sign * sign_min * dist_min  # Target sign x signed distance (result is positive if the point is on the correct side of the edge)

        # Make margin negative if the idx_min != idx_min_general, meaning the closest edge is not relevant for this point's label:
        if do_set_margin_neg_if_closest_edge_not_relevant:
            margin = jnp.where(
                idx_min == idx_min_general,
                margin,
                -jnp.abs(margin),
            )
        return margin
    
    # Vectorize over points:
    v_final_distance_to_relevant_edge = jax.vmap(_final_distance_to_relevant_edge, in_axes=(0, 0))
    
    distances_to_relevant_edges = v_final_distance_to_relevant_edge(points, points_labels)  # Shape (points.size,), so it is flattened
    # ----------------------------------------------------------------------------------------------------------------

    # Return number of correctly classified points, total number of points, percentage of correctly classified points, and the vectorizable phase_label_func.
    return n_correct, n_total, n_correct / n_total * 100.0, v_phase_label, phase_label_func, wrongly_classified_points_according_to_phase_label_func, distances_to_relevant_edges


def surjective_maps(n, m):
    """Returns iterator over all surjective maps from {0,1,...,n} to {0,1,...,m}."""
    image = range(m + 1)
    domain = range(n + 1)
    k = m + 1

    for values in product(image, repeat=n+1):
        if len(set(values)) == k:  # surjective condition
            yield dict(zip(domain, values))  # This returns an iterator


def compare_to_ground_truth_phase_label(v_predicted_phase_label_func, ground_truth_phase_label_func, param_region, n_points_per_axis=200, transf=None):
    """This is for assessing the correctness of a predicted phase label function (e.g. from the agent) compared to a ground truth phase label function, by sampling points in the given parameter region.
    This is not IoU.
    Args:
        v_predicted_phase_label_func: vectorized function that takes an array of shape (N, 2) of (A, B) points and returns an array of shape (N,) of integer phase labels.
        ..."""
    
    A_min, A_max, B_min, B_max = param_region

    A_vals = np.linspace(A_min, A_max, n_points_per_axis)
    B_vals = np.linspace(B_min, B_max, n_points_per_axis)
    A_grid, B_grid = np.meshgrid(A_vals, B_vals)
    total_points = n_points_per_axis * n_points_per_axis
    
    
    conversion_map_predicted = {}
    conversion_map_GT = {}

    # Compute the predicted and ground truth labels for each point in the grid:
    A_grid_flat = A_grid.flatten()
    B_grid_flat = B_grid.flatten()
    points_grid_flat = np.stack([A_grid_flat, B_grid_flat], axis=-1)  # shape (N, 2)

    predicted_labels = v_predicted_phase_label_func(points_grid_flat).reshape(n_points_per_axis, n_points_per_axis)
    predicted_labels = np.array(predicted_labels, dtype=int)

    ground_truth_grid = np.zeros_like(A_grid, dtype=int)

    for j in tqdm(range(n_points_per_axis), desc="Correctness evaluation"):
        for i in range(n_points_per_axis):
            A = A_grid[i, j]
            B = B_grid[i, j]

            predicted_label = int(predicted_labels[i, j])

            if transf is not None:
                A, B = transf(A, B)
            ground_truth_int, ground_truth_label = ground_truth_phase_label_func(A, B)

            # If predicted labels are not 0, 1, 2 and so on, convert to those integers: ---
            if predicted_label not in conversion_map_predicted:
                conversion_map_predicted[predicted_label] = len(conversion_map_predicted)
            predicted_label = conversion_map_predicted[predicted_label]
            predicted_labels[i, j] = predicted_label
            # --------------------

            # This can happen for the ground truth as well for small param regions:
            if ground_truth_int not in conversion_map_GT:
                conversion_map_GT[ground_truth_int] = len(conversion_map_GT)
            ground_truth_int = conversion_map_GT[ground_truth_int]
            # --------------------

            ground_truth_grid[i, j] = ground_truth_int
    
    # NOTE: This is not feasible for too many phases, since the number of permutations grows factorially, and the number of surjective maps even faster.
    
    # Check all permutations: ----------------------------------
    unique_labels_predicted = np.unique(predicted_labels)
    unique_labels_GT = np.unique(ground_truth_grid)

    n_distinct_labels_guess = len(unique_labels_predicted)
    n_distinct_labels_GT = len(unique_labels_GT)
    
    # Strict, even if number of unique labels differ:
    max_correct_strict = 0
    for perm in permutations(unique_labels_predicted):
        label_map = {int(old): int(new) for old, new in zip(unique_labels_predicted, perm)}
        correct_count_perm = 0
        for j in range(n_points_per_axis):
            for i in range(n_points_per_axis):
                mapped_label = label_map[predicted_labels[i, j]]
                if mapped_label == ground_truth_grid[i, j]:
                    correct_count_perm += 1
        if correct_count_perm > max_correct_strict:
            max_correct_strict = correct_count_perm
    
    if n_distinct_labels_guess != n_distinct_labels_GT:
        # If lengths are different, also check the other way round:
        for perm in permutations(unique_labels_GT):
            label_map = {int(old): int(new) for old, new in zip(unique_labels_GT, perm)}
            correct_count_perm = 0
            for j in range(n_points_per_axis):
                for i in range(n_points_per_axis):
                    mapped_label = label_map[ground_truth_grid[i, j]]
                    if mapped_label == predicted_labels[i, j]:
                        correct_count_perm += 1
            if correct_count_perm > max_correct_strict:
                max_correct_strict = correct_count_perm
    
    correctness_strict = max_correct_strict / total_points * 100
    
    # "Kind", allowing for one label difference:
    max_correct_kind = max_correct_strict
    if n_distinct_labels_guess != n_distinct_labels_GT:
        max_correct_kind = 0  # Allowing for a single additional region to become one of the other ones (in particular, plus minus polarization would merge like this)
        if n_distinct_labels_guess < n_distinct_labels_GT:
            for label_map in surjective_maps(np.max(unique_labels_GT), np.max(unique_labels_GT)-1):

                correct_count_perm = 0
                for j in range(n_points_per_axis):
                    for i in range(n_points_per_axis):
                        mapped_label = label_map[ground_truth_grid[i, j]]
                        if mapped_label == predicted_labels[i, j]:
                            correct_count_perm += 1
                if correct_count_perm > max_correct_kind:
                    max_correct_kind = correct_count_perm
        else:
            for label_map in surjective_maps(np.max(unique_labels_predicted), np.max(unique_labels_predicted)-1):
                
                correct_count_perm = 0
                for j in range(n_points_per_axis):
                    for i in range(n_points_per_axis):
                        mapped_label = label_map[predicted_labels[i, j]]
                        if mapped_label == ground_truth_grid[i, j]:
                            correct_count_perm += 1
                if correct_count_perm > max_correct_kind:
                    max_correct_kind = correct_count_perm
        correctness_kind = max_correct_kind / total_points * 100
    else:
        correctness_kind = -1  # Not applicable if same number of labels

    return correctness_strict, correctness_kind, n_distinct_labels_guess, n_distinct_labels_GT


def compare_to_ground_truth_phase_label_new_metric(v_predicted_phase_label_func, ground_truth_phase_label_func, param_region, n_points_per_axis=200, transf=None, vectorized_prediction=True, IoU=True):
    """Same as compare_to_ground_truth_phase_label, but uses better metric that removes bias from the size of phase regions.
    IoU: Intersection over union metric used if True. If False, uses IoMax which is slightly more lenient.
    """

    A_min, A_max, B_min, B_max = param_region
    
    A_vals = np.linspace(A_min, A_max, n_points_per_axis)
    B_vals = np.linspace(B_min, B_max, n_points_per_axis)
    A_grid, B_grid = np.meshgrid(A_vals, B_vals)
    
    
    conversion_map_predicted = {}
    conversion_map_GT = {}

    # Compute the predicted and ground truth labels for each point in the grid:
    A_grid_flat = A_grid.flatten()
    B_grid_flat = B_grid.flatten()
    points_grid_flat = np.stack([A_grid_flat, B_grid_flat], axis=-1)  # shape (N, 2)

    if vectorized_prediction:
        predicted_labels = v_predicted_phase_label_func(points_grid_flat).reshape(n_points_per_axis, n_points_per_axis)
        predicted_labels = np.array(predicted_labels, dtype=int)

    else:
        predicted_labels = np.zeros_like(A_grid, dtype=int)

    ground_truth_grid = np.zeros_like(A_grid, dtype=int)

    for j in range(n_points_per_axis):
        for i in range(n_points_per_axis):
            A = A_grid[i, j]
            B = B_grid[i, j]

            if vectorized_prediction:  # Must be before transformation is applied.
                predicted_label = int(predicted_labels[i, j])
            else:
                predicted_label = int(v_predicted_phase_label_func(A, B))

            if transf is not None:
                A, B = transf(A, B)
            ground_truth_int, ground_truth_label = ground_truth_phase_label_func(A, B)

            # If predicted labels are not 0, 1, 2 and so on, convert to those integers: ---
            if predicted_label not in conversion_map_predicted:
                conversion_map_predicted[predicted_label] = len(conversion_map_predicted)
            predicted_label = conversion_map_predicted[predicted_label]
            predicted_labels[i, j] = predicted_label
            # --------------------

            # This can happen for the ground truth as well for small param regions:
            if ground_truth_int not in conversion_map_GT:
                conversion_map_GT[ground_truth_int] = len(conversion_map_GT)
            ground_truth_int = conversion_map_GT[ground_truth_int]
            # --------------------

            ground_truth_grid[i, j] = ground_truth_int

    # Check all permutations: ----------------------------------
    unique_labels_predicted = np.unique(predicted_labels)
    unique_labels_GT = np.unique(ground_truth_grid)

    n_distinct_labels_guess = len(unique_labels_predicted)
    n_distinct_labels_GT = len(unique_labels_GT)


    # Pre-compute the area of each phase in guess and GT:
    areas_predicted = np.array([np.sum(predicted_labels == label) for label in unique_labels_predicted])
    areas_GT = np.array([np.sum(ground_truth_grid == label_GT) for label_GT in unique_labels_GT])

    areas_masks_predicted = np.array([predicted_labels == label_pred for label_pred in unique_labels_predicted], dtype=bool)
    areas_masks_GT = np.array([ground_truth_grid == label_GT for label_GT in unique_labels_GT], dtype=bool)
    

    # Strict, even if number of unique labels differ:
    max_correct_strict = 0
    for perm in permutations(unique_labels_predicted):
        label_map = {int(old): int(new) for old, new in zip(unique_labels_predicted, perm)}

        # Sum over all phases:
        summands = 0.
        for p in range(n_distinct_labels_guess):
            mapped_label = label_map[p]

            if mapped_label >= n_distinct_labels_GT:
                continue  # This can happen if the number of unique labels differ. In that case the additional phase gives 0 contribution.

            area_pred = areas_predicted[p]
            area_GT = areas_GT[mapped_label]

            # Get area of intersection:
            intersection_area = np.sum(areas_masks_predicted[p] & areas_masks_GT[mapped_label])

            union_area = area_pred + area_GT - intersection_area

            if IoU:
                summands += intersection_area / union_area
            else:
                summands += np.min([intersection_area / area_pred, intersection_area / area_GT])

        if summands > max_correct_strict:
            max_correct_strict = summands
        
    
    if n_distinct_labels_guess != n_distinct_labels_GT:
        # If lengths are different, also check the other way round:
        for perm in permutations(unique_labels_GT):
            label_map = {int(old): int(new) for old, new in zip(unique_labels_GT, perm)}

            # Sum over all phases:
            summands = 0
            for p in range(n_distinct_labels_GT):
                mapped_label = label_map[p]

                if mapped_label >= n_distinct_labels_guess:
                    continue  # This can happen if the number of unique labels differ. In that case the additional phase gives 0 contribution.

                area_GT = areas_GT[p]
                area_pred = areas_predicted[mapped_label]

                # Get area of intersection:
                intersection_area = np.sum(areas_masks_GT[p] & areas_masks_predicted[mapped_label])

                union_area = area_pred + area_GT - intersection_area

                if IoU:
                    summands += intersection_area / union_area
                else:
                    summands += np.min([intersection_area / area_pred, intersection_area / area_GT])

            if summands > max_correct_strict:
                max_correct_strict = summands

    correctness_strict = max_correct_strict / n_distinct_labels_GT * 100  # Normalize by number of phases, so the metric lies between 0 and 100.

    return float(correctness_strict)


def add_to_legend(keep_settings=False):
    """Adds lines to the current legend."""
    ax = plt.gca()
    legend = ax.get_legend()

    if legend is not None:
        existing_labels = [t.get_text() for t in legend.texts]

        filtered = [(h, l) for h, l in zip(*ax.get_legend_handles_labels()) if l not in existing_labels]

        if filtered:
            new_handles, new_labels = zip(*filtered)
            new_handles, new_labels = list(new_handles), list(new_labels)
        else:
            new_handles, new_labels = [], []

        
        handles = list(legend.legend_handles) + new_handles
        labels = existing_labels + new_labels
        
        if keep_settings:
            legend_kwargs = dict(
            loc=legend._loc,
            bbox_to_anchor=legend.get_bbox_to_anchor()._bbox)
        else:
            legend_kwargs = {}

    else:
        handles, labels = ax.get_legend_handles_labels()
        legend_kwargs = {}

    ax.legend(handles, labels, **legend_kwargs, bbox_to_anchor=(1.05, 1), loc='upper left')


def read_zip(fname_zip, wanted_files, optional_files=None):
    """optional_files: subset of wanted_files whose absence is expected (e.g. entries that a given
    setup never logs). Those are set to None without printing a warning; all others still warn."""

    if fname_zip.endswith(".zip"):
        pass
    else:
        fname_zip += ".zip"

    if wanted_files is not None:
        wanted = [
            (fname[:-4] if fname.endswith(".pkl") else fname) for fname in wanted_files
        ]  # Remove .pkl extension if present

        optional = set() if optional_files is None else {
            (fname[:-4] if fname.endswith(".pkl") else fname) for fname in optional_files
        }

    else:
        # If wanted_files is None, read all files in the zip:
        with zipfile.ZipFile(fname_zip) as z:
            wanted = [name[:-4] for name in z.namelist() if name.endswith(".pkl")]

        optional = set()

    objects = {}

    if not os.path.exists(fname_zip):
        return None
    
    with zipfile.ZipFile(fname_zip) as z:
        for name in wanted:
            try:
                with z.open(name + ".pkl") as f:
                    objects[name] = pickle.load(f)
            except Exception:
                if name not in optional:
                    print(f"Warning: File {name + '.pkl'} not found. Set entry to None.")
                objects[name] = None

    return objects


def read_single_anag_call_log(fname_zip, CALL_n, read_functions=True):
    """
    This works for classical AND quantum. In the quantum case there is only one function despite the plural of the variable name.

    The *quantum* analysis sub-agent takes no inputs (it chooses its own experiment points), so it logs
    no inputs either: for quantum runs the first two returned entries are always None. The returned tuple
    keeps the same shape for both cases, so positional unpacking works either way.

    fname_zip: the filename of the zip for the *MAIN* agent, not the one of the analysis agent.
    """

    input_keys = [
        f"anag_call{CALL_n}_inputs_{pwl.pw}",
        f"anag_call{CALL_n}_parsed_inputs_{pwl.pw}"
    ]

    wanted = input_keys + [
        f"anag_call{CALL_n}_results_{pwl.pw}"
    ]

    if read_functions:
        wanted.append(f"anag_call{CALL_n}_results_functions_{pwl.pw}")

    # The inputs are absent by construction for quantum runs, so don't warn about them here.
    objects = read_zip(fname_zip, wanted, optional_files=input_keys)

    n_inputs_found = sum(objects[key] is not None for key in input_keys)
    if n_inputs_found == 0:
        print("Note: no logged sub-agent inputs found for this call. This is expected for quantum runs, "
              "where the analysis sub-agent takes no inputs. Both input entries are set to None.")
    elif n_inputs_found < len(input_keys):
        # Classical runs log both together, so having exactly one of them is a genuine inconsistency.
        print(f"Warning: only {n_inputs_found} of {len(input_keys)} logged sub-agent input entries were found "
              f"for call {CALL_n}. The missing one(s) are set to None.")

    # Each element of the returned tuple is a dict.
    return tuple([objects[key] for key in wanted])  # raw inputs, parsed inputs, results, (function(s))


def read_multiple_anag_call_log_classical(fname_zip, CALL_n, read_functions=True):
    """For the classical multiple-agent case."""

    wanted = [
        f"multi_anag_call{CALL_n}_inputs_{pwl.pw}",
        f"multi_anag_call{CALL_n}_parsed_inputs_{pwl.pw}",
        f"multi_anag_call{CALL_n}_results_{pwl.pw}"
    ]

    if read_functions:
        wanted.append(f"multi_anag_call{CALL_n}_results_functions_{pwl.pw}")

    objects = read_zip(fname_zip, wanted)

    # Each element of the returned tuple is a dict.
    return tuple([objects[key] for key in wanted])  # raw inputs, parsed inputs, results with prefixed,  (functions with prefixes)
