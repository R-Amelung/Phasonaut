from sciexplorer.tools.tool_utils import exec_with_error_line
import jax.numpy as jnp
import jax
import numpy as np
import jax.numpy as jnp
import optax
import phasonaut.phase_diagram_utils as pdu
import matplotlib.pyplot as plt
from jax.flatten_util import ravel_pytree
import phasonaut.pw_logging as pwl


# -----------------------------------------------------------------------------------------------------------------------------------
# SEGMENTATION TOOLS:


FOLDER = None
CALL_n = 0
import os

SHOW_MCP_COVARIANCES = False


def segmentation_2D(adjacencies:list, phases_left:list, phases_right:list, parametric_functions_for_edges:list,
                    points:jnp.ndarray, points_labels:jnp.ndarray, params0:list, node_positions0:jnp.ndarray,
                    domain_bounds:tuple,
                    bdry_points=None,
                    bdry_points_weights=None,
                    nodes_movable=True, n_sampling=200, n_steps=10000,
                    learning_rate=None,  # If None, cosine decay from 0.003 to 0 is used
                    epsilon1=0.015, epsilon_nodes_in_domain=0.01, epsilon_bdries_in_domain=0.0001,
                    print_debug=True,
                    sample_temperature=0.00005,
                    n_samples_uncertainty=500,
                    weight_nodes=1.0,
                    smooth_abs_delta=1.0,
                    smooth_domain_bounds_delta=1.0,
                    labeled_point_loss_function=lambda d, eps: jax.nn.softplus(-d/eps) * eps,
                    hard_floor=0.0,  # default is 0.0, meaning it is not applied. If >0, the positive eigenvalues of the Hessian are set to be at least this value.
                    fix_illconditioned=True,  # setting the negative eigenvalues of the Hessian to the max positive eigenvalue.
                    debug_return=False,
                    k_sigmas_for_uncertainty=5.0,
                    factor_add_loss=2.0,
                    take_lowest_loss_during_opt=True,
                    exclude_initial_guess=False,
                    do_set_margin_neg_if_closest_edge_not_relevant=True,
                    epsilon_ring=0.05,
                    clip_grad_norm=None,
                    loss_factor_for_length_of_edges=0.001,
                    do_sampling=True
                    ):
    """
    args:
        adjacencies: List of #nodes elements. Each element is the list of target nodes (encoded as integers starting from 0, i.e. the position in this list, OR None if the edge goes to the boundary of the domain) this node points to (directed graph).
            This is understood as a list of edges! This means if there are multiple edges
            between the same two nodes, the target node should appear twice in the list of the source node (or both directions should appear if one or multiples lines go in each direction)
            THE LAST ELEMENT is understood as the domain wall, enabling edges that go from domain wall to domain wall without passing through a node. It must contain [None, None, ...] (with as many None as the number of edges from the domain wall) and no other element
            (edges going from a node to the domain wall must be included in the list of edges of that node)
            #nodes is understood to *include* the domain wall, so it must be >=1, and the domain wall is always the last node.
        phases_left: List of #nodes elements. The i-th element is a list of [# edges with i-th node as source = len(adjacencies[i])] integers, encoding the phase on the "left" side of each edge starting from the i-th node.
        phases_right: Same as phases_left but for the "right" side of each edge.
        parametric_functions_for_edges: List of #nodes elements. The i-th element is a list of [# edges with i-th node as source = len(adjacencies[i])] functions, encoding the parametric function for each edge starting from the i-th node.
            The function must be smooth and vectorizable over t.
            Each function should take an argument t AND a finite number of parameters as a second array-argument and return a tuple (x,y) of coordinates. The edge is understood as the image of the interval [0,1] under this function. The direction of the edge is from t=0 to t=1.
        points: A jnp.ndarray of shape [#points, 2], containing the coordinates of the labeled points.
        points_labels: A jnp.ndarray of shape [#points], containing the integer labels of the phases of the labeled points, starting from 0.
        params0: Initial guess for the parameters. List of shape [#nodes, #edges with node as source, #parameters per edge] with the last axis being a list/1D array of the parameters for each edge.
        node_positions0: Initial guess for the positions of the nodes. Array of shape [#nodes-1, 2], -1 because the domain wall is not included here.
        bdry_points: Optional, same shape as adjacencies, giving for each edge an array of points (shape (..., 2)) that should be on the edge, adding a substantial loss if they are not.
        bdry_points_weights: Optional, same shape as bdry_points, giving the scalar weight between 0 and 1 for the loss term associated with the boundary points. If None, all bdry points have maximal weight.
    """

    if learning_rate is None:
        learning_rate = optax.schedules.cosine_decay_schedule(init_value=0.003, decay_steps=n_steps)

    # Parse the segmentation info and prepare flattened versions of the edge functions, parameters, and masks for the loss calculation:
    n_nodes, n_edges_starting_from_node, n_points_per_phase, masks_for_edges_for_phase, edge_funcs_flattened, indices_params, phases_right_flattened, phases_left_flattened, n_phases, get_flattened_edge_index, params0_flattened, masks_for_parameters = pdu.parse_segmentation_info(
        adjacencies, phases_left, phases_right, parametric_functions_for_edges, points, points_labels, params0
    )

    node_positions0 = jnp.asarray(node_positions0, dtype=jnp.float32)

    # -------------------------------------------------------------------------------------------------------------------------
    # Correctness of the initial guess.
    _, _, percentage_correct_init, v_phase_label_func_init, _, wrongly_classified_points_init, distances_to_relevant_edges_init = pdu.compute_correctness(
        adjacencies, phases_left, phases_right, parametric_functions_for_edges, points, points_labels, params0, node_positions0,
        n_sampling=n_sampling, epsilon_ring_MCPs=epsilon_ring, do_set_margin_neg_if_closest_edge_not_relevant=do_set_margin_neg_if_closest_edge_not_relevant
    )
    if print_debug:
        print(f"Initial correctness: {percentage_correct_init:.4f}")

    # Do a simple check: for each edge, try to exchange left and right phases and see if the correctness increases. Return list of (node_idx, edge_idx) where this is true.
    allegedly_wrong_right_left_edges = []
    for node_idx in range(n_nodes):
        for edge_idx in range(n_edges_starting_from_node[node_idx]):

            # Make copies with exchanged left/right for this edge. list(...) instead of copy.deepcopy(...) so that
            # tuples/arrays given for the phases of a node also work (only the outer type is checked in the wrapper).
            _phases_left_exch = [list(phases_of_node) for phases_of_node in phases_left]
            _phases_right_exch = [list(phases_of_node) for phases_of_node in phases_right]
            _phases_left_exch[node_idx][edge_idx] = phases_right[node_idx][edge_idx]
            _phases_right_exch[node_idx][edge_idx] = phases_left[node_idx][edge_idx]

            # Compute correctness:
            _, _, _percentage_correct_exch, _, _, _, _ = pdu.compute_correctness(
                adjacencies, _phases_left_exch, _phases_right_exch, parametric_functions_for_edges, points, points_labels, params0, node_positions0,
                n_sampling=n_sampling, epsilon_ring_MCPs=epsilon_ring, do_set_margin_neg_if_closest_edge_not_relevant=do_set_margin_neg_if_closest_edge_not_relevant
            )

            if _percentage_correct_exch > percentage_correct_init:
                allegedly_wrong_right_left_edges.append((node_idx, edge_idx))
                if print_debug:
                    print(f"@Human: Edge (node_idx, edge_idx)=({node_idx}, {edge_idx}) seems to have left/right phases exchanged. Correctness increases from {percentage_correct_init:.4f} to {_percentage_correct_exch:.4f} if we exchange them.")

    # ---------------------------------------------------------------------------------------------------------------------

    n_edges = sum(n_edges_starting_from_node)

    if print_debug:
        print("Number of points per phase:", n_points_per_phase)
        print("Number of phases:", n_phases)

   # Parse the boundary points separately: ------------------
    if bdry_points is not None:
        bdry_points_flattened = []
        n_bdry_points_per_edge = []
        for node_idx in range(n_nodes):
            n_edges_this_node = n_edges_starting_from_node[node_idx]
            for edge_idx in range(n_edges_this_node):
                bdry_points_flattened.append(jnp.asarray(bdry_points[node_idx][edge_idx]).reshape(-1, 2))
                # Directly read the number of bdry points:
                n_bdry_points_per_edge.append(bdry_points_flattened[-1].shape[0])
        
        n_bdry_points_per_edge = jnp.array(n_bdry_points_per_edge, dtype=int)
        if print_debug:
            print("Number of boundary points per edge:", n_bdry_points_per_edge)

        if bdry_points_weights is not None:
            bdry_points_weights_flattened = []
            for node_idx in range(n_nodes):
                n_edges_this_node = n_edges_starting_from_node[node_idx]
                for edge_idx in range(n_edges_this_node):
                    ar = jnp.asarray(bdry_points_weights[node_idx][edge_idx]).reshape(-1)
                    bdry_points_weights_flattened.append(ar)

        else:  # If no weights are given, just give all points the maximal weight of 1.
            bdry_points_weights_flattened = [jnp.ones_like(bdry_points_flattened[i][:, 0]) for i in range(len(bdry_points_flattened))]

        bdry_points_total_weight_per_edge = jnp.array([jnp.sum(weights) for weights in bdry_points_weights_flattened])

        if print_debug:
            print("Total weight of boundary points per edge:", bdry_points_total_weight_per_edge)
    
    else:
        bdry_points_flattened = None
        n_bdry_points_per_edge = None
        bdry_points_weights_flattened = None
        bdry_points_total_weight_per_edge = None
        if print_debug:
            print("No boundary points provided.")
    # ----------------------------------------------------------

    to_non_flat_idx = {get_flattened_edge_index(node_idx, edge_idx): (node_idx, edge_idx) for node_idx in range(n_nodes) for edge_idx in range(n_edges_starting_from_node[node_idx])}

    def loss(params_flattened:jnp.ndarray, node_positions:jnp.ndarray) -> float:
        """
        args:
            params_flattened: A jnp.ndarray of shape [total number of parameters for all edges], containing the parameters for all edges concatenated. 
            node_positions: A jnp.ndarray of shape [#nodes-1, 2], containing the positions of the nodes.
        """

        loss = 0.0

        
        def loss_for_point(point, label):
            mask_for_edge_for_phase = masks_for_edges_for_phase[label]  # Shape [#edges]

            n_pts_normalization_factor = points.shape[0] / n_phases

            # Compute signed distances to all edges and take only the smallest of the adjacent ones:

            distances = []
            signs = []

            # If epsilon_ring is not None and non-zero, exclude points that lie within an epsilon radius of any node:
            if epsilon_ring and n_nodes > 1:  # At least one node (not domain wall).
                # Return 0 if the point is within epsilon_ring of any node:
                point_is_cropped = jnp.any(optax.safe_norm(node_positions - point, 0.0, axis=-1) < epsilon_ring)
            else:
                point_is_cropped = False

            for edge_flat_idx in range(len(edge_funcs_flattened)):
                edge_func = edge_funcs_flattened[edge_flat_idx]
                edge_params = params_flattened[indices_params[edge_flat_idx]]

                start_node, edge_idx = to_non_flat_idx[edge_flat_idx]
                
                target_node = adjacencies[start_node][edge_idx]   # is None if target is domain wall
    
                if start_node == n_nodes-1:
                    start_node = None

                # If epsilon_ring is not None, crop disk around nodes.
                dist = pdu.signed_dist_from_edge_ring_removed(point, edge_func, edge_params, node_positions, start_node, target_node, n_sampling=n_sampling, epsilon_ring=epsilon_ring)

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

            point_loss = labeled_point_loss_function(margin, epsilon1)  # If no func is given in tool argument, we have per default jnp.softplus(-margin/epsilon1) * epsilon1

            return jnp.where(point_is_cropped, 0.0, point_loss / n_pts_normalization_factor)  # Norm. by mean number of points per phase
        
        # Vectorize over points:
        v_loss_for_point = jax.vmap(loss_for_point, in_axes=(0, 0))
        
        # Add point losses from distance to closest edge:
        loss += jnp.sum(v_loss_for_point(points, points_labels))

        # Loss of boundary points:
        if bdry_points_flattened is not None:

            def loss_for_bdry_point(point, weight, edge_flat_idx):
                edge_func = edge_funcs_flattened[edge_flat_idx]
                edge_params = params_flattened[indices_params[edge_flat_idx]]

                # Don't crop for this, since we don't care about the sign.
                dist = pdu.signed_dist_from_edge_ring_removed(point, edge_func, edge_params, None, None, None, n_sampling=n_sampling, epsilon_ring=None)
                
                # Symmetric loss since supposed to be on the boundary. Weight multiplied.
                
                dist = jnp.sqrt(dist**2 + smooth_abs_delta**2) - smooth_abs_delta

                point_loss = dist * weight

                return point_loss / n_bdry_points_per_edge[edge_flat_idx]  # Norm. by # of bdry points for this edge
            
            v_loss_for_bdry_point = jax.vmap(loss_for_bdry_point, in_axes=(0, 0, None))

            # For all edges, calculate the loss from the corresponding boundary points and sum them up
            for edge_flat_idx in range(len(edge_funcs_flattened)):
                loss += jnp.sum(v_loss_for_bdry_point(bdry_points_flattened[edge_flat_idx], bdry_points_weights_flattened[edge_flat_idx], edge_flat_idx))

        # Losses for the node positions and the edge beginning and end positions.
        for node_idx in range(n_nodes):  # Including the "domain wall" node
            
            n_edges_this_node = n_edges_starting_from_node[node_idx]
            target_nodes = adjacencies[node_idx]
            
            for edge_idx, targ_node, edge_func in zip(range(n_edges_this_node), target_nodes, parametric_functions_for_edges[node_idx]):
                
                edge_flat_idx = get_flattened_edge_index(node_idx, edge_idx)

                edge_params = params_flattened[indices_params[edge_flat_idx]]  # Parameters for the parametric function of this edge
                
                # Start point of the edge
                edge_start = jnp.asarray(edge_func(jnp.atleast_1d(0), edge_params)).reshape(2)
                if node_idx < n_nodes-1:
                    node_pos = node_positions[node_idx]
                    dist_start = optax.safe_norm(edge_start - node_pos, 0.0)
                    dist_start = jnp.sqrt(dist_start**2 + smooth_abs_delta**2) - smooth_abs_delta
                else:
                    # If the edge starts at the domain wall, add as loss the distance of the edge start to the domain wall
                    dist_start = pdu.dist_to_rectangular_curve(edge_start, domain_bounds, smooth_domain_bounds_delta)
                    # Smoothing is already included in the dist_to_rectangular_curve function

                # End point of the edge:
                edge_end = jnp.asarray(edge_func(jnp.atleast_1d(1), edge_params)).reshape(2)
                if targ_node is not None:
                    targ_node_pos = node_positions[targ_node]
                    dist_end = optax.safe_norm(edge_end - targ_node_pos, 0.0)
                    dist_end = jnp.sqrt(dist_end**2 + smooth_abs_delta**2) - smooth_abs_delta
                else:
                    # Add as loss the distance of the edge end to the domain boundary, to ensure t=1 is near the domain boundary in this case
                    dist_end = pdu.dist_to_rectangular_curve(edge_end, domain_bounds, smooth_domain_bounds_delta)
                    # Smoothing is already included in the dist_to_rectangular_curve function
                
                if node_idx < n_nodes-1:
                    loss += weight_nodes * (dist_start + dist_end)
                else:
                    loss += (dist_start + dist_end)
            
            if node_idx < n_nodes-1:
                node_pos = node_positions[node_idx]
                # Add loss to keep nodes within the domain:
                loss += pdu.loss_for_outside_rectangle(node_pos, domain_bounds, epsilon_nodes_in_domain)

        # Loss to avoid intersections:
        delta_inters = 1e-2  # At about 10 times delta, g(t) is pretty much zero

        edge_points_cache = [None] * n_edges

        # Pre-compute edge samples once more for the following:
        t_samples = jnp.linspace(0, 1, n_sampling)
        for edge_flat_idx in range(n_edges):
            _edge_func = edge_funcs_flattened[edge_flat_idx]
            _edge_params = params_flattened[indices_params[edge_flat_idx]]
            _edge_points = jnp.stack(_edge_func(t_samples, _edge_params), axis=-1)
            edge_points_cache[edge_flat_idx] = _edge_points

        if loss_factor_for_length_of_edges:
            # Loss to make optimization more well-defined, by favoring edges with shorter length:
            for edge_flat_idx in range(n_edges):
                _edge_points = edge_points_cache[edge_flat_idx]
                # Compute length of the edge by summing distances between consecutive points:
                _length = jnp.sum(optax.safe_norm(_edge_points[1:] - _edge_points[:-1], 0.0, axis=-1))
                
                loss += loss_factor_for_length_of_edges * _length / n_edges


        def loss_for_pair_of_edges(edge_flat_idx1, edge_flat_idx2, which_ends_list):
            """which ends is a list of at most two elements.
            Each element is (0, 0) or (0, 1) or (1, 0) or (1, 1), indicating which ends of the two edges are connected to the same node (0 begin, 1 end).
            At most two elements since they could in principle meet at begin and end point.
            If they should never meet, the list is empty or None."""

            # Sample points on both edges:
            edge_points1 = edge_points_cache[edge_flat_idx1]
            edge_points2 = edge_points_cache[edge_flat_idx2]

            # Compute pairwise distances between points on the two edges:
            dists = optax.safe_norm(edge_points1[:, None, :] - edge_points2[None, :, :], 0.0, axis=-1)

            # Determine whether the edges are adjacent (share a node) or not:

            # Integrate g1(t1) g2(t2) f(dist) over t1 and t2, where g are wide functions nearly one except possibly near one or both endpoints.
            # f(x) = exp(-dist/delta)
            f = lambda x: jnp.exp(-x / delta_inters) / delta_inters  # normalized

            g_startSmall = lambda t: jax.nn.sigmoid((t-0.1) / delta_inters)
            g_endSmall = lambda t: 1 - jax.nn.sigmoid((t-0.9) / delta_inters)
            g_both_endsSmall = lambda t: jax.nn.sigmoid((t-0.1) / delta_inters) - jax.nn.sigmoid((t-0.9) / delta_inters)

            intersection_loss = 0.0

            t_samples = jnp.linspace(0, 1, n_sampling)

            # The following if/else branching is static

            if which_ends_list is None or len(which_ends_list) == 0:
                # If the edges are not adjacent, we want to avoid intersections anywhere along the edges. So we use g(t) = 1 for both edges.
                g1 = lambda t: jnp.ones_like(t)
                g2 = lambda t: jnp.ones_like(t)
                intersection_loss += jnp.sum(g1(t_samples[:, None]) * g2(t_samples[None, :]) * f(dists)) / (n_sampling ** 2)  # "Integrate" over t1 and t2
            else:
                # If the edges are adjacent, we want to avoid intersections except at the shared node. So we exclude a small region around the shared node from the loss.
                # This is done by setting g(t) to be zero near the endpoints of the edges that are connected to the same node.
                do_start1_small = False
                do_end1_small = False
                do_start2_small = False
                do_end2_small = False
                for which_ends in which_ends_list:  # Empty list case already handled, so this has at least one iteration.
                    e1, e2 = which_ends
                    if e1 == 0:
                        do_start1_small = True
                    elif e1 == 1:
                        do_end1_small = True
                    else:
                        raise SystemExit(f"Invalid which_ends value: {which_ends}. Must be (0,0), (0,1), (1,0), or (1,1).")
                    if e2 == 0:
                        do_start2_small = True
                    elif e2 == 1:
                        do_end2_small = True
                    else:
                        raise SystemExit(f"Invalid which_ends value: {which_ends}. Must be (0,0), (0,1), (1,0), or (1,1).")

                if do_start1_small and do_end1_small:
                    g1 = g_both_endsSmall
                elif do_start1_small:
                    g1 = g_startSmall
                elif do_end1_small:
                    g1 = g_endSmall
                else:
                    raise SystemExit(f"@Human: This should not happen.")

                if do_start2_small and do_end2_small:
                    g2 = g_both_endsSmall
                elif do_start2_small:
                    g2 = g_startSmall
                elif do_end2_small:
                    g2 = g_endSmall
                else:
                    raise SystemExit(f"@Human: This should not happen.")
                
                intersection_loss += jnp.sum(g1(t_samples[:, None]) * g2(t_samples[None, :]) * f(dists)) / (n_sampling ** 2) # "Integrate" over t1 and t2

            return intersection_loss
        

        for start_node1 in range(n_nodes):
            for edge_idx1 in range(n_edges_starting_from_node[start_node1]):
                targ_node1 = adjacencies[start_node1][edge_idx1]
                edge_flat_idx1 = get_flattened_edge_index(start_node1, edge_idx1)

                for start_node2 in range(n_nodes):
                    for edge_idx2 in range(n_edges_starting_from_node[start_node2]):
                        targ_node2 = adjacencies[start_node2][edge_idx2]
                        edge_flat_idx2 = get_flattened_edge_index(start_node2, edge_idx2)

                        if edge_flat_idx1 >= edge_flat_idx2:
                            continue  # Avoid double counting and self-pairs

                        # Determine which ends are shared between the two edges, if any:
                        # Edges that go to domain wall should not cross near the domain wall either, so if targ_node1 == targ_node2 == None, nothing is added to the which_ends_list.
                        which_ends_list = []
                        if start_node1 == start_node2 and start_node1 != n_nodes-1:  # If both edges start at the same node and it's not the domain wall
                            which_ends_list.append((0, 0))  # Both edges start at the same node
                        if targ_node1 is not None and targ_node1 == start_node2:
                            which_ends_list.append((1, 0))  # Edge 1 ends at the start of edge 2
                        if start_node1 == targ_node2:
                            which_ends_list.append((0, 1))  # Edge 1 starts at the end of edge 2
                        if targ_node1 is not None and targ_node1 == targ_node2:
                            which_ends_list.append((1, 1))  # Both edges end at the same node

                        loss += loss_for_pair_of_edges(edge_flat_idx1, edge_flat_idx2, which_ends_list) / (n_edges * (n_edges - 1) / 2)  # Normalize by total number of pairs of edges to keep the scale of the loss independent of the number of edges
        

        # Loss to keep the edges within the domain bounds (in particular the intermediate points of the edges, not just the endpoints):
        v_loss_for_outside_rectangle = jax.vmap(lambda point: pdu.loss_for_outside_rectangle(point, domain_bounds, epsilon_bdries_in_domain), in_axes=(0))
        for edge_idx_flat in range(n_edges):
            edge_points = edge_points_cache[edge_idx_flat][1:-1]  # Exclude first and last point, since they may be at the domain wall. This is not the case for all bdries, but that's fine since we have losses for the endpoints meeting at nodes anyway.
            
            _loss_add = jnp.sum(v_loss_for_outside_rectangle(edge_points)) / edge_points.shape[0]  

            loss += _loss_add / n_edges

        return loss
    
    if print_debug:
        loss_flattened = loss(params0_flattened, node_positions0)
        print("Initial loss:", loss_flattened)

    # Now optimizer loop to minimize the loss:
    params = params0_flattened

    optimizer = optax.adam(learning_rate)

    if nodes_movable:
        optim_params_init = {"params": params, "node_positions": node_positions0}

        def loss_wrapper(par_dict):
            return loss(par_dict["params"], par_dict["node_positions"])
    else:
        optim_params_init = {"params": params}

        def loss_wrapper(par_dict):
            return loss(par_dict["params"], node_positions0)
    
    loss_wrapper = jax.jit(loss_wrapper)

    opt_state = optimizer.init(optim_params_init)

    def single_step(carry, _):
        optim_params, opt_state = carry
        loss_value, grads = jax.value_and_grad(loss_wrapper)(optim_params)

        norm_grad = jnp.sqrt(sum([jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads)]))

        if clip_grad_norm is not None:
            scale = jnp.minimum(1.0, clip_grad_norm / (norm_grad + 1e-6))
            grads = jax.tree.map(lambda g: g * scale, grads)

            norm_grad = jnp.sqrt(sum([jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads)]))  # Recompute after clipping

        updates, opt_state = optimizer.update(grads, opt_state)
        optim_params = optax.apply_updates(optim_params, updates)
        return (optim_params, opt_state), (loss_value, optim_params, norm_grad)
    
    (optim_params, final_state), (loss_history, params_history, norm_grad_history) = jax.lax.scan(single_step, (optim_params_init, opt_state), None, length=n_steps)

    # Check for nan: if nan, agent most likely provided non-smooth function.
    if jnp.isnan(loss_history[-1]) or jnp.isnan(optim_params["params"]).any() or (nodes_movable and jnp.isnan(optim_params["node_positions"]).any()):
        print("@Human: NaN encountered during optimization. This is most likely due to the fact that the agent provided a non-smooth function for one of the edges. Check the code!")
        raise Exception("Optimization failed. Please ensure that all your parametric boundary functions are compatible with jax autodiff. Replace any non-smooth functions by their smooth approximations, or regularize them.")

    _final_loss = loss_wrapper(optim_params) # Not the same as loss_history[-1] since the last step is not included in the scan
    _final_norm_grad = jnp.sqrt(sum([jnp.sum(g**2) for g in jax.tree_util.tree_leaves(jax.grad(loss_wrapper)(optim_params))]))

    # Add by hand the _final_loss to the history, and add the initial params at the front of the params_history
    loss_history = jnp.append(loss_history, _final_loss)
    norm_grad_history = jnp.append(norm_grad_history, _final_norm_grad)

    params_history["params"] = jnp.vstack([params0_flattened, params_history["params"]])

    if nodes_movable:
        if n_nodes-1 > 0:
            params_history["node_positions"] = jnp.vstack([node_positions0[None, :, :], params_history["node_positions"]])
        else:
            params_history["node_positions"] = jnp.zeros((n_steps+1, 0, 2))  # No nodes to move, so just an empty array with the right shape
 
    # Take lowest loss encountered during optimization (sometimes the loss can jump up and not recover..)
    if not exclude_initial_guess:
        best_idx = jnp.argmin(loss_history)
    else:
        best_idx = jnp.argmin(loss_history[1:]) + 1

    best_params = jax.tree.map(
        lambda x: x[best_idx],
        params_history,
    ) 
    best_loss = loss_history[best_idx]

    if print_debug:
        print("Best loss during optimization:", best_loss)
        print("Final loss:", loss_history[-1])
        print("gradient at the end:", jax.grad(loss_wrapper)(optim_params))
        print("Gradient at the best parameters:", jax.grad(loss_wrapper)(best_params))
        plt.figure(figsize=(6, 4))
        plt.title("Loss history during optimization.\nThis image is not seen by the agent.")
        plt.plot(loss_history)
        plt.show()

    if take_lowest_loss_during_opt:
        optim_params = best_params
        if print_debug:
            print("Using parameters with lowest loss during optimization.")
    else:
        best_loss = loss_history[-1]
        # Here, optim_params is already the final parameters after the last optimization step

    best_idx = int(best_idx)  # From jnp scalar to python int, for convenient use and logging outside of this function.

    # True only if the returned result IS the initial guess, i.e. the optimization never improved on it.
    # Requires take_lowest_loss_during_opt, since otherwise the returned result is the last step regardless of best_idx.
    initial_guess_was_best = bool(take_lowest_loss_during_opt and best_idx == 0)
    if print_debug and initial_guess_was_best:
        print("@Human: The initial guess had the lowest loss of the whole optimization, so the returned result is the initial guess itself.")

    # Re stack params into the original structure:
    params_restacked = []
    for node in range(n_nodes):
        n_edges_this_node = n_edges_starting_from_node[node]
        params_node = []
        for edge_idx in range(n_edges_this_node):
            edge_flat_idx = get_flattened_edge_index(node, edge_idx)
            edge_params = optim_params["params"][masks_for_parameters[edge_flat_idx]]
            params_node.append(edge_params)
        params_restacked.append(params_node)
    
    if nodes_movable:
        node_positions_final = optim_params["node_positions"]
    else:
        node_positions_final = node_positions0
    
    if print_debug:
        print("\nFinal parameters (re-stacked):\n", params_restacked, "\n\n")

    # Sample around minimum for uncertainty estimation -----------------------------------------------------
    theta_star_flat, unflatten = ravel_pytree(optim_params)  # theta_star_flat is the optimal parameters flattened into a 1D array

    def loss_wrapper_flat(theta_flat):
        return loss_wrapper(unflatten(theta_flat))
    
    loss_wrapper_flat = jax.jit(loss_wrapper_flat)

    # Number of parameters of this optimization:
    n_pars_total = theta_star_flat.shape[0]

    hessian_fn = jax.jit(jax.hessian(loss_wrapper_flat))
    H = hessian_fn(theta_star_flat)  # Hessian at found minimum
    H = 0.5 * (H + H.T)  # Eliminate numerical asymmetry
    w, V = jnp.linalg.eigh(H)

    if print_debug:
        print("Eigenvalues of the Hessian at the minimum before fixing negatives and flooring small positives:")
        print(w)
        print("Most important parameters for each direction (sorted by absolute value of the eigenvalues):")
        for vec in V.T:
            idxs_sorted = jnp.argsort(jnp.abs(vec))[::-1]
            print(idxs_sorted[:10])
            print("vector:", vec)
    
    # Get samples for an uncertainty estimation of the optimization result in the following.

    if w.max() > 0 and do_sampling:  # There must be at least one positive eigenvalue, otherwise we cannot even regularize by setting the negative ones to the max positive one.

        # The following corresponds to, on average, one wrongly classified point per edge.
        # This works okay since in practice, most samples will distribute the wrong points on the different edges
        max_additional_loss = epsilon1 * np.log(2) / points.shape[0] * n_phases * n_edges * factor_add_loss
        found_minimum_loss = best_loss

        # Adjust for the fact that the hessian is not positive definite here in general, since the perfect (local) minimum is not found precisely enough
        if fix_illconditioned:
            w_safe = jnp.where(w <= 0, w.max(), w)
        else:
            w_safe = w
        
        if hard_floor:  # if non-zero hard_floor is given. Default is no hard floor.
            w_safe = jnp.maximum(w_safe, hard_floor)


        # Initial scaling guess for the sampling, based on the curvature of the loss landscape at the minimum and the desired sample temperature.
        scaling = jnp.sqrt(sample_temperature / w_safe) # shape (n_pars_total,)

        if print_debug:
            print("Starting scaling for uncertainty sampling.")
            print("Before, the length scales were:\n", k_sigmas_for_uncertainty * scaling)
        
        # Correct up to a factor of 2 in each direction for the "new scaling":
        new_w = []
        factors = []
        for i in range(n_pars_total):
            max_delta_from_hessian = k_sigmas_for_uncertainty * scaling[i] * V[:, i]  # shape (n_pars_total,)
            factor = pdu.get_bound_for_direction(loss_wrapper_flat, theta_star_flat, max_delta_from_hessian, found_minimum_loss, max_additional_loss, n_steps=200)
            factors.append(factor)
            new_lambda = w_safe[i] / factor ** 2
            new_w.append(new_lambda)
        new_scaling = jnp.sqrt(sample_temperature / jnp.array(new_w))

        if print_debug:
            print("Finished, if rescaling desired, multiply above length scales by:\n", np.array(factors))
            print()

        key = jax.random.PRNGKey(42)
        n_pars_total = theta_star_flat.shape[0]  # Total number of parameters (including node position coordinates if nodes are movable)

        # We try three different things, and take in order of preference the gaussian-inspired ellipse, and then the fully resampled ellipse.
        big_scaling = jnp.where(scaling > new_scaling, scaling, new_scaling)  # Only take bigger ellipse, not smaller.
        gaussian_scaling = scaling  # The original
        # new_scaling is the one where also smaller scalings are allowed. This is the last resort since some combinations of the principal curvature directions can be under-represented in this case.

        n_samples_tries = []
        sample_dicts_tries = []
        losses_of_samples_tries = []
        n_enough_samples = n_samples_uncertainty / 4

        for scaling_to_try in [gaussian_scaling, big_scaling, new_scaling]:
            sample_dicts_try, losses_of_samples_try = pdu.get_uniform_samples_loop(
                loss_wrapper_flat,
                unflatten,
                n_samples_uncertainty,
                key,
                n_pars_total,
                scaling_to_try,
                V,
                theta_star_flat,
                found_minimum_loss,
                max_additional_loss,
                min(500, max(int(5e5 / points.shape[0]), 1)),
                max_iterations=50,
                k=k_sigmas_for_uncertainty,
                print_debug=print_debug
            )
            n_samples_try = len(sample_dicts_try)
            n_samples_tries.append(n_samples_try)
            sample_dicts_tries.append(sample_dicts_try)
            losses_of_samples_tries.append(losses_of_samples_try)
            if n_samples_try >= n_enough_samples:
                break  # Break early if we already have enough samples.

        # Choose the first or second option if some arbitrary portion of the desired number of samples is obtained, otherwise go with the one that gives the most samples
        if n_samples_tries[0] >= n_enough_samples:
            sample_dicts = sample_dicts_tries[0]
            losses_of_samples = losses_of_samples_tries[0]
            scaling_used = "gaussianScalingUsedForUnc"
            if print_debug:
                print(f"\nUsing the gaussian scaling, which gave {n_samples_tries[0]} samples.")
        elif n_samples_tries[1] >= n_enough_samples:  # This case does not happen currently, since we prefer the Gaussian-inspired scaling.
            sample_dicts = sample_dicts_tries[1]
            losses_of_samples = losses_of_samples_tries[1]
            scaling_used = "bigScalingUsedForUnc"
            if print_debug:
                print(f"\nUsing the big scaling, which gave {n_samples_tries[1]} samples.")
        else:
            idx_most_samples = np.argmax(np.asarray(n_samples_tries))
            sample_dicts = sample_dicts_tries[idx_most_samples]
            losses_of_samples = losses_of_samples_tries[idx_most_samples]
            scaling_used = "newScalingUsedForUnc"
            if print_debug:
                print(f"\nUsing the new scaling, which gave {n_samples_tries[idx_most_samples]} samples.")

        n_samples_final = len(sample_dicts)

        if n_samples_final > 0:
            # Restack for each sample as well:
            restacked_sample_dicts = []
            for sample_idx in range(len(sample_dicts)):
                sample_params_restacked = []
                for node in range(n_nodes):
                    n_edges_this_node = n_edges_starting_from_node[node]
                    params_node = []
                    for edge_idx in range(n_edges_this_node):
                        edge_flat_idx = get_flattened_edge_index(node, edge_idx)
                        edge_params = sample_dicts[sample_idx]["params"][masks_for_parameters[edge_flat_idx]]
                        params_node.append(edge_params)
                    sample_params_restacked.append(params_node)
                restacked_sample_dicts.append({"params": sample_params_restacked, "node_positions": sample_dicts[sample_idx]["node_positions"] if nodes_movable else node_positions0})
            

            # Compute covariances of the nodes positions:
            sample_node_positions = np.array([sample_dict["node_positions"] for sample_dict in sample_dicts])  # Shape (n_samples_uncertainty, n_nodes-1, 2)

            node_covariances = []
            for i in range(n_nodes-1):
                cov = np.cov(sample_node_positions[:, i, :].T)
                node_covariances.append(cov)
            
            # Plot histogram of the sampled losses for logging/debugging.
            # NOTE: Potentially also do this in the interface for logging purposes.
            if print_debug:
                plt.figure(figsize=(10, 6))
                plt.hist(losses_of_samples, bins=30)
                plt.axvline(found_minimum_loss, color='red', linestyle='dashed', linewidth=2, label='Found minimum loss')
                plt.axvline(found_minimum_loss + max_additional_loss, color='orange', linestyle='dashed', linewidth=2, label='Maximum additional loss for uncertainty samples')
                plt.legend()
                plt.xlabel("Loss of samples")
                plt.ylabel("Count")
                plt.title("Distribution of losses of the uncertainty samples")
                plt.show()
        
        else:
            restacked_sample_dicts = None
            node_covariances = None
            losses_of_samples = None
            scaling_used = "NoUncertaintyBecauseNoSamplesFound"
            if print_debug:
                print("@Human: No samples found within the desired loss range, skipping uncertainty estimation.")
        
    else:
        restacked_sample_dicts = None
        node_covariances = None
        losses_of_samples = None
        scaling_used = "NoUncertaintyBecauseNoPositiveEigenvalue" if w.max() <= 0 else "NoUncertaintyBecauseDoSamplingFalse"
        if print_debug and w.max() <= 0:
            print("@Human:No positive eigenvalue of the Hessian at the minimum, skipping uncertainty estimation.")
        elif print_debug and not do_sampling:
            print("@Human: do_sampling is set to False, skipping uncertainty estimation.")
    
    # -----------------------------------------------------------------------------------------------
    

    # Compute correctness w.r.t. the given labeled points, and phase_label_func with the final parameters:
    n_correct, n_total, percentage_correct, v_phase_label_func, phase_label_func, wrongly_classified_points, distances_to_relevant_edges = pdu.compute_correctness(
        adjacencies, phases_left, phases_right, parametric_functions_for_edges, points, points_labels, params_restacked, node_positions_final, n_sampling=n_sampling, epsilon_ring_MCPs=epsilon_ring, do_set_margin_neg_if_closest_edge_not_relevant=do_set_margin_neg_if_closest_edge_not_relevant
    )

    # The corresponding quantities for the initial parameters (percentage_correct_init, v_phase_label_func_init,
    # wrongly_classified_points_init, distances_to_relevant_edges_init) were already computed at the top of this function.


    # Additional info for debugging:
    if not debug_return:
        return params_restacked, node_positions_final, loss_history, n_correct, n_total, percentage_correct, v_phase_label_func, restacked_sample_dicts, node_covariances, losses_of_samples, wrongly_classified_points, scaling_used, distances_to_relevant_edges, distances_to_relevant_edges_init,\
            percentage_correct_init, wrongly_classified_points_init, v_phase_label_func_init, allegedly_wrong_right_left_edges, best_idx, initial_guess_was_best
    else:
        return params_restacked, node_positions_final, loss_history, n_correct, n_total, percentage_correct, v_phase_label_func, restacked_sample_dicts, node_covariances, losses_of_samples, wrongly_classified_points, scaling_used, distances_to_relevant_edges, distances_to_relevant_edges_init, \
            percentage_correct_init, wrongly_classified_points_init, v_phase_label_func_init, allegedly_wrong_right_left_edges, best_idx, initial_guess_was_best,\
            w, V, H, theta_star_flat, unflatten, loss_wrapper_flat, n_pars_total, get_flattened_edge_index, masks_for_parameters, params_history, norm_grad_history


def automated_segmentation_fitting(_fields:dict, domain_bounds:str, adjacencies:str, phases_left:str, phases_right:str,
                                   bdry_funcs:str, points:str, points_labels:str, params0:str, MCP_positions0:str,
                                   bdry_points:str="", bdry_points_weights:str=""):
    """[This tool runs an automatic segmentation fitting procedure, which finds the best fitting phase boundaries and multicritical point positions in the 2D parameter space. This is based on phase-labeled points that you provide, together with parametric functional forms for the phase boundaries.]

    This tool automatically fits the parameters of the boundary functions, and the multicritical point (MCP) positions, to best segment the given labeled points, while ensuring the MCPs are at the start/end of the boundaries.
    In general, try incorporating parameters into the boundary functions that allow tuning of the start and end point to ensure good fitting.
    Please provide good initial conditions to ensure the finding of a good fit.

    In essence, you provide both an underlying graph structure for the phase diagram, and labeled points that the segmentation should fit according to the graph structure.
    You can optionally also provide additional points that should be *precisely ON the boundaries* - together with weights encoding your confidence in the position of each boundary point - and the fitting accounts for that as well.
    Provide only boundary points that you interpolated using physical reasoning, or in regions where you lacked experiment budget.

    To use this tool, you must decide on a fixed number N>=0 of multicritical points (MCPs) within a fixed rectangular domain in parameter space.
    These MCPs are indexed from 0 to N-1 if N>0. All your given boundaries must either go from MCP to MCP, OR from MCP to domain wall or vice-versa, OR from domain wall to domain wall.
    Of course, there could be no MCP at all, in which case N=0 and all boundaries must go from domain wall to domain wall.

    All inputs to this tool are given as strings of Python code, which can access any previously saved variables or functions and can use np (numpy), jnp (jax.numpy), and jax.
    You must set the variables adjacencies, phases_left, phases_right, bdry_funcs, domain_bounds, points, points_labels, params0, and MCP_positions0 in your respective code strings of the same name, and can optionally also do so for bdry_points and bdry_points_weights.
    These different strings are executed SEPARATELY. Any variables you define for the first time in one string will NOT be accessible in the other strings.

    You must define:
    - domain_bounds as a tuple (A_min, A_max, B_min, B_max) defining the rectangular domain in parameter space where the segmentation is performed.
    - adjacencies: list of length N+1. The i-th element is a list of length [#boundaries starting at the i-th MCP] for i < N. The N-th element is a list of length [#boundaries starting anywhere on the domain wall].
      The elements of these inner lists are integers indexing the target MCP of each boundary, or None if the boundary ends at the domain wall.
    - phases_left and phases_right: lists of the same shape as adjacencies, where each innermost element encodes the desired phase label on the left and right side of the corresponding boundary, respectively (as seen from traveling along the boundary in the correct direction).
      BE VERY CAREFUL WITH THE LABELING OF THE PHASES AND THE LEFT/RIGHT SIDES, AS THIS IS VERY IMPORTANT FOR THE FITTING PROCEDURE TO WORK PROPERLY! The tool will try to fit the boundaries such that the points with a given phase label are on the correct side of the boundary, so if you mix up the left and right sides or the phase labels, you will get a very bad fit.
      Again: the "left" and "right" sides are defined as seen from traveling along the boundary in the direction of t=0 towards t=1!
      The phases are encoded as integers starting from 0.
    - bdry_funcs: list of the same shape as adjacencies, where each innermost element is a *standalone* Python function defining a map (t, params) -> (A(t, params), B(t, params)) for t in [0, 1], which gives the parametric form of the corresponding boundary.
      If the boundary starts at an MCP, t=0 corresponds to the start MCP. If the boundary ends at an MCP, t=1 corresponds to the target MCP.
      If the boundary starts on the domain wall, t=0 corresponds to the domain wall. If the boundary ends on the domain wall, t=1 corresponds to the domain wall.
      params is a 1D array of shape (k,) where k>=1 is the number of parameters for this boundary function.
      Each of these functions *MUST IMPERATIVELY BE SMOOTH AND vectorizable* over t and in general be *compatible with jax operations*. However, do not stack A(t) and B(t) together, simply return them as a tuple.
      You only have access to np (numpy) and jnp (jax.numpy) in these functions!        
      You must define all these functions in your code string (or retrieve previously saved functions), and also unite them in this list in the correct order.
    - points: array of shape (..., 2), giving the coordinates of the points in parameter space for which you have provided phase labels.
    - points_labels: array of shape points.shape[:-1], giving the integer phase label for each of these points.
    - params0: list of the same shape as adjacencies, where each innermost element is a 1D array or list, giving the initial guess for the parameters of the corresponding boundary function.
    - MCP_positions0: array of shape (N, 2), giving the initial guess for the positions of the N MCPs in parameter space.

    You can also define, if desired:
    - bdry_points: list of the same shape as adjacencies, where each innermost element is an array of shape (..., 2) giving the coordinates of points that should be on the corresponding boundary.
    - bdry_points_weights: list of the same shape as adjacencies, where each innermost element is an array of shape (...) with entries between 0 and 1. This must be used to provide a weight for each boundary point (range from 0 for no weight to 1 for full weight), encoding your confidence in the position of each boundary point.
    If you do not wish to provide any boundary points, simply leave the corresponding code strings empty. If you want to provide boundary points for some edges but not others, set empty arrays of shape (0, 2) for the latter, and an empty corresponding weight array.

    Among other things, this tool returns the fitted parameters and MCP positions, as well as the percentage of correctly classified provided points according to the fitted segmentation.
    You also get a colored plot of the fitted segmentation over the labeled points, which you can inspect for qualitative evaluation of the fit result.
    If possible, this plot also shows an overlaid gray-ish uncertainty region for the boundaries, indicating where more points are needed to improve the fit.
    A "phase labeling function" is also provided, which takes as input any (reasonable) number of points in parameter space as a jnp array of shape (#points, 2) and returns the predicted phase labels for these points (shape (#points,)) according to the fitted segmentation, which you can use (in execute_code) for future predictions on new points or to evaluate the segmentation further.

    Args:
        domain_bounds: the code defining the variable domain_bounds (as described above).
        adjacencies: the code defining the variable adjacencies (as described above).
        phases_left: the code defining the variable phases_left (as described above).
        phases_right: the code defining the variable phases_right (as described above).
        bdry_funcs: the code defining the variable bdry_funcs (as described above).
        points: the code defining the variable points (as described above).
        points_labels: the code defining the variable points_labels (as described above).
        params0: the code defining the variable params0 (as described above).
        MCP_positions0: the code defining the variable MCP_positions0 (as described above).
        bdry_points: (optional) the code defining the variable bdry_points (as described above).
        bdry_points_weights: (optional) the code defining the variable bdry_points_weights (as described above).

    Returns:
        fitted_params: list of the fitted parameters for the boundary functions, in the same shape as params0.
        fitted_MCP_positions: the fitted positions of the MCPs, array of shape (N, 2).
        bdry_funcs: the boundary functions as you defined them, for future re-use.
        initial_conditions_plot: a colored plot of your provided initial conditions.
        result_plot: a colored plot of the fitted segmentation over the labeled points, which you can directly look at and compare with the initial conditions.
        percentage_correct_initial_guess: the percentage of your provided points that are correctly classified by your provided initial segmentation.
        percentage_correct_fit: the percentage of your provided points that are correctly classified by the fitted segmentation.
        wrongly_classified_points_initial_guess: the points that are incorrectly classified by your provided initial segmentation, as an array of shape (#wrongly classified points, 2).
        wrongly_classified_points_fit: the points that are incorrectly classified by the fitted segmentation, as an array of shape (#wrongly classified points, 2).
        distances_to_phase_boundary_initial_guess: the signed distances of your provided points to the closest relevant phase boundary of your provided initial segmentation, as an array of shape points.shape[:-1]. If negative, the point is on the wrong side of the boundary. Use this to spot outliers that you might have labeled wrongly, which you should remove or correct.
        distances_to_phase_boundary_fit: the signed distances of your provided points to the closest relevant phase boundary of the fitted segmentation, as an array of shape points.shape[:-1]. If negative, the point is on the wrong side of the boundary.
        phase_label_func_fit: the phase labeling function according to the fitted segmentation (input: array of shape (#points, 2), output: array of shape (#points,)).
        info: a message indicating whether an overlaid uncertainty estimation is shown in the plot or not.
        message: a message indicating whether your inputted graph structure is likely consistent."""

    global CALL_n
    CALL_n += 1

    inputs_to_this_tool_for_logging = {
        "domain_bounds": domain_bounds,
        "adjacencies": adjacencies,
        "phases_left": phases_left,
        "phases_right": phases_right,
        "bdry_funcs": bdry_funcs,
        "points": points,
        "points_labels": points_labels,
        "params0": params0,
        "MCP_positions0": MCP_positions0,
        "bdry_points": bdry_points,
        "bdry_points_weights": bdry_points_weights
    }

    # Save input of this call for logging purposes.
    _fields[f"segtool_call{CALL_n}_string_inputs_{pwl.pw}"] = inputs_to_this_tool_for_logging

    res_dict = {}

    if bdry_points.strip() != "":
        if bdry_points_weights.strip() == "":
            raise Exception("You provided boundary points but did not provide weights for them.")
        flag_bdry_points = True

        var_names = ["adjacencies", "phases_left", "phases_right", "bdry_funcs", "domain_bounds", "points", "points_labels", "params0", "MCP_positions0", "bdry_points", "bdry_points_weights"]
        variables = [adjacencies, phases_left, phases_right, bdry_funcs, domain_bounds, points, points_labels, params0, MCP_positions0, bdry_points, bdry_points_weights]
        types_to_check = [list, list, list, list, tuple, None, None, list, None, list, list]
    else:  # If no boundary points are given, the input can be left blank
        var_names = ["adjacencies", "phases_left", "phases_right", "bdry_funcs", "domain_bounds", "points", "points_labels", "params0", "MCP_positions0"]
        variables = [adjacencies, phases_left, phases_right, bdry_funcs, domain_bounds, points, points_labels, params0, MCP_positions0]
        types_to_check = [list, list, list, list, tuple, None, None, list, None]
        res_dict["bdry_points"] = None
        res_dict["bdry_points_weights"] = None
        flag_bdry_points = False

    # Retrieving info from input:
    for var_name, var, type_to_check in zip(var_names, variables, types_to_check):
        global_dict = _fields | {"np": np, "jnp": jnp, "jax": jax, var_name: None}
        try:
            exec_with_error_line(var, global_dict)
        except Exception as e:
            raise Exception(f"Error in your input string for {var_name}: {e.__class__.__name__}:{e}") from None
        
        if global_dict[var_name] is None:
            raise Exception(f"Error: you did not set {var_name} in your code.")
        
        if type_to_check is not None and not isinstance(global_dict[var_name], type_to_check):
            raise Exception(f"Error: your defined variable {var_name} must be of type {type_to_check}, but it is of type {type(global_dict[var_name])}.")

        res_dict[var_name] = global_dict[var_name]

    # Flattening points and points_labels to the shape (#points, 2) and (#points,), respectively, if they are not already in that shape:
    try:
        flattened_points = jnp.asarray(res_dict["points"]).reshape(-1, 2)  # (#points, 2)
        flattened_points_labels = jnp.asarray(res_dict["points_labels"]).reshape(-1)  # (#points,)
        node_positions0_jnp = jnp.asarray(res_dict["MCP_positions0"])  # (#nodes, 2)
    except Exception as e:
        print(f"@Human: Error while flattening points, points_labels, or MCP_positions0: {e.__class__.__name__}:{e}")
        raise ValueError(f"Error: Could not convert at least one of points, points_labels, or MCP_positions0 to arrays. Check your input.")

    # Some tests for compatibility, but cannot catch everything:
    if flattened_points.shape[0] == 0:
        raise ValueError("You must provide at least one point with a label.")
    
    max_points_allowed = 5000
    if flattened_points.shape[0] > max_points_allowed:
        raise ValueError(f"You provided {flattened_points.shape[0]} points, which is too many. Please provide no more than {max_points_allowed} points.")

    # If node_positions0_jnp has shape (2,), convert to shape (1,2). If it's an empty array of the wrong shape, convert to shape (0, 2).
    if node_positions0_jnp.ndim == 1 and node_positions0_jnp.shape[0] == 0:
        node_positions0_jnp = node_positions0_jnp.reshape(0, 2)
    elif node_positions0_jnp.ndim == 1 and node_positions0_jnp.shape[0] == 2:
        node_positions0_jnp = node_positions0_jnp.reshape(1, 2)
    elif node_positions0_jnp.ndim != 2 or node_positions0_jnp.shape[1] != 2:
        raise ValueError(f"MCP_positions0 must be an array of shape (N, 2), where N is the number of MCPs. You provided an array of shape {node_positions0_jnp.shape}.")

    N = node_positions0_jnp.shape[0]
    if len(res_dict["adjacencies"]) != N + 1:
        raise ValueError(f"The length of adjacencies must be N+1, where N is the number of MCPs (the shape[0] of MCP_positions0). The MCP_positions0.shape[0] is {N}, but the length of adjacencies is {len(res_dict['adjacencies'])}.")
    if len(res_dict["phases_left"]) != N + 1:
        raise ValueError(f"The length of phases_left must be N+1, where N is the number of MCPs (the shape[0] of MCP_positions0). The MCP_positions0.shape[0] is {N}, but the length of phases_left is {len(res_dict['phases_left'])}.")
    if len(res_dict["phases_right"]) != N + 1:
        raise ValueError(f"The length of phases_right must be N+1, where N is the number of MCPs (the shape[0] of MCP_positions0). The MCP_positions0.shape[0] is {N}, but the length of phases_right is {len(res_dict['phases_right'])}.")
    if len(res_dict["bdry_funcs"]) != N + 1:
        raise ValueError(f"The length of bdry_funcs must be N+1, where N is the number of MCPs (the shape[0] of MCP_positions0). The MCP_positions0.shape[0] is {N}, but the length of bdry_funcs is {len(res_dict['bdry_funcs'])}.")
    if len(res_dict["params0"]) != N + 1:
        raise ValueError(f"The length of params0 must be N+1, where N is the number of MCPs (the shape[0] of MCP_positions0). The MCP_positions0.shape[0] is {N}, but the length of params0 is {len(res_dict['params0'])}.")
    if flag_bdry_points and len(res_dict["bdry_points"]) != N + 1:
        raise ValueError(f"The length of bdry_points must be N+1, where N is the number of MCPs (the shape[0] of MCP_positions0). The MCP_positions0.shape[0] is {N}, but the length of bdry_points is {len(res_dict['bdry_points'])}.")
    if flag_bdry_points and len(res_dict["bdry_points_weights"]) != N + 1:
        raise ValueError(f"The length of bdry_points_weights must be N+1, where N is the number of MCPs (the shape[0] of MCP_positions0). The MCP_positions0.shape[0] is {N}, but the length of bdry_points_weights is {len(res_dict['bdry_points_weights'])}.")
    if flattened_points.shape[1] != 2:
        raise ValueError(f"The points array must have shape (..., 2), but after flattening it has shape {flattened_points.shape}.")
    if flattened_points_labels.shape[0] != flattened_points.shape[0]:
        raise ValueError(f"The points_labels array must have the same number of labels as there are points in the points array. After flattening, points has shape {flattened_points.shape} and points_labels has shape {flattened_points_labels.shape}.")

    # --------------------------------------------------
    def checking_identical_list_structure(list1, list2):
        """The final depth searched is determined by when the elements of list1 or list2 are no longer lists.
        Return true once the first non-list element is reached."""
        if len(list1) != len(list2):
            return False
        
        for elem1, elem2 in zip(list1, list2):
            if isinstance(elem1, list) and isinstance(elem2, list):
                if not checking_identical_list_structure(elem1, elem2):
                    return False
        return True  # Return true here also if only one is a list since the innermost elements can be lists as well (params0 for example)


    def checking_identical_list_structure_STRICT(a, b):
        if isinstance(a, list) != isinstance(b, list):
            return False  # Only one nested, one not
        if not isinstance(a, list):
            return True  # None of the two are lists.
        if len(a) != len(b):
            return False
        return all(checking_identical_list_structure_STRICT(x, y) for x, y in zip(a, b))
    # --------------------------------------------------
    
    # Checking that the lists have same structure:
    list1 = res_dict["adjacencies"]
    if flag_bdry_points:
        second_lists_keys = ["phases_left", "phases_right", "bdry_funcs", "params0", "bdry_points", "bdry_points_weights"]
        strict_check = [True, True, True, False, False, False]
    else:
        second_lists_keys = ["phases_left", "phases_right", "bdry_funcs", "params0"]
        strict_check = [True, True, True, False]

    for key, do_strict in zip(second_lists_keys, strict_check):
        list2 = res_dict[key]
        if do_strict:
            if not checking_identical_list_structure_STRICT(list1, list2):
                raise ValueError(f"The nested list structure of {key} is not the same as the structure of adjacencies. Check your input.")
        else:
            if not checking_identical_list_structure(list1, list2):
                raise ValueError(f"The nested list structure of {key} is not the same as the structure of adjacencies. Check your input.")
    # --------------------------------------------------------------

    # Check that every phase label used in points_labels actually appears in the graph structure.
    phase_labels_in_graph = set()
    for node_phases in list(res_dict["phases_left"]) + list(res_dict["phases_right"]):
        for phase_label in node_phases:
            phase_labels_in_graph.add(int(phase_label))

    point_labels_present = set(int(lbl) for lbl in jnp.unique(flattened_points_labels))
    invalid_point_labels = sorted(point_labels_present - phase_labels_in_graph)
    if invalid_point_labels:
        raise ValueError(
            f"The following phase labels appear in points_labels but not in any of phases_left/phases_right: "
            f"{invalid_point_labels} (labels present in the graph structure: {sorted(phase_labels_in_graph)}). "
            f"Every phase that your points can belong to must border at least one boundary, so its integer label must "
            f"also appear in phases_left and/or phases_right. Make sure the phases are encoded as integers 0, 1, ... "
            f"and that each label used for a point is also used in the graph structure."
        )
    # --------------------------------------------------------------

    # Convert bdry_points and bdry_points_weights to None if bdry_points is an empty nested list:
    do_set_to_None = True
    if flag_bdry_points:  # If bdry_points is given (otherwise None already)
        try:
            for edges in res_dict["bdry_points"]:
                for pts in edges:
                    if len(pts) > 0:
                        do_set_to_None = False
                        break
                if not do_set_to_None:
                    break
        except Exception as e:
            print(f"@Human: Error while checking bdry_points for emptiness: {e.__class__.__name__}:{e}")
            raise ValueError(f"Error in reading bdry_points. Please check your definition.") from None

    class params0Problem(Exception):
        pass

    # Test all the functions and parameters once: ---------------------------------
    try:
        for node_idx in range(len(res_dict["bdry_funcs"])):
            t_sweep = jnp.linspace(0, 1, 10)
            for edge_idx, func in enumerate(res_dict["bdry_funcs"][node_idx]):
                try:
                    test_params = jnp.asarray(res_dict["params0"][node_idx][edge_idx])
                except Exception:
                    # This gets caught here internally and handled below (re-raised with appropriate message).
                    raise params0Problem(f"Error while converting params0 for node index {node_idx} and edge index {edge_idx} to an array. Please check your definition for params0.")
                
                # Test function:
                func(t_sweep, test_params)
    
    except params0Problem as de:
        print(f"@Human: {de}")
        raise Exception(str(de)) from None

    except Exception as e:
        print(f"@Human: Error in bdry func is: {e.__class__.__name__}:{e}")
        raise Exception(f"Your function at node index {node_idx} and edge index {edge_idx} raised an error when called with t=jnp.linspace(0, 1, 10) and the initial parameters: [{e.__class__.__name__}:{e}]. Please check your function definitions. Remember that they must be vectorizable over t, and compatible with jax operations (jitt-able!).") from None
    # --------------------------------------------------------------

    if flag_bdry_points and do_set_to_None:
        print("Debug info: Setting bdry_points and bdry_points_weights to None since they were given as empty lists.")
        res_dict["bdry_points"] = None
        res_dict["bdry_points_weights"] = None


    print("Successfully read and checked input variables. Now processing and running the fitting procedure...", flush=True)
    # Running the segmentation tool
    fitted_params, fitted_node_positions, loss_history, n_correct, n_total, percentage_correct, v_phase_label_func, sample_dicts, node_covariances, losses_for_samples, wrongly_classified_points, scaling_used, distances_to_relevant_edges,\
            distances_to_relevant_edges_init, percentage_correct_init, wrongly_classified_points_init, v_phase_label_func_init, allegedly_wrong_right_left_edges, best_idx, initial_guess_was_best  = segmentation_2D(
        res_dict["adjacencies"], res_dict["phases_left"], res_dict["phases_right"], res_dict["bdry_funcs"], flattened_points, flattened_points_labels,
        res_dict["params0"], node_positions0_jnp, res_dict["domain_bounds"], print_debug=True, bdry_points=res_dict["bdry_points"], bdry_points_weights=res_dict["bdry_points_weights"]
        )
    
    # Rename from v_phase_label_func to phase_label_func to not confuse the agent.
    v_phase_label_func.__name__ = "phase_label_func_fit"
    
    # Save fitting initial condition and result for human:
    if FOLDER is not None and isinstance(FOLDER, str) and FOLDER != "":
        folder = FOLDER + "/SegmentationCalls"
        os.makedirs(folder, exist_ok=True)
    else:
        folder = None
        
    # Initial conditions:
    fig, ax, img_initial_conditions = pdu.plot_2D_diagram_from_boundary_functions(
        res_dict["domain_bounds"], res_dict["bdry_funcs"], res_dict["params0"], node_positions0_jnp, show=False, title=f"Initial conditions",
        points=flattened_points, points_labels=flattened_points_labels, bdry_points=res_dict["bdry_points"], bdry_points_weights=res_dict["bdry_points_weights"],
        set_alpha_to_one_in_legend=True, do_color_the_phases=True,  # When the init conditions are bad, this could be misleading if the colors are then also badly segmented.
        v_phase_label_func_for_coloring=v_phase_label_func_init
    )
    pdu.safe_savefig(folder, f"call_{CALL_n}_initial_conditions.pdf", fig)
    # plt.show()  # Commented out here since this tool image is shown when returned to the agent anyway.

    # Fitting results:
    fig, ax, img_result = pdu.plot_2D_diagram_from_boundary_functions(
        res_dict["domain_bounds"], res_dict["bdry_funcs"], fitted_params, fitted_node_positions, show=False, title=f"Fitting result",
        points=flattened_points, points_labels=flattened_points_labels, bdry_points=res_dict["bdry_points"], bdry_points_weights=res_dict["bdry_points_weights"],
        set_alpha_to_one_in_legend=True, do_color_the_phases=True, sample_dicts=sample_dicts, node_covariances=node_covariances if SHOW_MCP_COVARIANCES else None,
        v_phase_label_func_for_coloring=v_phase_label_func
    )
    pdu.safe_savefig(folder, f"call_{CALL_n}_fitting_result_{scaling_used}.pdf", fig)
    # plt.show()  # Commented out here since this tool image is shown when returned to the agent anyway.

    # Loss history, once normal and once in log scale:
    fig, ax = plt.subplots(2, figsize=(10, 10), sharex=True)
    ax[0].plot(loss_history)
    ax[0].set_ylabel("Loss")
    ax[0].set_title(f"Loss history during fitting - Call {CALL_n}\nThis image is not seen by the agent.")
    ax[1].plot(loss_history)
    ax[1].set_xlabel("Iteration")
    ax[1].set_ylabel("Loss")
    ax[1].set_yscale("log")
    fig.tight_layout()
    
    pdu.safe_savefig(folder, f"call_{CALL_n}_loss_history.pdf", fig)
    plt.show()

    plt.close('all')

    if sample_dicts is None:
        info_message = "No uncertainty estimation is shown in the plot."
    else:
        info_message = "The gray-ish region around the boundaries in the plot indicates an uncertainty estimation for the boundary positions. If you do not see any, the fit is very tight."

        if SHOW_MCP_COVARIANCES:
            info_message += " The red ellipses around the MCP positions indicate the uncertainty in their locations. If you do not see any, the MCP positions are very certain given your constraints."

        info_message += " Note that these uncertainty estimations do not take into account possible mislabelings. They are based purely on your given constraints for the diagram."


    # The message is assembled additively out of three independent diagnostics, so that none of them can hide the others.
    # 1) Overall quality of the fit:
    if float(percentage_correct) < 80:  # Arbitrary threshold for "likely inconsistent graph structure". In this case we tell the agent to check again carefully.
        check_again_msg = f"Your fitted segmentation only correctly classifies {percentage_correct:.2f}% of the provided points. This is rather low, which may indicate that your inputted graph structure (adjacencies, phases_left, phases_right) is either internally \
inconsistent, or inconsistent with the provided points and labels. Please be sure to check your input again carefully, especially the left/right sides of the boundaries."
    else:
        check_again_msg = f"Your fitted segmentation correctly classifies {percentage_correct:.2f}% of the provided points. This is a good sign that your inputted graph structure (adjacencies, phases_left, phases_right) is likely consistent and compatible with the provided points and labels. \
However, please still check your input carefully to ensure it is exactly as you intended, especially the left/right sides of the boundaries."

    # 2) The optimization never improved on the initial guess, i.e. the reported result IS the initial guess:
    if initial_guess_was_best:
        check_again_msg += f"\nNOTE: The result reported above is your initial guess itself: the fitting procedure did not manage to improve upon it (the loss was already lowest at the initial parameters). \
This usually means that either your parametric boundary functions barely depend on their parameters, or that the optimization immediately diverged."
        if float(percentage_correct) >= 80:
            check_again_msg += " Since the classification is already good, it may also simply mean that your initial guess was already close to optimal."

    # 3) Left/right phases of individual edges look exchanged:
    wrong_lr_text = ""
    if allegedly_wrong_right_left_edges is not None and len(allegedly_wrong_right_left_edges) > 0:
        if len(allegedly_wrong_right_left_edges) == 1:
            wrong_lr_text = f"\nHOWEVER: You likely mixed up 'left' and 'right' phases for the edge (node_idx, edge_idx) = {allegedly_wrong_right_left_edges[0]}, since your initial guess more correctly classifies the points when exchanging the two compared to your input."

        else:
            wrong_lr_text = f"\nHOWEVER: You likely mixed up 'left' and 'right' phases for one or more of the following edges (node_idx, edge_idx), since your initial guess more correctly classifies the points when exchanging left/right for each of these individually: {allegedly_wrong_right_left_edges}."

        wrong_lr_text += f"\nPlease check again carefully. Remember that the left and right sides of the boundaries must be defined as seen from traveling along the boundary in the direction of t=0 towards t=1."
        check_again_msg += wrong_lr_text


    # Log the call in the fields with a "password" that is used to remove those entries in the execute_code and plot_from_code tool globals:
    try:
        input_kwargs_for_segmentation_2D_for_logging = {
            "adjacencies": res_dict["adjacencies"],
            "phases_left": res_dict["phases_left"],
            "phases_right": res_dict["phases_right"],
            "parametric_functions_for_edges": res_dict["bdry_funcs"],
            "points": flattened_points,
            "points_labels": flattened_points_labels,
            "params0": res_dict["params0"],
            "node_positions0": node_positions0_jnp,
            "domain_bounds": res_dict["domain_bounds"],
            "bdry_points": res_dict["bdry_points"],
            "bdry_points_weights": res_dict["bdry_points_weights"],
        }
        _fields[f"segtool_call{CALL_n}_segmentation_2D_inputs_{pwl.pw}"] = input_kwargs_for_segmentation_2D_for_logging

        result_for_logging = {
            "fitted_params": fitted_params,
            "fitted_MCP_positions": fitted_node_positions,
            "percentage_correct_initial_guess": float(percentage_correct_init),
            "percentage_correct_fit": float(percentage_correct),
            "wrongly_classified_points_initial_guess": wrongly_classified_points_init,
            "wrongly_classified_points_fit": wrongly_classified_points,
            "distances_to_phase_boundary_initial_guess": distances_to_relevant_edges_init.reshape(jnp.asarray(res_dict["points"]).shape[:-1]),  # Reshape to the original shape of points, but without the last dimension of size 2
            "distances_to_phase_boundary_fit": distances_to_relevant_edges.reshape(jnp.asarray(res_dict["points"]).shape[:-1]),  # Reshape to the original shape of points, but without the last dimension of size 2
            "info": info_message,
            "message": check_again_msg,
            "loss_history": loss_history,
            "sample_dicts": sample_dicts,
            "node_covariances": node_covariances,
            "allegedly_wrong_right_left_edges": allegedly_wrong_right_left_edges,
            "best_idx": int(best_idx),
            "initial_guess_was_best": bool(initial_guess_was_best),
        }
        _fields[f"segtool_call{CALL_n}_segmentation_2D_results_{pwl.pw}"] = result_for_logging

        # Save function objects separately, so that they get their own pickle file. Prevents import problems for the other objects above if things change.
        result_for_logging_functions = {
            "phase_label_func_initial_guess": v_phase_label_func_init,
            "phase_label_func_fit": v_phase_label_func,
        }
        _fields[f"segtool_call{CALL_n}_segmentation_2D_results_functions_{pwl.pw}"] = result_for_logging_functions

    except Exception as e:
        print(f"@Human: Error while logging the results of the segmentation tool: [{e.__class__.__name__}:{e}].")


    return {"fitted_params": fitted_params,
            "fitted_MCP_positions": fitted_node_positions,
            "bdry_funcs": res_dict["bdry_funcs"],
            "initial_conditions_plot": img_initial_conditions,
            "result_plot": img_result,
            "percentage_correct_initial_guess": float(percentage_correct_init),
            "percentage_correct_fit": float(percentage_correct),
            "wrongly_classified_points_initial_guess": wrongly_classified_points_init,
            "wrongly_classified_points_fit": wrongly_classified_points,
            "distances_to_phase_boundary_initial_guess": distances_to_relevant_edges_init.reshape(jnp.asarray(res_dict["points"]).shape[:-1]),  # Reshape to the original shape of points, but without the last dimension of size 2
            "distances_to_phase_boundary_fit": distances_to_relevant_edges.reshape(jnp.asarray(res_dict["points"]).shape[:-1]),  # Reshape to the original shape of points, but without the last dimension of size 2
            "phase_label_func_fit": v_phase_label_func,
            "info": info_message,
            "message": check_again_msg
            }
