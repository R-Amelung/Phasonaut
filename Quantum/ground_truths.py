"""Ground truths for QUANTUM SPIN systems."""

import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
from sciexplorer.tools.tool_utils import get_image
from scipy import special
from scipy.optimize import root_scalar
from scipy.special import ellipk
from itertools import permutations
import phasonaut.phase_diagram_utils as pdu

# hard_color = "#ff0000"
hard_color = "lime"
soft_color = "magenta"

label1 = "GTruth inserted (legend reset)\n x=A, y=B"
label2 = "GTruth inserted\n(less important pol-separation)"
label3 = "GTruth inserted (legend reset)\n x=B, y=A"
linewidth = 2


def TFIMwPF_phase_label(A:float, B:float, hy=1):
    """
    H=0*Sz[0]
    for j in range(N-1):
        H+=A*Sz[j] @ Sz[j+1]
    for j in range(N):
        H-=2*B*Sx[j]+ hy * Sy[j]
    """

    if abs(A) < hy:
        return 2, "xy pol."
    elif abs(B) < 1/2 * np.sqrt(A**2-hy**2):
        if A > 0:
            return 0, "z AFM"
        else:
            return 1, "z FM"
    else:
        return 2, "xy pol."


def TFIMwPF_plot_phase_boundaries(transf=None, hy=1, label_strict=label1, label_less_important=label2, do_legend=True, ax=None):
    """
    H=0*Sz[0]
    for j in range(N-1):
        H+=A*Sz[j] @ Sz[j+1]
    for j in range(N):
        H-=2*B*Sx[j]+ hy * Sy[j]
    """

    lines = []
    label_done = False

    for A_vals in [np.linspace(-10, -hy, 500), np.linspace(hy, 10, 500)]:
        for B_vals in [0.5 * np.sqrt(A_vals**2 - hy**2), -0.5 * np.sqrt(A_vals**2 - hy**2)]:
            if transf is not None:
                A_vals_transf, B_vals_transf = transf(A_vals, B_vals, invert=True)
            else:
                A_vals_transf, B_vals_transf = A_vals, B_vals
            if not label_done:
                if ax is None:
                    lines.append(plt.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, label=label_strict, zorder=1000))
                else:
                    lines.append(ax.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, label=label_strict, zorder=1000))
                label_done = True
            else:
                if ax is None:
                    lines.append(plt.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, zorder=1000))
                else:
                    lines.append(ax.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, zorder=1000))

    if do_legend:
        pdu.add_to_legend()
    return lines


def FerroXYwF_phase_label(A:float,B:float):
    """
    H=0*Sz[0]
    for j in range(N-1):
        H+=-1/2 *((1+A)/2 * Sx[j] @ Sx[j+1] + (1-A)/2 * Sy[j] @ Sy[j+1])
    for j in range(N):
        H-=B/2*Sz[j]
    """
    if B > 1:
        return 2, "z pol."
    elif B < -1:
        return 2, "z pol."
    else:
        if A > 0:
            return 0, "x FM"
        else:
            return 1, "y FM"
    

def FerroXYwF_plot_phase_boundaries(transf=None, label_strict=label1, label_less_important=label2, do_legend=True, ax=None):
    """
    H=0*Sz[0]
    for j in range(N-1):
        H+=-1/2 *((1+A)/2 * Sx[j] @ Sx[j+1] + (1-A)/2 * Sy[j] @ Sy[j+1])
    for j in range(N):
        H-=B/2*Sz[j]
    """
    A_vals = np.linspace(-10, 10, 500)

    label_done = False

    lines = []

    for A_vals, B_vals in zip([A_vals, A_vals, np.zeros(500)],[np.ones_like(A_vals), -np.ones_like(A_vals), np.linspace(-1, 1, 500)]):
        if transf is not None:
            A_vals_transf, B_vals_transf = transf(A_vals, B_vals, invert=True)
        else:
            A_vals_transf, B_vals_transf = A_vals, B_vals
        if not label_done:
            if ax is None:
                lines.append(plt.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, label=label_strict, zorder=1000))
            else:
                lines.append(ax.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, label=label_strict, zorder=1000))
            label_done = True
        else:
            if ax is None:
                lines.append(plt.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, zorder=1000))
            else:
                lines.append(ax.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, zorder=1000))

    if do_legend:
        pdu.add_to_legend()
    return lines


def hc_AFM_XXZwF(d):
    """Returns the positive critical value hc of the external field in the XXZwF model for Delta < -1 (AFM regime). Here d = Delta.
    H=0*Sz[0]
    for j in range(N-1):
        H+=-1/4 *(Sx[j] @ Sx[j+1] + Sy[j] @ Sy[j+1] + A * Sz[j] @ Sz[j+1])
    for j in range(N):
        H-=B*Sz[j]
    """

    phi = np.arccosh(-d)

    # Solving for x like this seems to work better than directly for m=k^2
    def F_x(x):
        m = 1 - np.exp(-x)
        return np.pi * ellipk(1 - m) / ellipk(m) - phi
    
    # m = k^2

    sol = root_scalar(
        F_x,
        bracket=[1e-12, 50.0],
        method="brentq"
    )

    # ellipk(m) = I(sqrt(m)) = I(k), m=k^2, see scipy documentation

    x = sol.root
    m = 1 - np.exp(-x)

    return (
        np.sqrt(d**2 - 1) / np.pi
        * ellipk(m)
        * np.sqrt(1 - m)
    )


def XXZwF_phase_label(A:float, B:float):
    """
    H=0*Sz[0]
    for j in range(N-1):
        H+=-1/4 *(Sx[j] @ Sx[j+1] + Sy[j] @ Sy[j+1] + A * Sz[j] @ Sz[j+1])
    for j in range(N):
        H-=B*Sz[j]
    """

    if A < -1 and abs(B) < hc_AFM_XXZwF(A):
        return 0, "z AFM"

    elif A < 1: 
        if abs(B) < 0.5 - 0.5*A:
            return 2, "para."
        else:
            return 1, "z FM/pol."
    else:
        return 1, "z FM/pol."
    

def XXZwF_plot_phase_boundaries(transf=None, label_strict=label1, label_less_important=label2, do_legend=True, ax=None, draw_less_important=False):
    """
    H=0*Sz[0]
    for j in range(N-1):
        H+=-1/4 *(Sx[j] @ Sx[j+1] + Sy[j] @ Sy[j+1] + A * Sz[j] @ Sz[j+1])
    for j in range(N):
        H-=B*Sz[j]
    """
    A_vals = np.linspace(-10, -1, 500)

    label_done = False

    lines = []

    # AFM phase boundary
    B_vals_afm = np.array([hc_AFM_XXZwF(A) for A in A_vals])

    for B_vals in [B_vals_afm, -B_vals_afm]:
        if transf is not None:
            A_vals_transf, B_vals_transf = transf(A_vals, B_vals, invert=True)
        else:
            A_vals_transf, B_vals_transf = A_vals, B_vals
        if not label_done:
            if ax is None:
                lines.append(plt.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, label=label_strict, zorder=1000))
            else:
                lines.append(ax.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, label=label_strict, zorder=1000))
            label_done = True
        else:
            if ax is None:
                lines.append(plt.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, zorder=1000))
            else:
                lines.append(ax.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, zorder=1000))
    
    # FM phase boundaries
    A_vals = np.linspace(-10, 1, 500)
    
    for B_vals in [0.5 - 0.5*A_vals, -(0.5 - 0.5*A_vals)]:
        if transf is not None:
            A_vals_transf, B_vals_transf = transf(A_vals, B_vals, invert=True)
        else:
            A_vals_transf, B_vals_transf = A_vals, B_vals

        if ax is None:
            lines.append(plt.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, zorder=1000))
        else:
            lines.append(ax.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, zorder=1000))
    
    if draw_less_important:
        # Separating +z and -z paramagnetic phases
        A_vals = np.linspace(-1, 1, 500)
        B_vals = np.zeros_like(A_vals)
        if transf is not None:
            A_vals_transf, B_vals_transf = transf(A_vals, B_vals, invert=True)
        else:
            A_vals_transf, B_vals_transf = A_vals, B_vals
        if ax is None:
            lines.append(plt.plot(A_vals_transf, B_vals_transf, color=soft_color, linestyle='--', linewidth=linewidth, label=label_less_important, zorder=1000))
        else:
            lines.append(ax.plot(A_vals_transf, B_vals_transf, color=soft_color, linestyle='--', linewidth=linewidth, label=label_less_important, zorder=1000))
    
    if do_legend:
        pdu.add_to_legend()

    return lines


def top_cluster_XZX_wF_phase_label(A:float, B:float):
    """
    H = 0 * Sz[0]
    for j in range(1, N-1):
        H += A * (Sx[j-1] @ Sz[j] @ Sx[j+1])
    for j in range(N):
        H += B * Sz[j]
    """
    if np.abs(B) <= np.abs(A):
        return 0, "cluster phase"
    else:
        if B > 0:
            return 1, "z pol."
        else:
            return 1, "z pol."


def top_cluster_XZX_wF_plot_phase_boundaries(transf=None, label_strict=label1, label_less_important=label2, do_legend=True, ax=None):
    """
    H = 0 * Sz[0]
    for j in range(1, N-1):
        H += A * (Sx[j-1] @ Sz[j] @ Sx[j+1])
    for j in range(N):
        H += B * Sz[j]
    """
    lines = []
    A_vals = np.linspace(-10, 10, 500)

    label_done = False

    for B_vals in [np.abs(A_vals), -np.abs(A_vals)]:
        if transf is not None:
            A_vals_transf, B_vals_transf = transf(A_vals, B_vals, invert=True)
        else:
            A_vals_transf, B_vals_transf = A_vals, B_vals
        if not label_done:
            if ax is None:
                lines.append(plt.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, label=label_strict, zorder=1000))
            else:
                lines.append(ax.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, label=label_strict, zorder=1000))
            label_done = True
        else:
            if ax is None:
                lines.append(plt.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, zorder=1000))
            else:
                lines.append(ax.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, zorder=1000))

    if do_legend:
        pdu.add_to_legend()
    return lines


def compute_correctness(predicted_phase_label_func, ground_truth_phase_label_func, L=3, n_points_per_axis=100, transf=None):
    """Computes the correctness of predicted phase labels against ground truth phase labels over a grid of A and B values.
    This is used if the prediction is not vectorized."""

    A_vals = np.linspace(-L, L, n_points_per_axis)
    B_vals = np.linspace(-L, L, n_points_per_axis)
    A_grid, B_grid = np.meshgrid(A_vals, B_vals)
    total_points = n_points_per_axis * n_points_per_axis

    LLM_guess_grid = np.zeros_like(A_grid, dtype=int)
    ground_truth_grid = np.zeros_like(A_grid, dtype=int)
    
    conversion_map_LLM = {}
    conversion_map_GT = {}

    for j in range(n_points_per_axis):
        for i in range(n_points_per_axis):
            A = A_grid[i, j]
            B = B_grid[i, j]

            # Get the guess and the ground truth:
            LLM_guess_int = int(predicted_phase_label_func(A, B))

            if transf is not None:
                A, B = transf(A, B)
            ground_truth_int, ground_truth_label = ground_truth_phase_label_func(A, B)

            ground_truth_int = int(ground_truth_int)  # Ensure it's an integer

            # If LLM labels are not 0, 1, 2 and so on, convert to those integers: ---
            if LLM_guess_int not in conversion_map_LLM:
                conversion_map_LLM[LLM_guess_int] = len(conversion_map_LLM)
            LLM_guess_int = conversion_map_LLM[LLM_guess_int]
            # --------------------

            # This can happen for the ground truth as well for small L:
            if ground_truth_int not in conversion_map_GT:
                conversion_map_GT[ground_truth_int] = len(conversion_map_GT)
            ground_truth_int = conversion_map_GT[ground_truth_int]
            # --------------------

            LLM_guess_grid[i, j] = LLM_guess_int
            ground_truth_grid[i, j] = ground_truth_int
    
    # Check all permutations: ----------------------------------
    unique_labels_LLM = np.unique(LLM_guess_grid)
    unique_labels_GT = np.unique(ground_truth_grid)

    n_distinct_labels_guess = len(unique_labels_LLM)
    n_distinct_labels_GT = len(unique_labels_GT)
    
    # Strict, even if number of unique labels differ:
    max_correct_strict = 0
    for perm in permutations(unique_labels_LLM):
        label_map = {int(old): int(new) for old, new in zip(unique_labels_LLM, perm)}
        correct_count_perm = 0
        for j in range(n_points_per_axis):
            for i in range(n_points_per_axis):
                mapped_label = label_map[LLM_guess_grid[i, j]]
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
                    if mapped_label == LLM_guess_grid[i, j]:
                        correct_count_perm += 1
            if correct_count_perm > max_correct_strict:
                max_correct_strict = correct_count_perm
    
    correctness_strict = max_correct_strict / total_points * 100
    
    # "Kind", allowing for one label difference:
    max_correct_kind = max_correct_strict
    if n_distinct_labels_guess != n_distinct_labels_GT:
        max_correct_kind = 0  # Allowing for a single additional region to become one of the other ones (in particular, plus minus polarization would merge like this)
        if n_distinct_labels_guess < n_distinct_labels_GT:
            for label_map in pdu.surjective_maps(np.max(unique_labels_GT), np.max(unique_labels_GT)-1):

                correct_count_perm = 0
                for j in range(n_points_per_axis):
                    for i in range(n_points_per_axis):
                        mapped_label = label_map[ground_truth_grid[i, j]]
                        if mapped_label == LLM_guess_grid[i, j]:
                            correct_count_perm += 1
                if correct_count_perm > max_correct_kind:
                    max_correct_kind = correct_count_perm
        else:
            for label_map in pdu.surjective_maps(np.max(unique_labels_LLM), np.max(unique_labels_LLM)-1):
                
                correct_count_perm = 0
                for j in range(n_points_per_axis):
                    for i in range(n_points_per_axis):
                        mapped_label = label_map[LLM_guess_grid[i, j]]
                        if mapped_label == ground_truth_grid[i, j]:
                            correct_count_perm += 1
                if correct_count_perm > max_correct_kind:
                    max_correct_kind = correct_count_perm
        correctness_kind = max_correct_kind / total_points * 100
    else:
        correctness_kind = -1  # Not applicable if same number of labels

    return correctness_strict, correctness_kind, n_distinct_labels_guess, n_distinct_labels_GT
