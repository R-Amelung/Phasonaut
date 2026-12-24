"""Ground truths for CLASSICAL SPIN systems."""

import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
from sciexplorer.tools.tool_utils import get_image
from scipy import special
from scipy.optimize import root, root_scalar
from scipy.special import ellipk
from itertools import permutations
from sciexplorer.utils.tool_parsing_utils import replace_argument
import phasonaut.phase_diagram_utils as pdu

# hard_color = "#ff0000"
hard_color = "lime"
soft_color = "magenta"

label1 = "Ground truth, x=A, y=B"
label2 = "Ground truth\n(less important separation)"
label3 = "Ground truth, x=B, y=A"
linewidth = 2

# -------------------------------------------------
# SPIN MODELS: ---------------------------------------


def Heisenberg_J1_NN_J2_NNNaxial_SQUARE_phase_label(A:float, B:float, n_dim=1):
    """
    J1 = A
    J2 = B

    H = J1 sum S_i · S_{i+1} + J2 sum S_i · S_{i+2}
    """
    # Phase diagram independent of n_dim, since it factorizes due to the axial nature of the NNN coupling.
    if A == 0 and B == 0:
        # return np.nan, "H=0"
        return 2, "spiral"  # arbitrary choice to avoid NaN in plots

    if B < np.abs(A)/4:
        if A > 0:
            return 0, "AFM"
        else:
            return 1, "FM"
    else:
        return 2, "spiral"


def Heisenberg_J1_NN_J2_NNNaxial_SQUARE_plot_phase_boundaries(transf=None, label_strict=label1, label_less_important=label2, n_dim=1, ax=None, do_legend=True):
    """
    J1 = A
    J2 = B

    H = J1 sum S_i · S_{i+1} + J2 sum S_i · S_{i+2}
    """
    # Phase diagram independent of n_dim, since it factorizes due to the axial nature of the NNN coupling.
    lines = []
    A_vals = np.linspace(-10, 10, 500)

    label_done = False

    for A_vals, B_vals in zip([A_vals, np.linspace(0,0,500)], [1/4 * np.abs(A_vals), np.linspace(-10,0,500)]):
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


def energy_IV(A, B):
    j2, j3 = -A, -B
    
    cosaQyhalf = (2*j3 - 3*j2 - np.sqrt((3*j2 + 2*j3)**2 - 8*j3)) / (8*j3)

    res = 2 * cosaQyhalf**2 + 2 * cosaQyhalf - 1 + j2 * (8*cosaQyhalf**3 - 6*cosaQyhalf + 1)

    res += j3 * (8 * cosaQyhalf**4 - 4*cosaQyhalf**2-1)

    return -1/3 * res


def energy_V(A, B):
    j2, j3 = -A, -B
    return (1-2*j2+j3)/2


def Ac_IV_V(B):
    if B == 1:
        return -1
    
    if B < 1:
        return np.nan
    
    # Solve for energy_IV(A, B) = energy_V(A, B) for A:
    def equation(A):
        return energy_IV(A, B) - energy_V(A, B)
    
    sol = root(equation, x0=0, method='broyden1')

    if sol.success:
        return sol.x

    return np.nan


def Heisenberg_FerroJ1_NN_J2_NNN_J3_TNN_PlanarD_TRIANGULAR_phase_label(A:float, B:float):
    if B >= 1 and A < Ac_IV_V(B):
        return 4, r"$\vec{q}=K$" #"V"
    
    if B >= (1-3*A)/4 and B >= A/2 and (B <= 1 or A > Ac_IV_V(B)):
        return 3, r"$\vec{q} \parallel \Gamma K$" #"IV"
    
    if B >= (1-3*A)/4 and B <= A/2 and B >= -(A+1)/4:
        return 2, r"$\vec{q}\parallel \Gamma M$" #"III"
    
    if A >= 1:
        return 1, r"$\vec{q}= M$" #"II"
    
    return 0, "FM" #"I"
    

def Heisenberg_FerroJ1_NN_J2_NNN_J3_TNN_PlanarD_TRIANGULAR_plot_phase_boundaries(transf=None, label_strict=label1, label_less_important=label2, do_legend=True, kwargs={}, ax=None):
    lines = []

    label_done = False

    for A_vals, B_vals in zip([np.linspace(-10, -1, 500), np.array([Ac_IV_V(B) for B in np.linspace(1,10,500)]), np.linspace(-1,1,500), np.linspace(1/5, 10, 500), np.linspace(1,1,500), np.linspace(1, 10, 500)],
                              [np.linspace(1,1,500), np.linspace(1,10,500), (1-3*np.linspace(-1,1,500))/4, np.linspace(1/5, 10, 500)/2, np.linspace(-10, -1/2, 500), -(np.linspace(1, 10, 500)+1)/4]):
        if transf is not None:
            A_vals_transf, B_vals_transf = transf(A_vals, B_vals, invert=True)
        else:
            A_vals_transf, B_vals_transf = A_vals, B_vals
        if not label_done:
            if len(kwargs) == 0:
                if ax is None:
                    lines.append(plt.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, label=label_strict, zorder=1000))
                else:
                    lines.append(ax.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, label=label_strict, zorder=1000))
            else:
                if ax is None:
                    lines.append(plt.plot(A_vals_transf, B_vals_transf, **kwargs))
                else:
                    lines.append(ax.plot(A_vals_transf, B_vals_transf, **kwargs))
            label_done = True
        else:
            if len(kwargs) == 0:
                if ax is None:
                    lines.append(plt.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, zorder=1000))
                else:
                    lines.append(ax.plot(A_vals_transf, B_vals_transf, color=hard_color, linestyle='--', linewidth=linewidth, zorder=1000))
            else:
                if ax is None:
                    lines.append(plt.plot(A_vals_transf, B_vals_transf, **kwargs))
                else:
                    lines.append(ax.plot(A_vals_transf, B_vals_transf, **kwargs))

    if do_legend:
        pdu.add_to_legend()
    return lines


def KitaevHeisenberg_J_K_HONEYCOMB_phase_label(A:float, B:float):
    """A = J, B = K"""
    if A > 0:
        if B > -A:
            return 0, "AFM"
        else:
            return 1, "stripy"
    else:
        if B < -A:
            return 2, "FM"
        else:
            return 3, "zigzag"


def KitaevHeisenberg_J_K_HONEYCOMB_plot_phase_boundaries(transf=None, label_strict=label1, label_less_important=label2, do_legend=True, ax=None):
    lines = []

    label_done = False

    for A_vals, B_vals in zip([np.linspace(-10, 10, 500), np.linspace(0, 0, 500)], [-np.linspace(-10, 10, 500), -np.linspace(-10, 10, 500)]):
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


# From Figure 1
naturecomms_pt1 = (0.1918, 0.1164)
naturecomms_pt2 = (0.5874, 0.1204)
naturecomms_pt3 = (0.2398, 0.2574)
naturecomms_pt4 = (0.6, 0.1160)


def NatureComms9275_SkyrmionModel_TRIANGULAR_phase_label(A:float, B:float):

    slope1 = (naturecomms_pt2[1] - naturecomms_pt1[1]) / (naturecomms_pt2[0] - naturecomms_pt1[0])
    slope2 = (naturecomms_pt2[1] - naturecomms_pt3[1]) / (naturecomms_pt2[0] - naturecomms_pt3[0])
    slope3 = (naturecomms_pt4[1] - naturecomms_pt2[1]) / (naturecomms_pt4[0] - naturecomms_pt2[0])

    intercept1 = naturecomms_pt1[1] - slope1 * naturecomms_pt1[0]
    intercept2 = naturecomms_pt3[1] - slope2 * naturecomms_pt3[0]
    intercept3 = naturecomms_pt4[1] - slope3 * naturecomms_pt4[0]

    if A < naturecomms_pt4[0]:
        if B < slope1 * A + intercept1:
            return 0, "spiral"
        elif B < slope2 * A + intercept2:
            return 1, "Skyrmion"
        else:
            return 2, "z pol."
    else:
        if B < slope3 * A + intercept3:
            return 0, "spiral"
        else:
            return 2, "z pol."


def NatureComms9275_SkyrmionModel_TRIANGULAR_plot_phase_boundaries(transf=None, label_strict=label1, label_less_important=label2, do_legend=True, ax=None):
    lines = []

    slope1 = (naturecomms_pt2[1] - naturecomms_pt1[1]) / (naturecomms_pt2[0] - naturecomms_pt1[0])
    slope2 = (naturecomms_pt2[1] - naturecomms_pt3[1]) / (naturecomms_pt2[0] - naturecomms_pt3[0])
    slope3 = (naturecomms_pt4[1] - naturecomms_pt2[1]) / (naturecomms_pt4[0] - naturecomms_pt2[0])

    intercept1 = naturecomms_pt1[1] - slope1 * naturecomms_pt1[0]
    intercept2 = naturecomms_pt3[1] - slope2 * naturecomms_pt3[0]
    intercept3 = naturecomms_pt4[1] - slope3 * naturecomms_pt4[0]

    label_done = False

    for A_vals, B_vals in zip([np.linspace(0.25, naturecomms_pt2[0], 100), 
                               np.linspace(0.25, naturecomms_pt2[0], 100),
                               np.linspace(naturecomms_pt2[0], 0.6, 100)],

                               [np.linspace(0.25, naturecomms_pt2[0], 100) * slope1 + intercept1,
                                np.linspace(0.25, naturecomms_pt2[0], 100) * slope2 + intercept2,
                                np.linspace(naturecomms_pt2[0], 0.6, 100) * slope3 + intercept3
                                ]):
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