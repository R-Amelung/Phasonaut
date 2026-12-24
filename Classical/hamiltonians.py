import phasonaut.physics.physics_classical_spins as physclaspin
import ground_truths as gt
from sciexplorer.utils.tool_parsing_utils import replace_argument
import phasonaut.parameter_transforms as ptrans


def Heisenberg_J1_NN_J2_NNNaxial_SQUARE(n_dim=1):
    """
    returns hamiltonian info dict given n_dim for the classical square lattice J1-J2 AXIAL Heisenberg model.
    J1 = A
    J2 = B

    H = J1 sum S_i · S_{i+1} + J2 sum S_i · S_{i+2}
    """

    if n_dim == 1:
        lattice_description = f"a 1D lattice of N sites"
        additional_shape_info = "The arrays are understood in the standard basis for the one-dimensional lattice."
    elif 4 > n_dim > 1:
        lattice_description = f"a {n_dim}D square lattice with N sites in every dimension"
        additional_shape_info = "The arrays are understood in the standard basis for the square lattice."
    else:
        raise ValueError("n_dim must be either 1, 2 or 3.")
    
    max_N_dict = {1: 100, 2: 30, 3: 10}

    info = dict(
    model_name=f"{n_dim}D J1-J2 AXIAL Heisenberg model with N spins in each dimension.",
    short_name=f"Heisenberg_J1_NN_J2_NNNaxial_{n_dim}D",
    lattice_description=lattice_description,
    spin_config_energy_func=replace_argument(physclaspin.Heisenberg_J1_NN_J2_NNNaxial_SQUARE, "n_dim", n_dim),
    spin_config_shape_func=lambda N: (N,) * n_dim + (3,),
    ground_truth_phase_label_func=replace_argument(gt.Heisenberg_J1_NN_J2_NNNaxial_SQUARE_phase_label, "n_dim", n_dim),
    ground_truth_phase_boundary_func=replace_argument(gt.Heisenberg_J1_NN_J2_NNNaxial_SQUARE_plot_phase_boundaries, "n_dim", n_dim),
    spin_config_shape_str = f"({', '.join(['N']*n_dim)}, 3)",
    additional_shape_info=additional_shape_info,
    max_N=max_N_dict[n_dim],
    max_sweep_size=100,
    param_region_str="-3 <= A <= 3 and -3 <= B <= 3",
    param_region=(-3.0, 3.0, -3.0, 3.0),
    N_DIM=n_dim
    )

    return info


Heisenberg_FerroJ1_NN_J2_NNN_J3_TNN_PlanarD_TRIANGULAR = dict(
    model_name=f"2D FerroJ1-J2-J3 Heisenberg model on triang. lattice with single-ion PLANAR anisotropy and N spins in each dimension.",
    short_name=f"Heisenberg_FerroJ1_NN_J2_NNN_J3_TNN_PlanarD_TRIANGULAR",
    lattice_description=f"a 2D triangular lattice with N sites in both dimensions",
    spin_config_energy_func=physclaspin.Heisenberg_J1Fix_NN_J2_NNN_J3_TNN_DFix_TRIANGULAR,
    spin_config_shape_func=lambda N: (N, N, 3),
    ground_truth_phase_label_func=gt.Heisenberg_FerroJ1_NN_J2_NNN_J3_TNN_PlanarD_TRIANGULAR_phase_label,
    ground_truth_phase_boundary_func=gt.Heisenberg_FerroJ1_NN_J2_NNN_J3_TNN_PlanarD_TRIANGULAR_plot_phase_boundaries,
    spin_config_shape_str="(N, N, 3)",
    additional_shape_info="The first two dimensions are understood in the basis v1=(1, 0) and v2=(1/2, sqrt(3)/2) for the triangular lattice.",
    max_N=60,
    max_sweep_size=125,
    param_region_str="-3 <= A <= 3 and -3 <= B <= 3",
    param_region=(-3.0, 3.0, -3.0, 3.0),
    additional_init_spin_config_func=lambda N: physclaspin.triangular_lattice_additional_init_configs(N)[1],
    N_DIM=2
)


KitaevHeisenberg_J_K_HONEYCOMB = dict(
    model_name=f"2D Kitaev-Heisenberg model on honeycomb lattice with J and K parameters and N spins in each dimension (A=J, B=K).",
    short_name=f"KitaevHeisenberg_J_K_HONEYCOMB",
    lattice_description=f"a 2D honeycomb lattice with N basis sites in both dimensions",
    spin_config_energy_func=physclaspin.KitaevHeisenberg_J_K_HONEYCOMB,
    spin_config_shape_func=lambda N: (N, N, 2, 3),
    ground_truth_phase_label_func=gt.KitaevHeisenberg_J_K_HONEYCOMB_phase_label,
    ground_truth_phase_boundary_func=gt.KitaevHeisenberg_J_K_HONEYCOMB_plot_phase_boundaries,
    spin_config_shape_str="(N, N, 2, 3)",
    additional_shape_info="The first two dimensions are understood in the basis v1=(1, 0) and v2=(1/2, sqrt(3)/2) for the underlying triangular Bravais lattice of the honeycomb lattice. The third dimension corresponds to the two sublattices, which are at (0, 0) and (0, 1/sqrt(3)) in the unit cell.",
    max_N=30,
    max_sweep_size=125,
    param_region_str="-3 <= A <= 3 and -3 <= B <= 3",
    param_region=(-3.0, 3.0, -3.0, 3.0),
    additional_init_spin_config_func=lambda N: physclaspin.honeycomb_lattice_additional_init_configs(N)[1],
    N_DIM=2
)

KitaevHeisenberg_J_K_HONEYCOMB_transformed = KitaevHeisenberg_J_K_HONEYCOMB | {"param_transformation_func": ptrans.f1, "short_name": "KitaevHeisenberg_J_K_HONEYCOMB_transformed"}

NatureComms9275_SkyrmionModel_TRIANGULAR = dict(
    model_name=f"2D Skyrmion Heisenberg model on triangular lattice from 10.1038/ncomms9275.",
    short_name=f"NatureComms9275_SkyrmionModel_TRIANGULAR",
    lattice_description=f"a 2D triangular lattice with N sites in both dimensions",
    spin_config_energy_func=physclaspin.NatureComms9275_SkyrmionModel_TRIANGULAR,
    spin_config_shape_func=lambda N: (N, N, 3),
    ground_truth_phase_label_func=gt.NatureComms9275_SkyrmionModel_TRIANGULAR_phase_label,
    ground_truth_phase_boundary_func=gt.NatureComms9275_SkyrmionModel_TRIANGULAR_plot_phase_boundaries,
    spin_config_shape_str="(N, N, 3)",
    additional_shape_info="The first two dimensions are understood in the basis v1=(1, 0) and v2=(1/2, sqrt(3)/2) for the triangular lattice.",
    max_N=60,
    max_sweep_size=125,
    param_region_str="-3 <= A <= 3 and -3 <= B <= 3",
    param_region=(-3.0, 3.0, -3.0, 3.0),
    additional_init_spin_config_func=lambda N: physclaspin.triangular_lattice_additional_init_configs(N)[1],
    N_DIM=2,
    param_transformation_func=ptrans.f5,
    periodic_bdry=True,
    skyrmion_TRIANGULAR=True
)

new_model1 = dict(
    model_name=f"PhysRevX 4, 031045 (2014) model at A=1, with additional chiral interaction.",
    short_name=f"new_model1",
    lattice_description=f"a 2D square lattice with N sites in both dimensions",
    spin_config_energy_func=physclaspin.new_model1_SQUARE,
    spin_config_shape_func=lambda N: (N, N, 3),
    ground_truth_phase_label_func=None,
    ground_truth_phase_boundary_func=None,
    spin_config_shape_str="(N, N, 3)",
    additional_shape_info="The first two dimensions are understood in the basis v1=(1, 0) and v2=(0, 1) for the square lattice.",
    max_N=60,
    max_sweep_size=125,
    param_region_str="-3 <= A <= 3 and -3 <= B <= 3",
    param_region=(-3.0, 3.0, -3.0, 3.0),
    additional_init_spin_config_func=lambda N: physclaspin.square_lattice_additional_init_configs(N)[1],
    N_DIM=2,
    param_transformation_func=ptrans.f6,
    skyrmion_TRIANGULAR=False,
    periodic_bdry=True
)


### MODELS FOR BENCHMARKING: ----------------------------------
classical_benchmark_model1 = dict(Heisenberg_J1_NN_J2_NNNaxial_SQUARE(n_dim=1))  # Already correct parameter range.
classical_benchmark_model2 = dict(Heisenberg_FerroJ1_NN_J2_NNN_J3_TNN_PlanarD_TRIANGULAR)  # Already correct parameter range.
classical_benchmark_model3 = dict(KitaevHeisenberg_J_K_HONEYCOMB) | {"param_region": (-3.0, 3.0, -3.0, 3.0), "param_region_str": "-3 <= A <= 3 and -3 <= B <= 3"}
classical_benchmark_model4 = dict(NatureComms9275_SkyrmionModel_TRIANGULAR)
classical_NAL_model = dict(KitaevHeisenberg_J_K_HONEYCOMB_transformed)  # Model for no-active-learning comparison.

# Choose parameter transforms
classical_benchmark_model1["param_transformation_func"] = None
classical_benchmark_model2["param_transformation_func"] = None
classical_benchmark_model3["param_transformation_func"] = ptrans.f1
classical_benchmark_model4["param_transformation_func"] = ptrans.f5
classical_NAL_model["param_transformation_func"] = ptrans.f1

# Select whether to use periodic boundary conditions for the benchmark models.
classical_benchmark_model1["periodic_bdry"] = False
classical_benchmark_model2["periodic_bdry"] = False
classical_benchmark_model3["periodic_bdry"] = False
classical_benchmark_model4["periodic_bdry"] = True  # Skyrmion model gets periodic boundary conditions since solver seems to work better there.
classical_NAL_model["periodic_bdry"] = False

benchmark_models = [classical_benchmark_model1, classical_benchmark_model2, classical_benchmark_model3, classical_benchmark_model4, classical_NAL_model]
# Set the param_region for all benchmark models to (-3, 3, -3, 3) and param_region_str to "-3 <= A <= 3 and -3 <= B <= 3"
for model in benchmark_models:
    model["param_region"] = (-3.0, 3.0, -3.0, 3.0)
    model["param_region_str"] = "-3 <= A <= 3 and -3 <= B <= 3"
# -------------------------------------------------------------


if __name__ == "__main__":
    for model in benchmark_models:
        for key, item in model.items():
            print(f"{key}: {item}")
        print("*"*100)
