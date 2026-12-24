import ground_truths as gtruths

# NOTE: ALL OPEN BOUNDARY CONDITIONS

TFIMwPF = dict(
    model_name="Transverse Field Ising Model (TFIM) with z order and x field, with an additional constant perpendicular y field",
    short_name="TFIMwPF",
    hamiltonian_code="""
H=0*Sz[0]
for j in range(N-1):
    H+=A*Sz[j] @ Sz[j+1]
for j in range(N):
    H-=2*B*Sx[j]+Sy[j]
""",
    lattice_description = f"a one-dimensional lattice of N sites",
    ground_truth_phase_label_func=gtruths.TFIMwPF_phase_label,
    ground_truth_phase_boundary_func=gtruths.TFIMwPF_plot_phase_boundaries,
    param_region_str="-3 <= A <= 3 and -3 <= B <= 3",
    param_region=(-3.0, 3.0, -3.0, 3.0),
    N_DIM=1,
    )


FerroXYwF = dict(
    model_name="Ferromagnetic XY model with z field",
    short_name="FerroXYwF",
    hamiltonian_code="""
H=0*Sz[0]
for j in range(N-1):
    H+=-1/2 *((1+A)/2 * Sx[j] @ Sx[j+1] + (1-A)/2 * Sy[j] @ Sy[j+1])
for j in range(N):
    H-=B/2*Sz[j]
""",
    lattice_description = f"a one-dimensional lattice of N sites",
    ground_truth_phase_label_func=gtruths.FerroXYwF_phase_label,
    ground_truth_phase_boundary_func=gtruths.FerroXYwF_plot_phase_boundaries,
    param_region_str="-3 <= A <= 3 and -3 <= B <= 3",
    param_region=(-3.0, 3.0, -3.0, 3.0),
    N_DIM=1,
    )


XXZwF = dict(
    model_name="XXZ model with z field",
    short_name="XXZwF",
    hamiltonian_code="""
H=0*Sz[0]
for j in range(N-1):
    H+=-1/4 *(Sx[j] @ Sx[j+1] + Sy[j] @ Sy[j+1] + A * Sz[j] @ Sz[j+1])
for j in range(N):
    H-=B*Sz[j]
""",
    lattice_description = f"a one-dimensional lattice of N sites",
    ground_truth_phase_label_func=gtruths.XXZwF_phase_label,
    ground_truth_phase_boundary_func=gtruths.XXZwF_plot_phase_boundaries,
    param_region_str="-3 <= A <= 3 and -3 <= B <= 3",
    param_region=(-3.0, 3.0, -3.0, 3.0),
    N_DIM=1,
    )


top_cluster_XZX_wF = dict(
    model_name="cluster XZX SPT model",
    short_name="cluster_XZX_wF",
    hamiltonian_code="""
H = 0 * Sz[0]
for j in range(1, N-1):
    H += A * (Sx[j-1] @ Sz[j] @ Sx[j+1])
for j in range(N):
    H += B * Sz[j]
""",
    lattice_description = f"a one-dimensional lattice of N sites",
    ground_truth_phase_label_func=gtruths.top_cluster_XZX_wF_phase_label,
    ground_truth_phase_boundary_func=gtruths.top_cluster_XZX_wF_plot_phase_boundaries,
    param_region_str="-3 <= A <= 3 and -3 <= B <= 3",
    param_region=(-3.0, 3.0, -3.0, 3.0),
    N_DIM=1,
    )


### MODELS FOR BENCHMARKING: ----------------------------------
quantum_benchmark_model1 = dict(TFIMwPF)
quantum_benchmark_model2 = dict(FerroXYwF)
quantum_benchmark_model3 = dict(XXZwF)
quantum_benchmark_model4 = dict(top_cluster_XZX_wF)

quantum_benchmark_model1["param_transformation_func"] = None
quantum_benchmark_model2["param_transformation_func"] = None
quantum_benchmark_model3["param_transformation_func"] = None
quantum_benchmark_model4["param_transformation_func"] = None

benchmark_models = [quantum_benchmark_model1, quantum_benchmark_model2, quantum_benchmark_model3, quantum_benchmark_model4]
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
