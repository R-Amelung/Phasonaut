from sciexplorer.tools.coding_tools import exec_with_error_line
import matplotlib.pyplot as plt
import datetime
import os
from sciexplorer.tools.tool_utils import get_image
import ground_truths as gtruths
from phasonaut.physics.physics_classical_spins import ClassicalSpinSolver
import matplotlib
import jax
import jax.numpy as jnp
import numpy as np
import time
import numpy
import optax
import phasonaut.phase_diagram_utils as pdu
import phasonaut.pw_logging as pwl

class MaxExperimentsReachedError(Exception):
    """Raised when no more experiment calls are allowed."""
    pass


class ClassicalSpinSystem(ClassicalSpinSolver):
    def __init__(self, spin_config_energy_func, spin_config_shape_func, lattice_description, param_region,
                 periodic_bdry=False, num_initial_guesses=100, max_iterations=1000, learning_rate=optax.cosine_decay_schedule(init_value=1, decay_steps=1000),
                 do_log_points_of_measurement=True,
                 ground_truth_phase_label_func=None,
                 ground_truth_phase_boundary_func=None,
                 savefig_folder=None,
                 max_experiments:int=500,
                 param_transformation_func=None,
                 model_name:str="",
                 short_name:str="",
                 spin_config_shape_str:str="",
                 additional_shape_info=None,
                 max_N:int=10,
                 max_sweep_size:int=100,
                 param_region_str=None,
                 choose_no_random=False,
                 additional_init_spin_config_func=None,
                 skyrmion_TRIANGULAR=False,
                 N_DIM=None,):  # N_DIM needed for checking the results of the sub-agent, refer to there.
        
        super().__init__(spin_config_energy_func, spin_config_shape_func, periodic_bdry, num_initial_guesses, max_iterations, learning_rate, choose_no_random=choose_no_random,
                         maxN_for_additional_init_configs_saving=max_N, additional_init_spin_config_func=additional_init_spin_config_func,
                         skyrmion=skyrmion_TRIANGULAR)  # Initialize the parent solver class

        self.lattice_description = lattice_description
        self.param_region = param_region
        self.points_of_measurement = []  # List of (A, B) tuples where measurements were done   
        self.do_log_points_of_measurement = do_log_points_of_measurement
        self.ground_truth_phase_label_func = ground_truth_phase_label_func
        self.ground_truth_phase_boundary_func = ground_truth_phase_boundary_func

        self.N_DIM = N_DIM

        self.savefig_folder = savefig_folder
        if savefig_folder is not None:
            if savefig_folder == "":
                self.savefig_folder = "."
            elif savefig_folder[-1] == "/":
                self.savefig_folder = savefig_folder[:-1]
            print(f"@Human: Final figures will be saved to folder: {self.savefig_folder}/")

        self.max_experiments = max_experiments
        self.param_transformation_func = param_transformation_func
        self.n_experiments_done = 0
        self.last_result = {}
        self.model_name = model_name
        self.short_name = short_name
        self.spin_config_shape_str = spin_config_shape_str  # String like "(N, 3)" or "(N, N, 3)" to explain the shape as a function of N.
        self.max_N = max_N
        self.max_sweep_size = max_sweep_size
        self.additional_shape_info = additional_shape_info
        self.param_region_str = param_region_str
    
    def run_ground_state_experiment_with_parameters(self, A:float, B:float, N:int):
        """[THIS TOOL IS FOR DOING AN **EXPERIMENT**]

        Returns the ground state spin configuration of the classical experimental system for given parameters A and B.
        If the ground state is degenerate, the experiment returns a single configuration randomly chosen from the ground state manifold.

        The spin configuration is returned as a jnp array of shape (..., 3), where the last dimension corresponds to the 3D spin vector at each site.

        Args:
            A: the value of parameter A for this experiment.
            B: the value of parameter B for this experiment.
            N: the size of the experimental system, as explained in the first message.

        Returns dict containing:
            spin_config: the ground state spin configuration.
            n_experiments_left: the remaining number of experiments that are allowed.
            time_used: the time elapsed in seconds for this tool call."""

        time_before = time.time()

        if N > self.max_N:
            raise ValueError(f"N is too large for this experiment. The maximum system size for this experiment is {self.max_N}, but you provided N={N}.")

        if self.n_experiments_done >= self.max_experiments:
            raise MaxExperimentsReachedError("Maximal number of experiments reached. If this happened within execute_code, the number of experiments you have left has been reset to the value before. Otherwise, no more experiments are allowed!")

        try:
            A_internal, B_internal = A, B
            if self.param_transformation_func is not None:
                A_internal, B_internal = self.param_transformation_func(A_internal, B_internal)
            spin_config, energy, energy_history = self.single_solve(A_internal, B_internal, N)
            spin_config.block_until_ready()
        except Exception as e:
            # Kill run if this happens.
            print(f"Debug info @Human: Error in solving for ground state with A={A}, B={B} (internal, post-transform: A={A_internal}, B={B_internal}): {e.__class__.__name__}:{e}. Check code.")
            raise SystemExit(f"Error in solving for ground state with A={A}, B={B}. Check code.") from None
        
        if self.do_log_points_of_measurement:
            self.points_of_measurement.append((A, B))
        
        self.n_experiments_done += 1

        return {"spin_config": spin_config, "n_experiments_left": self.max_experiments - self.n_experiments_done, "time_used": time.time() - time_before}

    def run_ground_state_experiment_with_parameters_sweep(self, _fields:dict, set_arrays_code:str, N:int):
        """[THIS TOOL IS FOR DOING AN **EXPERIMENT**]

        Returns the ground state spin configuration of the classical experimental system for each pair (A, B) of parameters in a SWEEP.
        This tool is faster than calling run_ground_state_experiment_with_parameters multiple times in execute_code.

        You provide Python code set_arrays_code defining the variables A_array and B_array over which the sweep is performed, which must have the same shape. You may use np (numpy) and jnp (jax.numpy).

        For each (A,B) pair: If the ground state is degenerate, the experiment returns a single configuration randomly chosen from the ground state manifold.

        For each (A,B) pair: The spin configuration is returned as a jnp array of shape (..., 3), where the last dimension corresponds to the 3D spin vector at each site.

        Args:
            set_arrays_code: the code defining A_array and B_array.
            N: the size of the experimental system, as explained in the first message.

        Returns dict containing:
            spin_configs: the ground state spin configurations in the shape (A_array shape, single spin config shape).
            n_experiments_left: the remaining number of experiments that are allowed.
            time_used: the time elapsed in seconds for this tool call."""

        time_before = time.time()

        if N > self.max_N:
            raise ValueError(f"N is too large for this experiment. The maximum N for this model is {self.max_N}, but you provided N={N}.")
        
        # Retrieve A_array and B_array from the provided code: -----------------------------------------
        global_dict = dict(A_array=None, B_array=None, np=np, jnp=jnp, numpy=numpy, jax=jax) | _fields
        try:
            exec_with_error_line(set_arrays_code, global_dict)
        except Exception as e:
            raise Exception(f"Error in your input string: {e}") from None
        
        A_array = global_dict["A_array"]
        B_array = global_dict["B_array"]

        if A_array is None:
            raise Exception("Error: you did not set A_array in your code.")
        if B_array is None:
            raise Exception("Error: you did not set B_array in your code.")
        
        try:
            A_array = jnp.array(A_array)
            B_array = jnp.array(B_array)
        except:
            raise Exception("Error: At least one of A_array, B_array could not be read as an array. Check your input.") from None
        # -------------------------------------------------------------------------------------------------

        if A_array.shape != B_array.shape:
            raise ValueError(f"A_array and B_array must have the same shape, but got {A_array.shape} and {B_array.shape}.")
        
        if A_array.size > self.max_sweep_size:
            raise ValueError(f"The size of the sweep (the number of (A, B) pairs) is too large. The maximum allowed size is {self.max_sweep_size}, but you provided a sweep of size {A_array.size}.")
        
        if self.n_experiments_done + A_array.size > self.max_experiments:
            if self.n_experiments_done < self.max_experiments:
                raise MaxExperimentsReachedError(f"Maximal number of experiments would be reached by this sweep. Please choose a smaller number of points.")
            else:
                raise MaxExperimentsReachedError("Maximal number of experiments reached. No more experiments are allowed.")

        if self.param_transformation_func is not None:
            A_array_internal, B_array_internal = self.param_transformation_func(A_array, B_array)
        else:
            A_array_internal, B_array_internal = A_array, B_array

        try:
            spin_configs, energies, energy_histories = self.multiple_solve(A_array_internal, B_array_internal, N)
            spin_configs.block_until_ready()
        except Exception as e:
            # Kill run if this happens.
            print(f"Debug info @Human: Error in solving for ground state sweep: {e.__class__.__name__}:{e}. Check code.")
            raise SystemExit("Error in solving for the ground state sweep. Check code.") from None
        
        # Log points *before* parameter transform
        if self.do_log_points_of_measurement:
            for A, B in zip(A_array.flatten(), B_array.flatten()):
                self.points_of_measurement.append((A, B))

        self.n_experiments_done += A_array.size

        return {"spin_configs": spin_configs, "n_experiments_left": self.max_experiments - self.n_experiments_done, "time_used": time.time() - time_before}

    def save_phase_diagram_NON_STANDARDIZED(self, _fields:dict, plotting_code: str, phase_label_code:str, phase_list_with_explanations: str) -> dict:
        """[THIS TOOL'S PURPOSE IS ONLY TO PROVIDE THE FINAL RESULT!. DO NOT CALL IT BEFORE YOU FINISHED YOUR EXPLORATION AND CANNOT IMPROVE THE RESULT ANYMORE.]

        Save the approximate phase diagram for this system.
        
        You provide Python code that will plot a clear, attractive, *publication-ready* visualization of the approximate phase diagram, with labels for the phases.
        Uncertainties in the phase boundaries must be indicated. These must represent the aggregate of both numerical uncertainty and your own uncertainty about the phase boundaries due to physical reasoning.
        You must use the x-axis for parameter A and the y-axis for parameter B.
        This code can access any previously existing variables, and it can use plt (from matplotlib), np (numpy), and jnp (jax.numpy).
        DO NOT CALL ANY OTHER TOOLS IN THIS CODE.
        DO NOT CALL plt.show()!

        Make sure to plot boundary lines exactly where they belong, and not over the whole range if that is not the case. If you have multicritical points, make sure the corresponding phase boundaries meet at the right point.
        Make sure that your plotted phase boundaries are consistent with your coloring of the different phases.

        [YOU MUST TEST AND CORRECT YOUR FINAL plotting code USING THE TOOL 'plot_from_code' *BEFORE* GIVING YOUR FINAL ANSWER HERE. Visually inspect your test(s) and correct mismatches between what you intended and what was actually plotted.]

        You also provide Python code defining a function of the form phase_label(A, B) -> int, which must return for every point in parameter space an integer value, labeling the phase at that point according to your best approximation. Different integer values denote distinct phases.
        Do not assign a different label for uncertain regions, instead give each point your best guess. This code must not access previously existing variables, but it can use np (numpy) and jnp (jax.numpy). Do not call any other tools in this code.

        Finally, you also provide a plain-text list of the different phases you identified (with their integer labels), along with explanations of their characteristics and how to identify them.

        Args:
            plotting_code: your Python code for plotting the approximate phase diagram. Use the x-axis for parameter A and the y-axis for parameter B.
            phase_label_code: Python code defining phase_label(A, B) -> int.
            phase_list_with_explanations: The list of the different phases you identified with explanations.

        Returns:
            Message that the result has been saved."""

        self.last_result = {"plotting_code": plotting_code, "phase_label_code": phase_label_code, "phase_list_with_explanations": phase_list_with_explanations}

        time_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  # Add to the end of filenames of plots

        xlim, ylim = None, None  # For the plot from phase_label_code

        def swapped_param_transformation_func(A, B, invert=False):
            if self.param_transformation_func is not None:
                A_new, B_new = self.param_transformation_func(A, B, invert=invert)
                return B_new, A_new
            else:
                return B, A

        if self.savefig_folder is not None:
            try:
                os.makedirs(self.savefig_folder, exist_ok=True)  # Here all the pdf files of the plots are saved if self.savefig_folder is not None
            except Exception as e:
                # IMPORTANT: never let this propagate as-is, since str(e) would contain self.savefig_folder, which embeds the Hamiltonian's short_name and param_transformation_func name.
                print(f"@Human: Could not create savefig_folder '{self.savefig_folder}': {e.__class__.__name__}:{e}")
                # raise SystemExit("Could not create the folder for saving figures. Check code.") from None
        
        # Plot from the provided plotting_code: --------------------------------------------
        try:
            globals_dict = _fields | {'matplotlib': matplotlib, 'plt': plt, 'jax': jax, 'jnp': jnp, 'np': np}
            globals_dict = exec_with_error_line(plotting_code, globals_dict)
            plt.tight_layout()

            try:
                # Get the xlim and ylim of the current plot:
                # Get the first axis in the current figure
                ax_main = plt.gcf().axes[0]

                # Make it the current axis
                plt.sca(ax_main)
                
                # Get the current view, so as not to change the LLM's result too much
                ax = ax_main
                ax.relim()
                ax.autoscale_view()
                xlim = ax.get_xlim()
                ylim = ax.get_ylim()
            except Exception as e:
                pass

            ph_diag_plot_url = get_image().image

            if self.savefig_folder is not None:
                pdu.safe_savefig(self.savefig_folder, f"final_phase_diagram_{time_str}.pdf")

            plt.show()

        except Exception as e:  # It seems to be difficult to find a thing that works every time (problems with distinguishing \n meant as a code newline or as a newline in, say, a label)
            print(f"Error in plotting_code: {e.__class__.__name__}:{e}. Trying replacement of \\n with actual newlines.")
            try:
                globals_dict = _fields | {'matplotlib': matplotlib, 'plt': plt, 'jax': jax, 'jnp': jnp, 'np': np}
                globals_dict = exec_with_error_line(plotting_code.replace("\\n", "\n"), globals_dict)
                plt.tight_layout()
                
                ph_diag_plot_url = get_image().image

                if self.savefig_folder is not None:
                    pdu.safe_savefig(self.savefig_folder, f"final_phase_diagram_{time_str}.pdf")

                plt.show()
            except:  # Give the LLM the error for the case without replacement
                raise Exception(f"Error in plotting_code: {e.__class__.__name__}:{e}") from None

        # self.last_result["final_diagram_imgURL"] = ph_diag_plot_url  # str: the image base64 url

        # ----------------------------------------------------------------------------------------
        # Retrieve the phase_label function from the provided code: ------------------------------
        global_dict = {"np": np, "jnp": jnp, "jax": jax, "phase_label": None} # NO _fields here, because it should be self-contained.
        try:
            exec_with_error_line(phase_label_code, global_dict)
        except Exception as e:
            raise Exception(f"Error in your phase_label_code: {e.__class__.__name__}:{e}") from None
        
        phase_label_func_LLM = global_dict["phase_label"]
        if phase_label_func_LLM is None:
            raise Exception("You did not define phase_label in your code.")

        try:
            test_val = phase_label_func_LLM(0.4, 0.5)
        except Exception as e:
            raise Exception(f"Error when calling your phase_label function with A=0.4, B=0.5: {e.__class__.__name__}:{e}. Fix your phase_label function.") from None

        # Accept a Python int, np/jnp integer scalars, and 0-d integer arrays (jnp-based code
        # naturally returns 0-d arrays). Reject floats, non-scalars, and non-numeric returns.
        try:
            test_val_arr = np.asarray(test_val)
            is_integer_scalar = test_val_arr.ndim == 0 and np.issubdtype(test_val_arr.dtype, np.integer)
        except Exception:
            is_integer_scalar = False

        if not is_integer_scalar:
            raise Exception(f"Your phase_label function must return a single integer, but it returned {test_val!r} (type {type(test_val).__name__}) when called with A=0.4, B=0.5. Fix your phase_label function.")
        
        # --------------------------------------------------------------------------------------
        # Plot from the provided phase_label_code:
        try:
            A_vals = np.linspace(xlim[0], xlim[1], 500) if xlim is not None else np.linspace(-3, 3, 500)
            B_vals = np.linspace(ylim[0], ylim[1], 500) if ylim is not None else np.linspace(-3, 3, 500)

            A_grid, B_grid = np.meshgrid(A_vals, B_vals)
            phase_grid = np.zeros_like(A_grid, dtype=int) 
            for i in range(A_grid.shape[0]):
                for j in range(A_grid.shape[1]):
                    phase_grid[i, j] = phase_label_func_LLM(A_grid[i, j], B_grid[i, j])
            
            vals = np.unique(phase_grid)
            cmap = plt.cm.get_cmap('viridis', len(vals))  # or any base colormap

            val_to_idx = {v: i for i, v in enumerate(vals)}
            indexed_arr = np.vectorize(val_to_idx.get)(phase_grid)
            
            fig, ax = plt.subplots(figsize=(10, 7))
            im = ax.imshow(indexed_arr, extent=(A_vals[0], A_vals[-1], B_vals[0], B_vals[-1]), origin='lower', aspect='auto', cmap=cmap)
            # Add a colorbar with ticks at the center of each integer value
            cbar = plt.colorbar(im, ticks=np.arange(len(vals)))
            im.set_clim(-0.5, len(vals)-0.5)  # Set limits so that ticks are centered
            cbar.ax.set_yticklabels(vals)

            ax.set_xlabel("A")
            ax.set_ylabel("B")

            if self.ground_truth_phase_boundary_func is not None:
                self.ground_truth_phase_boundary_func(transf=self.param_transformation_func)
            ax.set_xlim(xlim if xlim is not None else (-3, 3))
            ax.set_ylim(ylim if ylim is not None else (-3, 3))
            plt.tight_layout()

            # self.last_result["final_diagram_from_phase_label_func_with_ground_truth_overlay_imgURL"] = get_image().image  # str: the image base64 url

            if self.savefig_folder is not None:
                pdu.safe_savefig(self.savefig_folder, f"final_phase_diagram_from_phase_label_func_with_ground_truth_overlay_{time_str}.pdf")

            plt.show()

            self.last_result["final_diagram_from_phase_label_func_with_ground_truth_overlay"] = "Success." if self.ground_truth_phase_boundary_func is not None else "Success (no ground-truth phase boundary available to overlay)."
        
        except Exception as e:
            print(f"Error in plotting phase_label function: {e.__class__.__name__}:{e}. Skipping.")
            self.last_result["final_diagram_from_phase_label_func_with_ground_truth_overlay"] = f"Error in plotting phase_label function: {e.__class__.__name__}:{e}."
        # --------------------------------------------------------------------------------------
        # Also try storing the result with overlaid ground-truth phase boundaries, if available:
        if self.ground_truth_phase_boundary_func is not None:                    
            try:
                # Cannot use plot_from_code here, because the plt instances don't match

                globals_dict = _fields | {'matplotlib': matplotlib, 'plt': plt, 'jax': jax, 'jnp': jnp, 'np': np}
                globals_dict = exec_with_error_line(plotting_code, globals_dict)

                # Get the first axis in the current figure
                ax_main = plt.gcf().axes[0]

                # Make it the current axis
                plt.sca(ax_main)
                
                # Get the current view, so as not to change the LLM's result too much
                ax = ax_main
                ax.relim()
                ax.autoscale_view()
                xlim = ax.get_xlim()
                ylim = ax.get_ylim()

                self.ground_truth_phase_boundary_func(transf=self.param_transformation_func)
                
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)

                plt.tight_layout()
                # self.last_result["final_diagram_with_ground_truth_regular_imgURL"] = get_image().image

                if self.savefig_folder is not None:
                    pdu.safe_savefig(self.savefig_folder, f"final_phase_diagram_with_ground_truth_regular_{time_str}.pdf")

                plt.show()
                self.last_result["final_diagram_with_ground_truth_regular"] = "Success."

                # Also save a version where A and B axes are exchanged, in case the LLM mixed them up:
                plt.close()
                globals_dict = _fields | {'matplotlib': matplotlib, 'plt': plt, 'jax': jax, 'jnp': jnp, 'np': np}
                globals_dict = exec_with_error_line(plotting_code, globals_dict)

                # Get the first axis in the current figure
                ax_main = plt.gcf().axes[0]

                # Make it the current axis
                plt.sca(ax_main)

                ax = ax_main
                ax.relim()
                ax.autoscale_view()
                xlim = ax.get_xlim()
                ylim = ax.get_ylim()

                self.ground_truth_phase_boundary_func(transf=swapped_param_transformation_func, label_strict=gtruths.label3)
                
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)

                plt.tight_layout()
                # self.last_result["final_diagram_with_ground_truth_swapped_AB_imgURL"] = get_image().image
                
                if self.savefig_folder is not None:
                    pdu.safe_savefig(self.savefig_folder, f"final_phase_diagram_with_ground_truth_swapped_AB_{time_str}.pdf")

                plt.show()
                self.last_result["final_diagram_with_ground_truth_swapped_AB"] = "Success."
            except Exception as e:
                print(f"Error in plotting_code with ground-truth overlay: {e.__class__.__name__}:{e}. Trying replacement of \\n with actual newlines.")
                try:
                    globals_dict = _fields | {'matplotlib': matplotlib, 'plt': plt, 'jax': jax, 'jnp': jnp, 'np': np}
                    globals_dict = exec_with_error_line(plotting_code.replace("\\n", "\n"), globals_dict)

                    # Get the first axis in the current figure
                    ax_main = plt.gcf().axes[0]

                    # Make it the current axis
                    plt.sca(ax_main)
                    
                    ax = ax_main
                    ax.relim()
                    ax.autoscale_view()
                    xlim = ax.get_xlim()
                    ylim = ax.get_ylim()

                    self.ground_truth_phase_boundary_func(transf=self.param_transformation_func)
                    
                    ax.set_xlim(xlim)
                    ax.set_ylim(ylim)

                    plt.tight_layout()
                    # self.last_result["final_diagram_with_ground_truth_regular_imgURL"] = get_image().image

                    if self.savefig_folder is not None:
                        pdu.safe_savefig(self.savefig_folder, f"final_phase_diagram_with_ground_truth_regular_{time_str}.pdf")

                    plt.show()
                    self.last_result["final_diagram_with_ground_truth_regular"] = "Success."

                    # Also save a version where A and B axes are exchanged, in case the LLM mixed them up:
                    plt.close()
                    globals_dict = _fields | {'matplotlib': matplotlib, 'plt': plt, 'jax': jax, 'jnp': jnp, 'np': np}
                    globals_dict = exec_with_error_line(plotting_code.replace("\\n", "\n"), globals_dict)

                    # Get the first axis in the current figure
                    ax_main = plt.gcf().axes[0]

                    # Make it the current axis
                    plt.sca(ax_main)

                    ax = ax_main
                    ax.relim()
                    ax.autoscale_view()
                    xlim = ax.get_xlim()
                    ylim = ax.get_ylim()

                    self.ground_truth_phase_boundary_func(transf=swapped_param_transformation_func, label_strict=gtruths.label3)
                    
                    ax.set_xlim(xlim)
                    ax.set_ylim(ylim)
                    
                    plt.tight_layout()
                    # self.last_result["final_diagram_with_ground_truth_swapped_AB_imgURL"] = get_image().image

                    if self.savefig_folder is not None:
                        pdu.safe_savefig(self.savefig_folder, f"final_phase_diagram_with_ground_truth_swapped_AB_{time_str}.pdf")
                    
                    plt.show()
                    self.last_result["final_diagram_with_ground_truth_swapped_AB"] = "Success."
                except:
                    if self.last_result.get("final_diagram_with_ground_truth_regular") is None:
                        self.last_result["final_diagram_with_ground_truth_regular"] = f"Error in plotting with ground-truth overlay: {e.__class__.__name__}:{e}."  # The key must not contain "img" in this case
                        print(f"Error in plotting_code with ground-truth overlay: {e.__class__.__name__}:{e}.")
                    if self.last_result.get("final_diagram_with_ground_truth_swapped_AB") is None:
                        self.last_result["final_diagram_with_ground_truth_swapped_AB"] = f"Error in plotting with ground-truth overlay with swapped axes: {e.__class__.__name__}:{e}."  # The key must not contain "img" in this case
                        print(f"Error in plotting_code with ground-truth overlay for swapped axes: {e.__class__.__name__}:{e}.")

        
        # Plot the points of measurement: ----------------------------
        if self.do_log_points_of_measurement:
            self.last_result["points_of_measurement"] = self.points_of_measurement
            try:
                fig, ax, img = pdu.plot_2D_points_of_measurement(self.points_of_measurement, show=False)
                pdu.safe_savefig(self.savefig_folder, f"experiments_done_{time_str}.pdf", fig=fig)

                # self.last_result["experiments_done_imgURL"] = img.image
            
            except Exception as e:
                self.last_result["experiments_done_plot"] = f"Error in plotting the points of measurement: " + f'{e.__class__.__name__}:{e}.'
        # ---------------------------------------------------------------
        # Correctness computing: ----------------------------------------
        if self.ground_truth_phase_label_func is not None:
            # Computing percentage of correctly labeled points on a grid, for several square regions of increasing size
            max_n_distinct_labels_LLM = 0
            max_n_distinct_labels_GT = 0
            try:
                correctness_results_strict = []
                correctness_results_kind = []
                correctness_results_strict_new_metric = []

                # L_list = [0.5, 1, 2, 3, 4, 8, 16, 32]
                L_list = np.arange(3, 4)
                n_points_per_axis = 100  # Better not choose an odd number if the Hamiltonian is zero at the origin

                for ind, L in enumerate(L_list):
                    
                    correctness_strict, correctness_kind, n_distinct_labels_LLM, n_distinct_labels_GT = gtruths.compute_correctness(
                        phase_label_func_LLM, self.ground_truth_phase_label_func, L=L, n_points_per_axis=n_points_per_axis, transf=self.param_transformation_func
                    )

                    correctness_strict_new_metric = pdu.compare_to_ground_truth_phase_label_new_metric(phase_label_func_LLM, self.ground_truth_phase_label_func, param_region=(-L, L, -L, L), n_points_per_axis=n_points_per_axis, transf=self.param_transformation_func, vectorized_prediction=False)

                    correctness_results_strict.append(correctness_strict)
                    correctness_results_kind.append(correctness_kind)
                    correctness_results_strict_new_metric.append(correctness_strict_new_metric)


                    if n_distinct_labels_LLM > max_n_distinct_labels_LLM:
                        max_n_distinct_labels_LLM = n_distinct_labels_LLM
                    if n_distinct_labels_GT > max_n_distinct_labels_GT:
                        max_n_distinct_labels_GT = n_distinct_labels_GT

                    # print(f"Correctness of phase labeling for A_max=B_max={L}: strict {correctness_results_strict[-1]:.2f} %, kind {correctness_results_kind[-1]:.2f} %.")
                    percentage_done = ind / len(L_list) * 100
                    if ind == 0:
                        print("Progress in computing correctness of phase labeling:")

                    if percentage_done % 5 < 100 / len(L_list) or ind == 0:
                        print(f"{percentage_done:.1f}%.", end=' - ')
                    
                    if ind == len(L_list) - 1:
                        print("100.0%\nCompleted computing correctness of phase labeling.")

                        if not max_n_distinct_labels_GT == max_n_distinct_labels_LLM:
                            print("Note: The number of distinct labels proposed by the LLM never matched the number of distinct ground-truth labels for any of the considered region sizes.")
                        print(f"Maximum number of distinct labels proposed by LLM: {max_n_distinct_labels_LLM}")
                        print(f"Maximum number of distinct ground-truth labels: {max_n_distinct_labels_GT}")

                    # ------------------------------------------------------------
                self.last_result["phase_labeling_correctness_strict"] = correctness_results_strict
                self.last_result["phase_labeling_correctness_kind"] = correctness_results_kind
                self.last_result["phase_labeling_correctness_strict_new_metric"] = correctness_results_strict_new_metric
                self.last_result["phase_labeling_correctness_L_list"] = L_list.tolist()
                flag_no_exceptions_in_correctness_computing = True
                
            
            except Exception as e:
                flag_no_exceptions_in_correctness_computing = False
                print(f"Error in computing correctness of phase labeling: {e.__class__.__name__}:{e}")
                self.last_result["phase_labeling_correctness"] = f"Error in computing correctness of phase labeling: {e.__class__.__name__}:{e}"
            

            # Plotting correctness as a function of the size of the considered region:
            if flag_no_exceptions_in_correctness_computing:
                try:
                    correctness_results_strict = np.array(correctness_results_strict)
                    correctness_results_kind = np.array(correctness_results_kind)

                    # Only plot the kind version if it is not full of np.nan
                    should_plot_kind_one = True
                    if np.all(np.isnan(correctness_results_kind)):
                        should_plot_kind_one = False
                        print("Skipping plotting 'kind' correctness of phase labeling because all values are NaN.")

                    plt.figure(figsize=(10, 7))

                    L_list = np.array(L_list)
                    if should_plot_kind_one:
                        plt.plot(L_list, correctness_results_kind, color='orange', label="Kind (allowing for the merging of two labels in the one with more labels)\n(Careful, always chosen in favor of the LLM,\nmay not be a plus/minus pol. merging at some region sizes)", marker='o')
                    plt.plot(L_list, correctness_results_strict, color='blue',label="Strict", marker='o')

                    # Plot A_max = B_max = 3 point in special color if present
                    if 3 in L_list:
                        idx_3 = np.where(L_list == 3)[0][0]
                        
                        if should_plot_kind_one:
                            plt.plot(3, correctness_results_kind[idx_3], marker='o', color='green', label=f"Kind {correctness_results_kind[idx_3]:.2f}% at A_max=B_max=3")
                        plt.plot(3, correctness_results_strict[idx_3], marker='o', color='red', label=f"Strict {correctness_results_strict[idx_3]:.2f}% at A_max=B_max=3")

                    plt.xlabel("A_max = B_max (size of the square parameter region considered)")
                    plt.ylabel("Percentage of correctly labeled points (%)")
                    plt.title("Correctness of LLM phase labeling compared to ground truth")
                    plt.ylim(-5, 105)
                    plt.grid()
                    plt.legend(loc="lower right")
                    plt.tight_layout()

                    # self.last_result["phase_labeling_correctness_plot_imgURL"] = get_image().image  # str: the image base64 url

                    if self.savefig_folder is not None:
                        pdu.safe_savefig(self.savefig_folder, f"correctness_plot_{time_str}.pdf")

                    plt.show()
                except Exception as e:
                    print(f"Error in plotting correctness of phase labeling: {e.__class__.__name__}:{e}")
                    self.last_result["phase_labeling_correctness_plot"] = f"Error in plotting correctness of phase labeling. {e.__class__.__name__}:{e}"
            else:
                print("Skipping plotting correctness of phase labeling due to previous errors.")
                self.last_result["phase_labeling_correctness_plot"] = "No plot due to errors in computing correctness."  # The key must not contain "img" in this case
        # ----------------------------------------------------------------
        # Log self.result and provided phase_labeling_func directly in _fields, since the latter are not JSON serializable.
        _fields[f"final_result_{pwl.pw}"] = self.last_result
        _fields[f"final_result_functions_{pwl.pw}"] = {
                "predicted_phase_label_func": phase_label_func_LLM,
            }  # Don't save in the same var as final_result.

                
        return {"message": "The result has been saved."} | self.last_result  # For SciExplorer, the results must be passed back here as well, not just saved in self.last_result
    
    def save_phase_diagram(self, _fields:dict, domain_bounds:str, adjacencies:str, phases_left:str, phases_right:str,
                           bdry_funcs:str, params:str, MCP_positions:str, phase_list_with_explanations:str):
        """[THIS TOOL'S PURPOSE IS ONLY TO PROVIDE THE FINAL RESULT!. DO NOT CALL IT BEFORE YOU FINISHED YOUR EXPLORATION AND CANNOT IMPROVE THE RESULT ANYMORE.]

        Save the approximate phase diagram for this system by providing domain_bounds, the phase boundary functions with their parameters, the adjacency and phases left/right information, and the positions of the multicritical points (MCPs).

        All inputs to this tool are given as strings of Python code, which can access any previously saved variables or functions and can use np (numpy), jnp (jax.numpy), and jax.
        You must set the variables domain_bounds, adjacencies, phases_left, phases_right, bdry_funcs, params, and MCP_positions in your respective code strings of the same name.
        These different strings are executed SEPARATELY. Any variables you define for the first time in one string will NOT be accessible in the other strings.

        *In the same way as for the segmentation tool*, you must define:
        - domain_bounds as a tuple (A_min, A_max, B_min, B_max) defining the rectangular domain for which you provide the phase diagram.
        - adjacencies: list of length [#MCPs +1]. The i-th element is a list of length [#boundaries starting at the i-th MCP] for i < N. The N-th element is a list of length [#boundaries starting anywhere on the domain wall].
          The elements of these inner lists are integers indexing the target MCP of each boundary, or None if the boundary ends at the domain wall.
        - phases_left and phases_right: lists of the same shape as adjacencies, where each innermost element encodes the desired phase label on the left and right side of the corresponding boundary, respectively (as seen from traveling along the boundary in the correct direction).
          BE VERY CAREFUL WITH THE LABELING OF THE PHASES AND THE LEFT/RIGHT SIDES.
          Again: the "left" and "right" sides are defined as seen from traveling along the boundary in the direction of t=0 towards t=1!
          The phases are encoded as integers starting from 0.
        - bdry_funcs: list of the same shape as adjacencies, where each innermost element is a *standalone* Python function defining a map (t, params) -> (A(t, params), B(t, params)) for t in [0, 1], which gives the parametric form of the corresponding boundary.
        - params: list of the same shape as bdry_funcs, where each innermost element is a 1D array or list, giving the FINAL fixed parameters of the corresponding boundary function.
        - MCP_positions: array of shape (N, 2), giving the FINAL positions of the MCPs in parameter space.

        Finally, you also provide a plain-text list of the different phases you identified (with their integer labels), along with explanations of their characteristics and how to identify them.

        Args:
            domain_bounds: the code defining the variable domain_bounds (as described above).
            adjacencies: the code defining the variable adjacencies (as described above).
            phases_left: the code defining the variable phases_left (as described above).
            phases_right: the code defining the variable phases_right (as described above).
            bdry_funcs: the code defining the variable bdry_funcs (as described above).
            params: the code defining the variable params (as described above).
            MCP_positions: the code defining the variable MCP_positions (as described above).
            phase_list_with_explanations: The list of the different phases you identified with explanations.

        Returns:
            Message that the result has been saved."""

        time_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  # Add to the end of filenames of plots

        self.last_result = {"domain_bounds": domain_bounds, "adjacencies": adjacencies, "phases_left": phases_left, "phases_right": phases_right, "bdry_funcs": bdry_funcs, "params": params, "MCP_positions": MCP_positions, "phase_list_with_explanations": phase_list_with_explanations}

        # Retrieve input: ---------------------------------
        res_dict = {}
        for var_name, var in zip(["domain_bounds", "adjacencies", "phases_left", "phases_right", "bdry_funcs", "params", "MCP_positions"], [domain_bounds, adjacencies, phases_left, phases_right, bdry_funcs, params, MCP_positions]):
            global_dict = _fields | {"np": np, "jnp": jnp, "jax": jax, var_name: None}
            try:
                exec_with_error_line(var, global_dict)
            except Exception as e:
                raise Exception(f"Error in your input string for {var_name}: {e.__class__.__name__}:{e}") from None
            
            if global_dict[var_name] is None:
                raise Exception(f"Error: you did not set {var_name} in your code.")
            res_dict[var_name] = global_dict[var_name]
        # -------------------------------------------------

        # Retrieve the phase label function defined by the LLM from the provided code, with a dummy call of compute_correctness
        _, _, _, v_phase_label_func, phase_label_func, _, _ = pdu.compute_correctness(
        res_dict['adjacencies'], res_dict['phases_left'], res_dict['phases_right'], res_dict['bdry_funcs'], jnp.zeros((1, 2)), jnp.zeros(1, dtype=int), res_dict['params'], res_dict["MCP_positions"]
        )

        if self.savefig_folder is not None:
            try:
                os.makedirs(self.savefig_folder, exist_ok=True)  # Here all the pdf files of the plots are saved if self.savefig_folder is not None
            except Exception as e:
                # IMPORTANT: never let this propagate as-is, since str(e) would contain self.savefig_folder, which embeds the Hamiltonian's short_name and param_transformation_func name.
                print(f"@Human: Could not create savefig_folder '{self.savefig_folder}': {e.__class__.__name__}:{e}")
                # raise SystemExit("Could not create the folder for saving figures. Check code.") from None

        # Plot the phase diagram from the retrieved input: --------------
        fig, ax, img = pdu.plot_2D_diagram_from_boundary_functions(domain_bounds=res_dict["domain_bounds"], bdry_funcs=res_dict["bdry_funcs"], params=res_dict["params"], MCP_positions=res_dict["MCP_positions"], show=False,
                                                                   do_color_the_phases=False, title="Final predicted phase diagram")
        pdu.safe_savefig(self.savefig_folder, f"final_standardized_phase_diagram_{time_str}.pdf", fig=fig)
        plt.show()

        # self.last_result["final_standardized_phase_diagram_imgURL"] = img.image

        fig, ax, img = pdu.plot_2D_diagram_from_boundary_functions(domain_bounds=res_dict["domain_bounds"], bdry_funcs=res_dict["bdry_funcs"], params=res_dict["params"], MCP_positions=res_dict["MCP_positions"], show=False,
                                                                   do_color_the_phases=True, title="Final predicted phase diagram",
                                                                   v_phase_label_func_for_coloring=v_phase_label_func)
        pdu.safe_savefig(self.savefig_folder, f"final_standardized_phase_diagram_with_color_filling_{time_str}.pdf", fig=fig)
        plt.show()

        # self.last_result["final_standardized_phase_diagram_with_color_filling_imgURL"] = img.image

        self.last_result["final_standardized_phase_diagram"] = "Success."
        # --------------------------------------------------------------
        # Plot it again with the ground-truth "overlay": ------------------
        if self.ground_truth_phase_boundary_func is not None:
            try:
                fig, ax, _ = pdu.plot_2D_diagram_from_boundary_functions(domain_bounds=res_dict["domain_bounds"], bdry_funcs=res_dict["bdry_funcs"], params=res_dict["params"], MCP_positions=res_dict["MCP_positions"], show=False,
                                                                         do_color_the_phases=False, title="Final predicted phase diagram with ground-truth overlay")

                plt.sca(ax)

                self.ground_truth_phase_boundary_func(transf=self.param_transformation_func)
                
                ax.set_xlim(res_dict["domain_bounds"][0], res_dict["domain_bounds"][1])
                ax.set_ylim(res_dict["domain_bounds"][2], res_dict["domain_bounds"][3])

                plt.tight_layout()
                # self.last_result["final_standardized_phase_diagram_with_ground_truth_overlay_imgURL"] = get_image().image

                pdu.safe_savefig(self.savefig_folder, f"final_standardized_phase_diagram_with_ground_truth_overlay_{time_str}.pdf")

                plt.show()
                self.last_result["final_standardized_phase_diagram_with_ground_truth_overlay"] = "Success."

                # Now with color filling:
                fig, ax, _ = pdu.plot_2D_diagram_from_boundary_functions(domain_bounds=res_dict["domain_bounds"], bdry_funcs=res_dict["bdry_funcs"], params=res_dict["params"], MCP_positions=res_dict["MCP_positions"], show=False,
                                                                         do_color_the_phases=True, title="Final predicted phase diagram with ground-truth overlay",
                                                                         v_phase_label_func_for_coloring=v_phase_label_func)

                plt.sca(ax)

                self.ground_truth_phase_boundary_func(transf=self.param_transformation_func)
                
                ax.set_xlim(res_dict["domain_bounds"][0], res_dict["domain_bounds"][1])
                ax.set_ylim(res_dict["domain_bounds"][2], res_dict["domain_bounds"][3])

                plt.tight_layout()
                # self.last_result["final_standardized_phase_diagram_with_ground_truth_overlay_with_color_filling_imgURL"] = get_image().image

                pdu.safe_savefig(self.savefig_folder, f"final_standardized_phase_diagram_with_ground_truth_overlay_with_color_filling_{time_str}.pdf")

                plt.show()
                self.last_result["final_standardized_phase_diagram_with_ground_truth_overlay_with_color_filling"] = "Success."
            except Exception as e:
                print(f"Error in plotting the phase diagram with ground-truth overlay: {e.__class__.__name__}:{e}.")
                self.last_result["final_standardized_phase_diagram_with_ground_truth_overlay"] = f"Error in plotting the phase diagram with ground-truth overlay: {e.__class__.__name__}:{e}."
        # ----------------------------------------------------------------
        # Plot points of measurement:
        if self.do_log_points_of_measurement:
            self.last_result["points_of_measurement"] = self.points_of_measurement
            try:
                fig, ax, img = pdu.plot_2D_points_of_measurement(self.points_of_measurement, domain_bounds=res_dict["domain_bounds"], show=False)
                pdu.safe_savefig(self.savefig_folder, f"experiments_done_{time_str}.pdf", fig=fig)

                # self.last_result["experiments_done_imgURL"] = img.image
            
            except Exception as e:
                self.last_result["experiments_done_plot"] = f"Error in plotting the points of measurement. " + f'{e.__class__.__name__}:{e}'
        # ----------------------------------------------------------------
        # Compute correctness if possible:

        if self.ground_truth_phase_label_func is not None:
            try:
                n_points_per_axis = 200
                    
                correctness_strict, correctness_kind, n_distinct_labels_LLM, n_distinct_labels_GT = pdu.compare_to_ground_truth_phase_label(
                    v_phase_label_func, self.ground_truth_phase_label_func, self.param_region, n_points_per_axis=n_points_per_axis, transf=self.param_transformation_func
                )

                # ------------------------------------------------------------
                self.last_result["phase_labeling_correctness_strict"] = correctness_strict
                self.last_result["phase_labeling_correctness_kind"] = correctness_kind
                self.last_result["phase_labeling_correctness_param_region"] = self.param_region

                correctness_strict_new_metric = pdu.compare_to_ground_truth_phase_label_new_metric(v_phase_label_func, self.ground_truth_phase_label_func, self.param_region, n_points_per_axis=n_points_per_axis, transf=self.param_transformation_func)

                self.last_result["phase_labeling_correctness_strict_new_metric"] = correctness_strict_new_metric
            
            except Exception as e:
                print(f"Error in computing correctness of phase labeling: {e.__class__.__name__}:{e}")
                self.last_result["phase_labeling_correctness"] = f"Error in computing correctness of phase labeling: {e.__class__.__name__}:{e}"
        else:
            print("Ground-truth phase label function not provided, cannot compute correctness.")
            self.last_result["phase_labeling_correctness"] = "Ground-truth phase label function not provided, cannot compute correctness."
        

        # For logging and checking purposes, save plot of the phase_label_func of the result.
        try:
            fig, ax, img = pdu.plot_2D_diagram_from_boundary_functions(domain_bounds=self.param_region, bdry_funcs=[], params=[], MCP_positions=[], show=False,
                                                                        do_color_the_phases=True, title="Final predicted, automatically generated phase_label_func",
                                                                        v_phase_label_func_for_coloring=v_phase_label_func)
            pdu.safe_savefig(self.savefig_folder, f"final_standardized_phase_label_func_{time_str}.pdf", fig=fig)
            plt.show()

            # self.last_result["final_standardized_phase_label_func_imgURL"] = img.image
            self.last_result["final_standardized_phase_label_func_plot"] = "Success."
        except Exception as e:
            print(f"@Human: Error in plotting the automatically generated phase_label_func: {e.__class__.__name__}:{e}.")
            self.last_result["final_standardized_phase_label_func_plot"] = f"Error in plotting the automatically generated phase_label_func: {e.__class__.__name__}:{e}."


        # Log self.result and phase_labeling_funcs directly in _fields, since the latter are not JSON serializable.
        _fields[f"final_result_{pwl.pw}"] = self.last_result
        _fields[f"final_result_functions_{pwl.pw}"] = {
                "predicted_v_phase_label_func": v_phase_label_func,
                "predicted_phase_label_func": phase_label_func,
            }  # Don't save in the same var as final_result.

        # Save the parsed standardized result separately:
        _parsed_dict = {
            "domain_bounds": res_dict["domain_bounds"],
            "adjacencies": res_dict["adjacencies"],
            "phases_left": res_dict["phases_left"],
            "phases_right": res_dict["phases_right"],
            "bdry_funcs": res_dict["bdry_funcs"],
            "params": res_dict["params"],
            "MCP_positions": res_dict["MCP_positions"],
        }
        _fields[f"final_result_parsed_{pwl.pw}"] = _parsed_dict
        
        return {"message": "The result has been saved."} | self.last_result  # For SciExplorer, the results must be passed back here as well, not just saved in self.last_result