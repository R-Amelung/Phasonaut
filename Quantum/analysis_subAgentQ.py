from phasonaut.api_keys import OPENAI_API_KEY, GOOGLE_API_KEY, ANTHROPIC_API_KEY
import os 
os.environ['OPENAI_API_KEY'] = OPENAI_API_KEY
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
os.environ["ANTHROPIC_API_KEY"] = ANTHROPIC_API_KEY

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic

import jax.numpy as jnp
from sciexplorer.runs.linear_exploration import run_exploration

import phasonaut.execute_code_docstrings_Q as excodeQ
import phasonaut.intermediate_prompts as inter_prompts
import analysis_subAgentQ_system_prompts as sys_prompts_analysis_agentQ

from sciexplorer.tools.coding_tools import exec_with_error_line
import sciexplorer.utils as utils
import phasonaut.analysis_tool_wrappers as analysis

import functools
from sciexplorer.tools.tool_utils import run_with_timeout # wrapper to add timeouts to tool calls
import time
import datetime

import phasonaut.phase_diagram_utils as pdu
import jax
import phasonaut.plot_from_code_docstrings as pfcdoc
from quantum_spins import QuantumSpinSystem, parse_operator_labels
import copy
import gc

import time
import signal

import phasonaut.pw_logging as pwl


AI_MODEL_KWARGS = None  # Must be set before calling the tool, ie before starting an exploration where this tool is used.
AI_MODEL_INVOKE_KWARGS = None  # Must be set before calling the tool, ie before starting an exploration where this tool is used.
# IMPORTANT: MUST BE FROM THE SAME MODEL FAMILY AS THE MODEL USED IN THE EXPLORATION, since some global variables in the sciexplorer 
MAX_ITERATIONS = 40  # This is the default value. Must be changed before calling tool if desired.
MAX_TOOL_USES = MAX_ITERATIONS * 4  # This is the default value. Must be changed before calling tool if desired.
TIMEOUT = 500  # This is the timeout for any calls done by the sub-agent
FOLDER = None  # Must be set beforehand to know where to save the results files from the sub-agent, for logging purposes.
# FOLDER should be the same folder as the one given as the 'save_path' argument in the call to run_exploration in the main agent. Here, we automatically create a subfolder 'AnalysisSubAgentExplorations' with sub-subfolders for each call of the analysis agent.
CALL_n = 0  # Count the calls for logging, even those that fail due to bad input.

MODEL_TYPE = None  # openai or anthropic or gemini. Must be set before calling the tool, ie before starting an exploration where this tool is used.

ONLY_PERMIT_SINGLE_TIME_USE_OF_AGENT = True  # If True, only one successful analysis agent call going all the way through without errors is allowed. Calling several times because of bad input is allowed.

DO_ADD_PTS_OF_MEAS_TO_MAIN_AGENT_LOGGING = False  # If True, the points of measurement from the analysis agent are added to the main agent's list of points of measurement.

SYSTEM_PROMPT = sys_prompts_analysis_agentQ.best
INTERMEDIATE_PROMPTS = inter_prompts.single_msg_v1

# FULL_LATTICE_DESCRIPTION = None  # Not needed for quantum, since the info is in the experiment instance.

EXPERIMENT = None  # Must be set before calling the tool. Instance of the experiment (NOT a copy)

MAX_EXPERIMENTS = None  # Must be set before calling the tool. In contrast to the classical run, the sub-agent must be allowed to perform experiments at specific points in the parameter space.
# This number is the maximum budget of the analysis agent. Any remaining budget will be returned to the main agent.
# Typically, give the analysis agent half the total budget.

RETURN_BYPASS_ZIPFILE_CALLN = None   # If set to a tuple (string, int), return the results from the given zip file (of the MAIN agent's fields) and call number instead of running the analysis agent.
# The logged operators are re-defined in the main agent's EXPERIMENT instance from their codes, and the logged 'added_remaining_budget' is added to the main agent's budget,
# exactly as if the analysis agent had really run. Nothing new is logged for the analysis agent (it would only be a copy of the logged results).


def print_del(text):
    print((("-" * 100) + "\n") * 3)
    print(text)
    print((("-" * 100) + "\n") * 3)


def _return_bypass_results():
    """Return the logged results of a previous analysis agent call instead of running the agent (see RETURN_BYPASS_ZIPFILE_CALLN).
    Applies the same side effects to the main agent's EXPERIMENT instance as a real run: defines the operators and adds the remaining budget."""

    _zipfile, _call_n = RETURN_BYPASS_ZIPFILE_CALLN
    try:
        _, _, _result_bypass, _functions_bypass = pdu.read_single_anag_call_log(_zipfile, _call_n, read_functions=True)
    except Exception as e:
        raise SystemExit(f"@Human: RETURN_BYPASS_ZIPFILE_CALLN is set, but the log zip '{_zipfile}' could not be read: {e.__class__.__name__}:{e}") from None

    if _result_bypass is None or _functions_bypass is None:
        raise SystemExit(f"@Human: RETURN_BYPASS_ZIPFILE_CALLN is set, but the logged results and/or result functions of call {_call_n} were not found in {_zipfile}.")

    result_keys_to_return = ["operator_labels", "operator_codes", "exp_values_to_phase_code", "descriptions", "phase_list_with_explanations", "n_experiments_done_by_agent", "added_remaining_budget"]
    missing_keys = [k for k in result_keys_to_return if k not in _result_bypass] + [k for k in ["exp_values_to_phase"] if k not in _functions_bypass]
    if missing_keys:
        raise SystemExit(f"@Human: RETURN_BYPASS_ZIPFILE_CALLN is set, but the logged results of call {_call_n} in {_zipfile} are missing the keys {missing_keys}. Is this a log of the quantum analysis agent?")

    expv_to_phase_func = _functions_bypass["exp_values_to_phase"]
    op_labels = _result_bypass["operator_labels"]
    operator_codes = _result_bypass["operator_codes"]
    added_remaining_budget = _result_bypass["added_remaining_budget"]
    n_experiments_done_by_agent = _result_bypass["n_experiments_done_by_agent"]

    if not callable(expv_to_phase_func):
        raise SystemExit(f"@Human: RETURN_BYPASS_ZIPFILE_CALLN is set, but the logged 'exp_values_to_phase' of call {_call_n} in {_zipfile} is not callable.")

    if set(op_labels) != set(operator_codes):
        raise SystemExit(f"@Human: RETURN_BYPASS_ZIPFILE_CALLN is set, but the logged operator labels {op_labels} do not match the keys of the logged operator codes {list(operator_codes)}.")

    if not isinstance(added_remaining_budget, (int, np.integer)) or added_remaining_budget < 0:
        raise SystemExit(f"@Human: RETURN_BYPASS_ZIPFILE_CALLN is set, but the logged added_remaining_budget ({added_remaining_budget!r}) is not a non-negative integer.")

    # The logged budget split need not match the current one (e.g. a different total budget). Use the logged values anyway, as requested, but warn.
    if n_experiments_done_by_agent + added_remaining_budget != MAX_EXPERIMENTS:
        print(f"@Human: WARNING: in the logged call, the analysis agent used {n_experiments_done_by_agent} experiments and returned {added_remaining_budget}, "
              f"which sums to {n_experiments_done_by_agent + added_remaining_budget}, but the current MAX_EXPERIMENTS of the analysis agent is {MAX_EXPERIMENTS}. "
              f"The logged added_remaining_budget={added_remaining_budget} is added to the main agent's budget anyway.")

    if DO_ADD_PTS_OF_MEAS_TO_MAIN_AGENT_LOGGING:
        print("@Human: WARNING: DO_ADD_PTS_OF_MEAS_TO_MAIN_AGENT_LOGGING is True, but the points of measurement of the analysis agent are not available in the main agent's log, "
              "so they are NOT added to the main agent's points of measurement in bypass mode.")

    # (Over-)Write the operators into the main agent's EXPERIMENT instance, from their codes (the matrices themselves are not logged).
    # The solver re-computes them automatically for other N, exactly as for the operators copied over in a real run.
    for op in op_labels:
        try:
            EXPERIMENT.solver.set_operator(op, operator_codes[op])
        except Exception as e:
            raise SystemExit(f"@Human: RETURN_BYPASS_ZIPFILE_CALLN is set, but the logged operator '{op}' could not be defined in the main agent's experiment: {e.__class__.__name__}:{e}") from None

    EXPERIMENT.max_experiments += int(added_remaining_budget)

    print_del(f"@Human: BYPASS ACTIVE: not running the analysis sub-agent. Returning the logged results of call {_call_n} from {_zipfile}.\n"
              f"Defined the operators {op_labels} in the main agent's experiment and added the logged remaining budget of {added_remaining_budget} "
              f"(main agent's max_experiments is now {EXPERIMENT.max_experiments}). Nothing new is logged for the analysis agent.")

    # Same keys and key order as the return_dict of a real run.
    return_dict = {k: _result_bypass[k] for k in result_keys_to_return[:5]} | {
        "exp_values_to_phase": expv_to_phase_func,
        "n_experiments_done_by_agent": n_experiments_done_by_agent,
        "added_remaining_budget": added_remaining_budget,
    }

    return return_dict


# This is a tool for the main agent:
def order_analysis_agent(_fields:dict):
    """Charge an analysis agent with the task of analyzing the experimental system.
    By performing experiments, the agent tells you what types of phases are present in the system, and defines relevant operators and a suggested function mapping expectation values of these operators to predicted phases.
    There is no timeout restriction for this agent.

    The analysis agent has its own experiment budget, which is separate from yours. Any remaining budget of the agent will be added to yours when the agent is done.

    The agent returns to you:
    - a list of relevant operator labels, which you can directly use in subsequent experiments to measure the expectation values of these operators. The operators are automatically added to your available labels, you do not need to re-set them.
    - a dict of corresponding operator codes (as strings of Python code). These are just for inspection; you can readily use the operator labels in subsequent experiments.
    - a ready-to-use Python function 'exp_values_to_phase' that maps dicts of expectation values of the operators to predicted phase labels, with suggested default threshold values for distinguishing between phases.
      This function has the signature exp_values_to_phase(exp_value_dict, **kwargs), where the kwargs can be relevant threshold values for distinguishing between phases that have been given default values.
    - the source code of the function, which you can inspect.
    - explanations of what the operators are, what the function does, and why the default threshold values are reasonable.
    - a plain-text list of the different phases identified by the agent, along with explanations of their characteristics and how to identify them.

    You can only use the analysis agent once.

    Returns:
        operator_labels: the list of relevant operator labels, which you can directly use in subsequent experiments to measure the expectation values of these operators.
        operator_codes: the dict of corresponding operator codes (as strings of Python code). These are just for inspection; you can readily use the operator labels in subsequent experiments.
        exp_values_to_phase_code: the Python source code defining the function 'exp_values_to_phase' (as described above).
        exp_values_to_phase: the ready-to-use Python function.
        descriptions: the explanations of what the operators are, what the function does, along with explanations of why the default threshold values are reasonable.
        phase_list_with_explanations: the plain-text list of the different phases identified by the agent, along with explanations of their characteristics and how to identify them.
        n_experiments_done_by_agent: the number of experiments performed by the analysis agent.
        added_remaining_budget: the number of unused experiments from the analysis agent that are added to your remaining budget."""

    global CALL_n

    # Checks that the required globals are set:
    if FOLDER is None:
        raise SystemExit("@Human: You forgot to set the global variable FOLDER in 'analysis_subAgentQ.py' to the name of the folder where the results of this sub-agent should be saved.")
    
    if AI_MODEL_INVOKE_KWARGS is None:
        raise SystemExit("@Human: You forgot to set the global variable AI_MODEL_INVOKE_KWARGS in 'analysis_subAgentQ.py' to the arguments for invoking the AI model.")

    if AI_MODEL_KWARGS is None:
        raise SystemExit("@Human: You forgot to set the global variable AI_MODEL_KWARGS in 'analysis_subAgentQ.py' to the arguments for initializing the AI model.")

    # Not needed:
    # if FULL_LATTICE_DESCRIPTION is None:
    #     raise SystemExit("@Human: You forgot to set the global variable FULL_LATTICE_DESCRIPTION in 'analysis_subAgentQ.py'.")
    
    if MODEL_TYPE is None:
        raise SystemExit("@Human: You forgot to set the global variable MODEL_TYPE in 'analysis_subAgentQ.py' to the model type you want to use for the analysis sub-agent (openai, anthropic or gemini).")

    if EXPERIMENT is None:
        raise SystemExit("@Human: You forgot to set the global variable EXPERIMENT in 'analysis_subAgentQ.py' to the instance of the experiment.")
    
    if MAX_EXPERIMENTS is None:
        raise SystemExit("@Human: You forgot to set the global variable MAX_EXPERIMENTS in 'analysis_subAgentQ.py' to the maximum number of experiments the analysis agent is allowed to perform.")

    model_type = MODEL_TYPE

    timeout = TIMEOUT

    if CALL_n == -1:
        raise Exception("Error: you can only use the analysis agent once. Use the result you obtained from your first call.")

    CALL_n += 1  # Count also those that fail due to poor input. But we set to -1 only when everything worked

    result_foldername = f"{FOLDER}/AnalysisSubAgentExplorations/Call{CALL_n}"

    if RETURN_BYPASS_ZIPFILE_CALLN is not None:
        return_dict = _return_bypass_results()  # Kills the run if anything is wrong, so CALL_n is only set to -1 on success.

        if ONLY_PERMIT_SINGLE_TIME_USE_OF_AGENT:
            CALL_n = -1

        return return_dict

    if model_type == "openai":
        model = ChatOpenAI(**AI_MODEL_KWARGS)

    elif model_type == "gemini":
        model = ChatGoogleGenerativeAI(**AI_MODEL_KWARGS)
    
    elif model_type == "anthropic":
        model = ChatAnthropic(**AI_MODEL_KWARGS)
        if timeout > 4*60+30:
            timeout = 4*60+30
            print("Warning: timeout clipped to hard limit of 4min30s for Claude in analysis sub-agent.")
    
    else:
        raise SystemExit(f"Unknown model type {model_type} for analysis sub-agent.")


    print(f"Analysis sub-agent called. Results will be saved in folder {result_foldername}/")

    # Create fresh experiment instance for the analysis agent:
    new_experiment = QuantumSpinSystem(
        EXPERIMENT.hamiltonian_code,
        EXPERIMENT.lattice_description,
        EXPERIMENT.param_region,
        do_log_points_of_measurement=EXPERIMENT.do_log_points_of_measurement,
        ground_truth_phase_label_func=EXPERIMENT.ground_truth_phase_label_func,
        ground_truth_phase_boundary_func=EXPERIMENT.ground_truth_phase_boundary_func,
        max_experiments=MAX_EXPERIMENTS,  # SEPARATE BUDGET. Add remaining budget to main agent's budget after the analysis agent is done.
        param_transformation_func=EXPERIMENT.param_transformation_func,
        model_name=EXPERIMENT.model_name,
        short_name=EXPERIMENT.short_name,
        param_region_str=EXPERIMENT.param_region_str,
        N_DIM=EXPERIMENT.N_DIM,
    )

    task_message = f"""You have access to an experimental system of quantum spins at zero temperature, arranged on {new_experiment.lattice_description}.
The system has two tunable parameters A and B that you must set when running an experiment. You must also set the system size N."""
    task_message += "\n"

    range_str = new_experiment.param_region_str
    if range_str is None:
        range_str = ""
    else:
        range_str = f" over the range {new_experiment.param_region_str}"

    task_message += f"""\n********************************************
YOUR TASK: You must analyze the quantum system{range_str} and reason about what types of phases are present. You must provide, to the best of your ability:
- relevant operators for distinguishing the phases,
- a function that maps expectation values of these operators to a predicted phase, possibly taking threshold values as additional input,
together with explanations for the operators and the function, and a list of the different phases you identified.
Your result must be adapted for all the phases you suspect in the system, not necessarily for all phases that could in theory exist for this type of system.
You do not need to find precise boundary locations between phases."""
    task_message += "\n********************************************"

    first_message = task_message + f"\n\nEach tool has a maximum runtime of {timeout} seconds and is automatically terminated if it exceeds this limit."

    first_message += f"\nYou may perform at most {new_experiment.max_experiments} experiments (one experiment = measuring one operator at one (A, B) point). Sweeps do count as multiple experiments.\n"

    # print(first_message)

    # Insert my own docstrings
    def my_execute_code(_fields:dict, code:str):
        return analysis.execute_code(_fields, code, new_experiment)  # Inserted new_experiment instance.
    my_execute_code.__doc__ = excodeQ.docstrings['default_with_tools_in_exec']  # Can call experiment tools from within execute_code.
    my_execute_code.__name__ = "execute_code"
    

    def my_plot_from_code(_fields:dict, code:str):
        return analysis.plot_from_code(_fields, code)
    my_plot_from_code.__doc__ = pfcdoc.default
    my_plot_from_code.__name__ = "plot_from_code"

    print(my_execute_code.__name__, "\n", my_execute_code.__doc__, sep="")
    print(my_plot_from_code.__name__, "\n", my_plot_from_code.__doc__, sep="")

    analysis_toolbox_str = 'default'

    analysis_toolboxes = {
        'default': [
            my_plot_from_code,
            my_execute_code
        ],
            } 

    timeout_func  = functools.partial(run_with_timeout, timeout=timeout)

    # Only re-set n_experiments_done and points_of_measurement if an exception occurs, so that we don't copy all the big operator matrices.
    def reset_SubAgentExperiment_if_exception(function, input):
        n_experiments_done_before = new_experiment.n_experiments_done
        points_of_measurement_before = list(new_experiment.points_of_measurement)
        print(f"Tool called at {datetime.datetime.now()}")
        try:
            ti = time.time()
            res = timeout_func(function, input)
            tf = time.time()
            print(f"Tool call finished at {datetime.datetime.now()}, totalling about {int((tf-ti)//60)} minutes, {(tf-ti)%60:.2f} seconds.")
            return res
        except Exception as e:  # IMPORTANT THAT IT CATCHES ALL EXCEPTIONS AND NOT JUST TIMEOUT (timeout may happen within a try except block in execute_code)
            new_experiment.n_experiments_done = n_experiments_done_before
            new_experiment.points_of_measurement = points_of_measurement_before
            signal.alarm(0)  # Cancel any alarms, in case the exception was not a timeout and the alarm is still active
            raise e

    
    tools = [new_experiment.run_ground_state_experiment_with_parameters, new_experiment.run_ground_state_experiment_with_parameters_sweep,
             new_experiment.set_operator_for_ground_state_experiment] + analysis_toolboxes[analysis_toolbox_str]

    print("Analysis sub-agent has access to the following tools (+ the result tool):")
    print("-----------------")
    print("\n".join([t.__name__ for t in tools]))
    print("-----------------")
        
    print("Additional info saved:")
    add_to_saved_dict = {'timeout': timeout}
    print(add_to_saved_dict)
    print("---------------------------------")
    

    # RESULT FUNCTION: -------------
    # Result function for this sub-agent:
    EXPV_TO_P_FUNC = None  # Saves the final function exp_values_to_phase provided by the sub-agent for each call, since we cannot return it in the result tool (not writable to json).
    def save_analysis_result(operators:str, exp_values_to_phase_code:str, descriptions:str, phase_list_with_explanations:str):
        """[THIS TOOL'S PURPOSE IS ONLY TO PROVIDE THE FINAL RESULT! DO NOT CALL IT BEFORE YOU FINISHED YOUR EXPLORATION AND CANNOT IMPROVE THE RESULT ANYMORE.]

        Save your final operators and the 'exp_values_to_phase' function, along with explanations of what the operators are and what your function does, and a list of the different phases you identified.

        In the same way as for the experiment tools, you provide a string 'operators' with a comma-delimited list of operator labels (previously defined via set_operator_for_ground_state_experiment).
        These operators should be the subset of all operators you defined that are relevant for distinguishing the phases in the system. Do not include irrelevant operators.
        These particular operators must be valid for any N.

        You provide self-contained Python code defining a function 'exp_values_to_phase'. 
        This function takes as input a dictionary exp_values of expectation values for your operators (exp_values[op_label] = value), and outputs an integer label predicting the phase of the system for the given expectation values.
        Please parametrize any relevant threshold choices for distinguishing between phases as *additional keyword arguments* of this function, with default values at your best suggestion.
        The function can use np (numpy), jnp (jax.numpy) and jax, but cannot access previously saved fields, as this function should be self-contained.
        
        You also provide a detailed plain-text description of the operators you provided, and what your function does and how it works.

        Finally, you also provide a plain-text list of the different phases you identified (with their integer labels), along with explanations of their characteristics and how to identify them.

        Args:
            operators: The string with a comma-delimited list of operator labels (previously defined via set_operator_for_ground_state_experiment). These particular operators must be valid for any N.
            exp_values_to_phase_code: The code defining the function 'exp_values_to_phase' that maps expectation values of the operators to the predicted phase.
            descriptions: The detailed plain-text description of the operators you provided, and what your function does and how it works.
            phase_list_with_explanations: The list of the different phases you identified with explanations.

        Returns:
            A message that your results have been saved."""

        nonlocal EXPV_TO_P_FUNC

        # Retrieve the function exp_values_to_phase from the code provided by the agent: -----------------------------------------
        global_dict = {"np": np, "jnp": jnp, "jax": jax, "exp_values_to_phase": None}
        try:
            exec_with_error_line(exp_values_to_phase_code, global_dict)
        except Exception as e:
            raise Exception(f"Error in definition of exp_values_to_phase: {e.__class__.__name__}:{e}. Please fix your code and try again.") from None

        if global_dict["exp_values_to_phase"] is None:
            raise Exception("Your code did not define the required function 'exp_values_to_phase'.")

        expv_to_phase_func = global_dict["exp_values_to_phase"]
        # -------------------------------------------------------------------------------------------------------------
        # Check that the operator labels exist and work for more than one N: -------------------------------------
        op_labels = parse_operator_labels(operators)
        for op in op_labels:
            if op not in new_experiment.solver.Operators:
                raise Exception(f"No operator with label '{op}' has been defined yet.")

            # Test at dummy values for A,B,N
            for (A_test, B_test, N_test) in [(0.46, 0.23, 4), (0.12, 0.65, 5)]:  # Test at small N so it does not take too long.
                _nexpdone = new_experiment.n_experiments_done
                _pts_of_meas = copy.deepcopy(new_experiment.points_of_measurement)
                try:
                    new_experiment.n_experiments_done -= 1  # Temporarily lower so the budget check passes even when the budget is exhausted.
                    new_experiment.run_ground_state_experiment_with_parameters(A_test, B_test, f"{op}", N_test)
                except Exception as e:
                    raise Exception(f"Error when measuring operator '{op}' with A={A_test}, B={B_test}, N={N_test}. Check that the operator is defined correctly for general N.") from None
                finally:
                    # Always restore exactly, so this validation neither consumes budget nor logs points.
                    new_experiment.n_experiments_done = _nexpdone
                    new_experiment.points_of_measurement = _pts_of_meas
        # ------------------------------------------------------------------------------------------------
        # Check that the function exp_values_to_phase works with some dummy inputs:
        _nexpdone = new_experiment.n_experiments_done
        _pts_of_meas = copy.deepcopy(new_experiment.points_of_measurement)
        try:
            new_experiment.n_experiments_done -= len(op_labels)  # Temporarily lower so the budget check passes even when the budget is exhausted.
            _res = new_experiment.run_ground_state_experiment_with_parameters(0.46, 0.23, operators, 4)
        except Exception as e:
            raise Exception(f"Error when measuring the operators with A=0.46, B=0.23, N=4. Check that the operators are defined correctly for general N.") from None
        finally:
            # Always restore exactly, regardless of how many operators were actually measured (e.g. duplicate labels).
            new_experiment.n_experiments_done = _nexpdone
            new_experiment.points_of_measurement = _pts_of_meas
        
        _expv = _res["exp_values"]

        try:
            _phase = expv_to_phase_func(_expv)
        except Exception as e:
            raise Exception(f"Error when calling your function 'exp_values_to_phase' with input equal to the output['exp_values'] of the experiment with A=0.46, B=0.23, N=4: [{e.__class__.__name__}:{e}]. Please fix your code.") from None

        # Accept a Python int, np/jnp integer scalars, and 0-d integer arrays. Reject floats, non-scalars, and non-numeric returns.
        try:
            _phase_arr = np.asarray(_phase)
            _phase_is_integer_scalar = _phase_arr.ndim == 0 and np.issubdtype(_phase_arr.dtype, np.integer)
        except Exception:
            _phase_is_integer_scalar = False

        if not _phase_is_integer_scalar:
            raise Exception(f"Your function 'exp_values_to_phase' should return a single integer label for the predicted phase, but it returned {_phase!r} (type {type(_phase).__name__}). Please fix your code.")


        # Add string definitions of the operators to the result:
        operator_codes = {op: new_experiment.solver.operator_codes[op] for op in op_labels}

        # Plot the predicted phase diagram over generic moderate resolution sweep of the parameter space:
        try:
            if new_experiment.N_DIM == 1:  # Safe against future additions of higher-dimensional lattices.

                _Amin, _Amax, _Bmin, _Bmax = new_experiment.param_region
                n_per_dir = 15
                _N = 6
                A_vals_plot = np.linspace(_Amin, _Amax, n_per_dir)
                B_vals_plot = np.linspace(_Bmin, _Bmax, n_per_dir)
                A_vals_plot_ar, B_vals_plot_ar = np.meshgrid(A_vals_plot, B_vals_plot)

                phases_flat = np.empty(A_vals_plot_ar.shape, dtype=int).flatten()
                A_flat = A_vals_plot_ar.flatten()
                B_flat = B_vals_plot_ar.flatten()

                new_experiment.solver.init_spins(N=_N)  # Same for every point, so set it up once outside the loop

                for i in range(A_vals_plot_ar.size):  # Functions not necessarily vectorized, so we loop through the points

                    if new_experiment.param_transformation_func is not None:
                        A_trans, B_trans = new_experiment.param_transformation_func(A_flat[i], B_flat[i])
                    else:
                        A_trans, B_trans = A_flat[i], B_flat[i]

                    new_experiment.solver.set_Hamiltonian("theHamiltonian", f"A={A_trans}\nB={B_trans}"+"\n"+new_experiment.hamiltonian_code)
                    _exp_values = new_experiment.solver.get_ground_state_expectations("theHamiltonian", operators)

                    for lab in _exp_values:
                        _exp_values[lab] = float(_exp_values[lab].item())

                    phases_flat[i] = expv_to_phase_func(_exp_values)
                
                plt.figure(figsize=(8, 6), constrained_layout=True)
                plt.scatter(A_flat, B_flat, c=phases_flat, rasterized=True)
                plt.colorbar(label='Predicted Phase')
                plt.xlabel('A')
                plt.ylabel('B')
                plt.title(f'Predicted PhDiag by sub-agent for {n_per_dir}x{n_per_dir} sweep over param_region at N={_N}\nMain agent does not get this image')
                os.makedirs(result_foldername, exist_ok=True)
                pdu.safe_savefig(result_foldername, f"predicted_phase_diagram_by_subagent.pdf")
                plt.show()
        except Exception as e:
            print(f"@Human: Error in plotting the predicted phase diagram for the given operators and function. Check code. Error message:\n{e.__class__.__name__}:{e}")
        # ----------------------------------


        result_parts_only_for_logging = {}
        time_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        # Save the points of measurement and a plot of them. The main agent does NOT see those: -----------------------------------------
        if new_experiment.do_log_points_of_measurement:
            result_parts_only_for_logging["points_of_measurement_subagent"] = new_experiment.points_of_measurement
            try:
                fig, _, img = pdu.plot_2D_points_of_measurement(new_experiment.points_of_measurement, domain_bounds=None, show=False)  # Don't restrict domain, adapted automatically.
                pdu.safe_savefig(result_foldername, f"experiments_done_by_subagent_{time_str}.pdf", fig=fig)
    
                # result_parts_only_for_logging["experiments_done_by_subagent_imgURL"] = img.image
            
            except Exception as e:
                result_parts_only_for_logging["experiments_done_by_subagent_plot"] = f"Error in plotting the points of measurement of the sub-agent. " + f'{e.__class__.__name__}:{e}'
        # -------------------------------------------------------------------------------------------------------------

        result = {
            "operator_labels": op_labels,
            "operator_codes": operator_codes,
            "exp_values_to_phase_code": exp_values_to_phase_code,
            "descriptions": descriptions,
            "phase_list_with_explanations": phase_list_with_explanations,
        }

        # Cannot save functions directly since cannot be written to json, so we save it in a global variable and retrieve it below.
        EXPV_TO_P_FUNC = expv_to_phase_func

        return {"message": "The results have been saved."} | result | result_parts_only_for_logging

    print("Starting analysis sub-agent...")
    final_state = run_exploration(
            model = model, # The language model to use
            initial_message = first_message, # The initial message to the agent
            result_tool = save_analysis_result, # The tool to save the final result
            system_message = SYSTEM_PROMPT, # The system prompt to guide the agent's behavior
            # List of messages to send to the agent in between iterations, will be cycled through if more iterations than messages
            intermediate_message_list=INTERMEDIATE_PROMPTS,
            max_iterations=MAX_ITERATIONS, # Maximum number of iterations to run
            max_tool_uses=MAX_TOOL_USES, # Maximum number of tool uses
            tools=tools, # tools to be used by the agent
            initial_fields=None, # Initial fields available eg. in the execute_code tool
            add_tools_to_fields=True, # Whether to add all tools as callable fields to the _fields dictionary, e.g. to call them from execute_code
            save_path=result_foldername, # Path to save the results
            # Wrapper to apply to each tool call, in this case to add a timeout.
            # Has to have the signature tool_wrapper(tool_function, inputs) (the tool_function should be called with tool_function(inputs))
            # This wrapper is only applied to direct tool calls, not to tools called from within other tools.
            tool_wrapper=reset_SubAgentExperiment_if_exception,
            print_intermediate=True, # Whether to print intermediate messages
            ask_for_final_message_str='Please summarize your exploration.', # Final message to ask the agent after the result tool was called.
            print_long_arrays=False, # Whether to print long arrays into the agents context (as opposed to saving them and providing a summary only)
            invoke_kwargs=AI_MODEL_INVOKE_KWARGS,
            add_to_saved_dict=add_to_saved_dict, # additional information to add to the saved dictionary
            max_retries = 3, 
            backoff_factor = 2,
            initial_delay = 20,
    )
    print(f"Analysis sub-agent (call {CALL_n}) finished its run. Returning results to main agent...")

    result = final_state.get("result", None)
    if result is None:
        # The result tool was never called successfully.
        raise Exception("The analysis sub-agent did not produce a valid result (the result tool was never called successfully).")

    result_keys_to_return = ["operator_labels", "operator_codes", "exp_values_to_phase_code", "descriptions", "phase_list_with_explanations"]  # In particular, NOT the keys for the points of measurement and potentially other logging information.

    call_n_for_logging = CALL_n  # Must be stored before CALL_n is possibly set to -1 below, so that the results are logged under the same call number as the inputs.

    if ONLY_PERMIT_SINGLE_TIME_USE_OF_AGENT:
        CALL_n = -1  # Forbids any future calls of the agent, by raising an exception if the tool is called again.

    EXPV_TO_P_FUNC.__name__ = "exp_values_to_phase"

    # (Over-)Write defined operators into main agent's EXPERIMENT instance.
    op_labels = result["operator_labels"]
    for op in op_labels:
        EXPERIMENT.solver.Operators[op] = new_experiment.solver.Operators[op]
        EXPERIMENT.solver.operator_codes[op] = new_experiment.solver.operator_codes[op]

    # Return any remaining budget to the main agent's experiment instance.
    remaining_budget = new_experiment.max_experiments - new_experiment.n_experiments_done  # Should never be negative.

    if remaining_budget < 0:
        # Kills the run. This should never happen if the code is correct.
        raise SystemExit(f"Unexpected error: the analysis sub-agent used more experiments than its budget allowed. Remaining budget is {remaining_budget}.")

    EXPERIMENT.max_experiments += remaining_budget

    if EXPERIMENT.do_log_points_of_measurement and DO_ADD_PTS_OF_MEAS_TO_MAIN_AGENT_LOGGING and new_experiment.do_log_points_of_measurement:
        EXPERIMENT.points_of_measurement.extend(new_experiment.points_of_measurement)  # Add the points of measurement from the analysis agent to the main agent's list.

    return_dict = {k: result[k] for k in result_keys_to_return} | {"exp_values_to_phase": EXPV_TO_P_FUNC, "n_experiments_done_by_agent": new_experiment.n_experiments_done, "added_remaining_budget": remaining_budget}

    new_experiment.solver.Operators.clear()
    new_experiment.solver.Hamiltonian.clear()
    new_experiment.solver.Sx = new_experiment.solver.Sy = new_experiment.solver.Sz = None
    new_experiment.solver.N = None
    del final_state
    gc.collect()

    # Log the result in the _fields, independent of how the main agent sets the result label, but the function separately,
    # so that it gets its own pickle file. Prevents import problems for the other objects if things change.
    _fields[f"anag_call{call_n_for_logging}_results_{pwl.pw}"] = {k: v for k, v in return_dict.items() if not callable(v)}
    _fields[f"anag_call{call_n_for_logging}_results_functions_{pwl.pw}"] = {
        "exp_values_to_phase": EXPV_TO_P_FUNC
    }

    return return_dict
