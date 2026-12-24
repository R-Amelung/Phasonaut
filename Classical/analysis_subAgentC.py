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

import phasonaut.execute_code_docstrings_C as excodeC
import phasonaut.intermediate_prompts as inter_prompts
import analysis_subAgentC_system_prompts as sys_prompts_analysis_agentC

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
import phasonaut.pw_logging as pwl


AI_MODEL_KWARGS = None  # Must be set before calling the tool, ie before starting an exploration where this tool is used.
AI_MODEL_INVOKE_KWARGS = None  # Must be set before calling the tool, ie before starting an exploration where this tool is used.
# IMPORTANT: MUST BE FROM THE SAME MODEL FAMILY AS THE MODEL USED IN THE EXPLORATION 
MAX_ITERATIONS = 40  # This is the default value. Must be changed before calling tool if desired.
MAX_TOOL_USES = MAX_ITERATIONS * 4  # This is the default value. Must be changed before calling tool if desired.
TIMEOUT = 500  # This is the timeout for any calls done by the sub-agent
FOLDER = None  # Must be set beforehand to know where to save the results files from the sub-agent, for logging purposes.
# FOLDER should be the same folder as the one given as the 'save_path' argument in the call to run_exploration in the main agent. Here, we automatically create a subfolder 'AnalysisSubAgentExplorations' with sub-subfolders for each call of the analysis agent.
CALL_n = 0  # Count the calls for logging, even those that fail due to bad input.

MODEL_TYPE = None  # openai or anthropic or gemini. Must be set before calling the tool, ie before starting an exploration where this tool is used.

ONLY_PERMIT_SINGLE_TIME_USE_OF_AGENT = True  # If True, only one successful analysis agent call going all the way through without errors is allowed. Calling several times because of bad input is allowed.

ONLY_PERMIT_SINGLE_TIME_USE_OF_MULTIPLE_AGENTS = True  # If True, only one successful call of the multiple analysis agents going all the way through without errors is allowed. Calling several times because of bad input is allowed.

CALL_n_multiple_agents = 0  # Count the calls of order_multiple_analysis_agents, even those that fail due to bad input.

SYSTEM_PROMPT = sys_prompts_analysis_agentC.best
INTERMEDIATE_PROMPTS = inter_prompts.single_msg_v1

FULL_LATTICE_DESCRIPTION = None

N_DIM = None  # Needed for input shapes for checking functions provided by the agent. Must be set before running.

N_AGENTS_FOR_MULTIPLE = 3  # Number of agents to call in the multi-agent setup.

RETURN_BYPASS_ZIPFILE_CALLN = None   # If set to a tuple (string, int), return the results from the given zip file and call number instead of running the analysis agent.

RETURN_BYPASS_ZIPFILE_CALLN_multiple_agents = None  # Same for multiple agent setup.


def print_del(text):
    print((("-" * 100) + "\n") * 3)
    print(text)
    print((("-" * 100) + "\n") * 3)


def parse_and_check_agent_inputs(_fields:dict, A_vals:str, B_vals:str, spin_configs:str):
    """Check the inputs and read as arrays."""

    # Parse the inputs:
    var_names = ["A_vals", "B_vals", "spin_configs"]
    variables = [A_vals, B_vals, spin_configs]
    types_to_check = [None, None, None]

    res_dict = {}
    for var_name, var, type_to_check in zip(var_names, variables, types_to_check):
        global_dict = _fields | {"np": np, "jnp": jnp, "jax": jax, var_name: None}

        try:
            exec_with_error_line(var, global_dict)
        except Exception as e:
            raise Exception(f"Error in your input string for {var_name}: {e.__class__.__name__}:{e}") from None

        if global_dict[var_name] is None:
            raise Exception(f"Error: you did not set {var_name} in your code.")
        res_dict[var_name] = global_dict[var_name]

        if type_to_check is not None and not isinstance(global_dict[var_name], type_to_check):
            raise Exception(f"Error: your defined variable {var_name} must be of type {type_to_check}, but it is of type {type(global_dict[var_name])}.")

    try:
        A_vals_ar = np.array(res_dict["A_vals"])
        B_vals_ar = np.array(res_dict["B_vals"])
        spin_configs_ar = np.array(res_dict["spin_configs"])
    except:
        raise Exception("Error: At least one of A_vals, B_vals or spin_configs could not be read as an array. Check your input.") from None

    # ---------------------------------------------------------------------
    # Check the inputs:
    if A_vals_ar.shape != B_vals_ar.shape:
        raise ValueError(f"A_vals and B_vals should have the same shape, but got {A_vals_ar.shape} and {B_vals_ar.shape}. Please fix your input.")

    if A_vals_ar.shape != spin_configs_ar.shape[:A_vals_ar.ndim]:
        raise ValueError(f"The shape of spin_configs should start with the same shape as A_vals and B_vals, but got {spin_configs_ar.shape} for spin_configs, whereas A_vals and B_vals have shape {A_vals_ar.shape}. Please fix your input.")
    # ---------------------------------------------------------------

    return A_vals_ar, B_vals_ar, spin_configs_ar


# This is a tool for the main agent:
def order_analysis_agent(_fields:dict, A_vals:str, B_vals:str, spin_configs:str, N:int, info:str):
    """Charge an analysis agent with the task of analyzing a broad sweep of experiment results that you provide for the system.
    The agent tells you what types of phases are present in the sweep and provides a function mapping spin configurations to order parameters or important features, and a suggested function mapping these order parameters or features to predicted phases.
    There is no timeout restriction for this agent.

    You must provide a sweep of spin configurations at a single fixed representative system size N, corresponding to a sweep of experiments for different values of the tuning parameters A and B (which you also provide).
    You must cover a broad range of the relevant parameter space in your sweep. In view of your experiment budget, decide how many you want to spend on the sweep.

    The inputs A_vals, B_vals and spin_configs are given as strings of Python code, which can access any previously saved variables or functions and can use np (numpy), jnp (jax.numpy), and jax.
    You must set the variables A_vals, B_vals and spin_configs in your respective code strings of the same name.
    These strings are executed SEPARATELY. Any variables you define for the first time in one string will NOT be accessible in the other strings.

    You must define:
    - A_vals: an array containing the values of the tuning parameter A for the sweep of experiments you provide.
    - B_vals: an array of shape A_vals.shape containing the values of the tuning parameter B for the sweep of experiments you provide.
    - spin_configs: an array of shape (A_vals.shape, single config shape), giving the ground state spin configuration for each point in the sweep of experiments. The system size must be fixed within the sweep.

    The 'info' input is a plain-text string with which you can give any additional information that the agent should know for the analysis. In particular, you must explain your chosen sweep in words.
    The agent *does already know* their task, the lattice structure and its encoding, so *do not repeat the task*.

    The agent returns to you:
    - a ready-to-use Python function 'spin_config_to_order_parameters' that maps arbitrary spin configurations of the given lattice type to their corresponding order parameters or important features.
      This function takes as input a single spin configuration and outputs a fixed number of order parameters/important features as a tuple for that configuration. Each order parameter or feature is a single number or an array.
    - a ready-to-use Python function 'order_parameters_to_phase' that maps such tuples of order parameters/features to predicted phase labels, with suggested default threshold values for distinguishing between phases.
      This function has the signature order_parameters_to_phase(order_parameters_tuple, **kwargs), where the kwargs can be relevant threshold values for distinguishing between phases that have been given default values.
    - explanations of both functions and why the default threshold values are reasonable.
    - the source code for both functions, which you can inspect.
    - a plain-text list of the different phases identified by the agent, along with explanations of their characteristics and how to identify them.

    You can only use the analysis agent successfully once (you can try again if you make a mistake in your input).

    Args:
        A_vals: the code defining the variable A_vals (as described above).
        B_vals: the code defining the variable B_vals (as described above).
        spin_configs: the code defining the variable spin_configs (as described above).
        N: an integer giving the system size N you used for the sweep. The system size must be fixed within the sweep.
        info: the plain-text information string where you can give any important information that the agent should know for the analysis.

    Returns:
        spin_config_to_order_parameters_code: the Python source code defining the function 'spin_config_to_order_parameters' (as described above).
        order_parameters_to_phase_code: the Python source code defining the function 'order_parameters_to_phase' (as described above).
        spin_config_to_order_parameters: the ready-to-use Python function.
        order_parameters_to_phase: the ready-to-use Python function.
        descriptions: the explanations of what both functions do and how they work, along with explanations of why the default threshold values are reasonable.
        phase_list_with_explanations: the plain-text list of the different phases identified by the agent, along with explanations of their characteristics and how to identify them."""

    global CALL_n

    # Checks that the required globals are set:
    if FOLDER is None:
        raise SystemExit("@Human: You forgot to set the global variable FOLDER in 'analysis_subAgentC.py' to the name of the folder where the results of this sub-agent should be saved.")
    
    if AI_MODEL_INVOKE_KWARGS is None:
        raise SystemExit("@Human: You forgot to set the global variable AI_MODEL_INVOKE_KWARGS in 'analysis_subAgentC.py' to the arguments for invoking the AI model.")

    if AI_MODEL_KWARGS is None:
        raise SystemExit("@Human: You forgot to set the global variable AI_MODEL_KWARGS in 'analysis_subAgentC.py' to the arguments for initializing the AI model.")

    if FULL_LATTICE_DESCRIPTION is None:
        raise SystemExit("@Human: You forgot to set the global variable FULL_LATTICE_DESCRIPTION in 'analysis_subAgentC.py'.")
    
    if MODEL_TYPE is None:
        raise SystemExit("@Human: You forgot to set the global variable MODEL_TYPE in 'analysis_subAgentC.py' to the model type you want to use for the analysis sub-agent (openai, anthropic or gemini).")
    
    if N_DIM is None:
        raise SystemExit("@Human: You forgot to set the global variable N_DIM in 'analysis_subAgentC.py' to the number of dimensions of the lattice. This is needed for checking the input shapes for the functions provided by the agent.")
    
    model_type = MODEL_TYPE

    timeout = TIMEOUT

    if CALL_n == -1:
        raise Exception("Error: you can only use the analysis agent once. Use the result you obtained from your first call.")

    CALL_n += 1  # Count also those that fail due to poor input. But we set to -1 only when everything worked

    result_foldername = f"{FOLDER}/AnalysisSubAgentExplorations/Call{CALL_n}"
 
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
    # -----------------------------------------------------------------------------------------
    # Parse and check the inputs (raises regular exceptions if the main agent made a mistake in its input, so it can try again).
    # Also log the inputs.

    inputs_to_this_tool_for_logging = {
        "A_vals": A_vals,
        "B_vals": B_vals,
        "spin_configs": spin_configs,
        "N": N,
        "info": info
    }

    # Save input of this call for logging purposes.
    _fields[f"anag_call{CALL_n}_inputs_{pwl.pw}"] = inputs_to_this_tool_for_logging

    A_vals_ar, B_vals_ar, spin_configs_ar = parse_and_check_agent_inputs(_fields, A_vals, B_vals, spin_configs)

    name_spin_configs_var = "spin_configs"
    name_A_array_var = "A_vals"
    name_B_array_var = "B_vals"

    initial_fields = {
        name_spin_configs_var: spin_configs_ar,
        name_A_array_var: A_vals_ar,
        name_B_array_var: B_vals_ar,
    }

    parsed_inputs_for_logging = {
        "A_vals": A_vals_ar,
        "B_vals": B_vals_ar,
        "spin_configs": spin_configs_ar,
        "N": N,
        "info": info
    }

    _fields[f"anag_call{CALL_n}_parsed_inputs_{pwl.pw}"] = parsed_inputs_for_logging


    if RETURN_BYPASS_ZIPFILE_CALLN is not None:
        _zipfile, _call_n = RETURN_BYPASS_ZIPFILE_CALLN
        try:
            _, _, _result_bypass, _functions_bypass = pdu.read_single_anag_call_log(_zipfile, _call_n, read_functions=True)
        except Exception as e:
            raise SystemExit(f"@Human: RETURN_BYPASS_ZIPFILE_CALLN is set, but the log zip '{_zipfile}' could not be read: {e.__class__.__name__}:{e}") from None

        if _result_bypass is None or _functions_bypass is None:
            raise SystemExit(f"@Human: RETURN_BYPASS_ZIPFILE_CALLN is set, but the logged results and/or result functions of call {_call_n} were not found in {_zipfile}.")

        print_del(f"@Human: BYPASS ACTIVE: not running the analysis sub-agent. Returning the logged results of call {_call_n} from {_zipfile}. Only the inputs of this call are logged.")

        if ONLY_PERMIT_SINGLE_TIME_USE_OF_AGENT:
            CALL_n = -1

        return _result_bypass | _functions_bypass


    task_message = f"""You have access to a sweep of {A_vals_ar.size} experiment results for a system of classical continuous spins at zero temperature, for different values of the two tuning parameters A and B, at system size N={N}.
{FULL_LATTICE_DESCRIPTION}
The ground state spin configurations of the given sweep are available in execute_code and plot_from_code using the variable '{name_spin_configs_var}', which is an array of shape {spin_configs_ar.shape}.
The corresponding values of the tuning parameters A and B are available in the variables '{name_A_array_var}' and '{name_B_array_var}', which are arrays of shape {A_vals_ar.shape}.
"""

    task_message += f"""\nYou are given the following additional information:\n[{info}]"""

    task_message += f"""\n********************************************
YOUR TASK: You must analyze the given landscape of spin configurations and reason about what types of phases are present. You must provide, to the best of your ability:
- a function that maps arbitrary spin configurations (not just the given ones) to relevant order parameters or other important values,
- another function that maps these values to a predicted phase, possibly taking threshold values as additional input,
together with explanations for both functions and a list of the different phases you identified.
Your functions must be adapted for all the phases you suspect in the sweep, not necessarily for all phases that could in theory exist for this type of system."""
    task_message += "\n********************************************"

    first_message = task_message + f"\n\nEach tool has a maximum runtime of {timeout} seconds and is automatically terminated if it exceeds this limit."

    # print(first_message)

    # Insert docstrings
    def my_execute_code(_fields:dict, code:str):
        return analysis.execute_code_wo_exp_obj(_fields, code)
    my_execute_code.__doc__ = excodeC.docstrings['default_wo_experiment_obj']
    my_execute_code.__name__ = "execute_code"
    

    def my_plot_from_code(_fields:dict, code:str):
        return analysis.plot_from_code(_fields, code)
    my_plot_from_code.__doc__ = pfcdoc.default
    my_plot_from_code.__name__ = "plot_from_code"

    print(my_execute_code.__name__, my_execute_code.__doc__)
    print(my_plot_from_code.__name__, "\n", my_plot_from_code.__doc__)

    analysis_toolbox_str = 'default'

    analysis_toolboxes = {
        'default': [
            my_plot_from_code,
            my_execute_code
        ],
            } 

    timeout_func  = functools.partial(run_with_timeout, timeout=timeout)

    def timeout_func_with_prints(function, input):
        print(f"Tool called at {datetime.datetime.now()}")
        ti = time.time()
        res = timeout_func(function, input)
        tf = time.time()
        print(f"Tool call finished at {datetime.datetime.now()}, totalling about {int((tf-ti)//60)} minutes, {(tf-ti)%60:.2f} seconds.")
        return res
        
    tools = analysis_toolboxes[analysis_toolbox_str]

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
    S_TO_O_FUNC = None # Saves the final functions spin_config_to_order_parameters and order_parameters_to_phase provided by the sub-agent for each call, since we cannot return them in the result tool (not writable to json).
    O_TO_P_FUNC = None
    def save_analysis_result(spin_config_to_order_parameters_code:str, order_parameters_to_phase_code:str, descriptions:str, phase_list_with_explanations:str):
        """[THIS TOOL'S PURPOSE IS ONLY TO PROVIDE THE FINAL RESULT! DO NOT CALL IT BEFORE YOU FINISHED YOUR EXPLORATION AND CANNOT IMPROVE THE RESULT ANYMORE.]

        Save your final 'spin_config_to_order_parameters' and 'order_parameters_to_phase' functions, along with explanations of what they do and a list of the different phases you identified.

        You provide self-contained Python code defining a function 'spin_config_to_order_parameters'.
        This function takes as input a single spin configuration (of the same type as those in the sweeps) and outputs a fixed number of order parameters or important features (as a tuple) for that configuration.
        Each order parameter or feature can be a single number or an array, but the shape must be fixed.
        The function must not be hard-coded for a single system size or specific spin configurations, but should be generalizable to arbitrary spin configurations of the same type as the ones in the sweeps.
        The function can use np (numpy), jnp (jax.numpy) and jax, but cannot access previously saved fields, as this function should be self-contained.

        You also provide self-contained Python code defining a function 'order_parameters_to_phase'. 
        This function takes as input a tuple of the same type as the output of 'spin_config_to_order_parameters', and outputs an integer label predicting the phase of the system for the given order parameters or features.
        Please parametrize any relevant threshold choices for distinguishing between phases as *additional keyword arguments* of this function, with default values at your best suggestion.
        The function can use np (numpy), jnp (jax.numpy) and jax, but cannot access previously saved fields, as this function should be self-contained.

        These two functions must be able to be chained together directly, i.e. the output of 'spin_config_to_order_parameters' should be a valid input for 'order_parameters_to_phase'.

        You also provide a detailed plain-text description of what both functions do and how they work. Also explain why your default threshold values are reasonable.

        Finally, you also provide a plain-text list of the different phases you identified (with their integer labels), along with explanations of their characteristics and how to identify them.

        Args:
            spin_config_to_order_parameters_code: The Python code defining your function 'spin_config_to_order_parameters' that maps arbitrary spin configurations to their corresponding order parameters or important features.
            order_parameters_to_phase_code: The Python code defining your function 'order_parameters_to_phase' that maps the order parameters/features to the predicted phase.
            descriptions: The detailed plain-text description of what your functions do and how they work.
            phase_list_with_explanations: The list of the different phases you identified with explanations.
        
        Returns:
            A message that your results have been saved."""

        nonlocal S_TO_O_FUNC, O_TO_P_FUNC
        
        global_dict = {"np": np, "jnp": jnp, "jax": jax, "spin_config_to_order_parameters": None, "order_parameters_to_phase": None}
        try:
            exec_with_error_line(spin_config_to_order_parameters_code, global_dict)
        except Exception as e:
            raise Exception(f"Error in definition of spin_config_to_order_parameters: {e.__class__.__name__}:{e}. Please fix your code and try again.") from None
        
        if global_dict["spin_config_to_order_parameters"] is None:
            raise Exception("Your code did not define the required function 'spin_config_to_order_parameters'.")

        s_to_order_parameters_func = global_dict["spin_config_to_order_parameters"]

        try:
            exec_with_error_line(order_parameters_to_phase_code, global_dict)
        except Exception as e:
            raise Exception(f"Error in definition of order_parameters_to_phase: {e.__class__.__name__}:{e}. Please fix your code and try again.") from None

        if global_dict["order_parameters_to_phase"] is None:
            raise Exception("Your code did not define the required function 'order_parameters_to_phase'.")

        o_to_phase_func = global_dict["order_parameters_to_phase"]

        # Test whether function works with some inputs:
        shape_single_config = spin_configs_ar.shape[A_vals_ar.ndim:]
        # ATTENTION: We assume spin configs are always encoded as (N, N, ..., N, num_sublattices, num_spin_components), where the number of N's is given by N_DIM
        shape_single_config_add_one_to_each_dim = tuple(s+1 for s in shape_single_config[:N_DIM]) + shape_single_config[N_DIM:]  # The last dimensions are the *sublattices and the spin components* and should not be changed.

        for spin_config in [np.ones(shape_single_config), np.random.rand(*shape_single_config_add_one_to_each_dim)]:
            try:
                _test = s_to_order_parameters_func(spin_config)  # Test with each input
            except Exception as e:
                raise Exception(f"Error when calling your function 'spin_config_to_order_parameters' with input of shape {spin_config.shape}: [{e.__class__.__name__}:{e}]. Please fix your code.") from None
            
            try:
                _test2 = o_to_phase_func(_test)  # Test with the output of the previous function
            except Exception as e:
                raise Exception(f"Error when calling your function 'order_parameters_to_phase' with input equal to the output of 'spin_config_to_order_parameters' with input of shape {spin_config.shape}: [{e.__class__.__name__}:{e}]. Please fix your code.") from None
            
            # Accept a Python int, np/jnp integer scalars, and 0-d integer arrays. Reject floats, non-scalars, and non-numeric returns.
            try:
                _test2_arr = np.asarray(_test2)
                _test2_is_integer_scalar = _test2_arr.ndim == 0 and np.issubdtype(_test2_arr.dtype, np.integer)
            except Exception:
                _test2_is_integer_scalar = False

            if not _test2_is_integer_scalar:
                raise Exception(f"Your function 'order_parameters_to_phase' should return a single integer label for the predicted phase, but it returned {_test2!r} (type {type(_test2).__name__}). Please fix your code.")
        
        # Plot the phase labels for the sweep given to the agent:
        try:
            shape_single_config = spin_configs_ar.shape[A_vals_ar.ndim:]
            phases_flat = np.empty(A_vals_ar.shape, dtype=int).flatten()
            A_flat = A_vals_ar.flatten()
            B_flat = B_vals_ar.flatten()
            spin_configs_flat = spin_configs_ar.reshape(-1, *shape_single_config)
            for i in range(A_vals_ar.size):  # Functions not necessarily vectorized, so we loop through the points
                phases_flat[i] = o_to_phase_func(s_to_order_parameters_func(spin_configs_flat[i]))
            
            plt.figure(figsize=(8, 6), constrained_layout=True)
            plt.scatter(A_flat, B_flat, c=phases_flat, rasterized=True)
            plt.colorbar(label='Predicted Phase')
            plt.xlabel('A')
            plt.ylabel('B')
            plt.title(f'Predicted Phase Diagram by sub-agent for inputted sweep\nMain agent does not get this image')
            os.makedirs(result_foldername, exist_ok=True)
            pdu.safe_savefig(result_foldername, f"predicted_phase_diagram_for_given_sweep.pdf")
            plt.show()
        except Exception as e:
            print(f"@Human: Error in plotting the predicted phase diagram for the given sweeps with the provided functions. Check code. Error message:\n{e.__class__.__name__}:{e}")
        # ----------------------------------

        result = {
            "spin_config_to_order_parameters_code": spin_config_to_order_parameters_code,
            "order_parameters_to_phase_code": order_parameters_to_phase_code,
            "descriptions": descriptions,
            "phase_list_with_explanations": phase_list_with_explanations
        }
        # Cannot save functions directly since cannot be written to json, so we save them in global variables and retrieve them below.

        O_TO_P_FUNC = o_to_phase_func
        S_TO_O_FUNC = s_to_order_parameters_func

        return {"message": "The results have been saved."} | result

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
            initial_fields=initial_fields, # Initial fields available eg. in the execute_code tool
            add_tools_to_fields=False, # Whether to add all tools as callable fields to the _fields dictionary, e.g. to call them from execute_code
            save_path=result_foldername, # Path to save the results
            # Wrapper to apply to each tool call, in this case to add a timeout.
            # Has to have the signature tool_wrapper(tool_function, inputs) (the tool_function should be called with tool_function(inputs))
            # This wrapper is only applied to direct tool calls, not to tools called from within other tools.
            tool_wrapper=timeout_func_with_prints,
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

    result_keys_to_return = ["spin_config_to_order_parameters_code", "order_parameters_to_phase_code", "descriptions", "phase_list_with_explanations"]
    result_dict = {k: result[k] for k in result_keys_to_return}

    call_n_for_logging = CALL_n  # Must be stored before CALL_n is possibly set to -1 below, so that the results are logged under the same call number as the inputs.

    if ONLY_PERMIT_SINGLE_TIME_USE_OF_AGENT:
        CALL_n = -1  # Forbids any future calls of the agent, by raising an exception if the tool is called again.

    S_TO_O_FUNC.__name__ = "spin_config_to_order_parameters"
    O_TO_P_FUNC.__name__ = "order_parameters_to_phase"

    # Log the result, including the functions, in the _fields, independent of how the main agent sets the result label.
    # This does nothing relevant if the multiple analysis tool is used instead. For that, the logging happens in the order_multiple_analysis_agents function.
    _fields[f"anag_call{call_n_for_logging}_results_{pwl.pw}"] = result_dict
    _fields[f"anag_call{call_n_for_logging}_results_functions_{pwl.pw}"] = {
        "spin_config_to_order_parameters": S_TO_O_FUNC,
        "order_parameters_to_phase": O_TO_P_FUNC
    }

    return result_dict | {"spin_config_to_order_parameters": S_TO_O_FUNC, "order_parameters_to_phase": O_TO_P_FUNC}


# This is a tool for the main agent in the multi-sub-agent setup.
def order_multiple_analysis_agents(_fields:dict, A_vals:str, B_vals:str, spin_configs:str, N:int, info:str):
    """Charge multiple analysis agents with the task of analyzing a broad sweep of experiment results that you provide for the system.
    The agents tell you what types of phases are present in the sweep and each provide a function mapping spin configurations to order parameters or important features, and a suggested function mapping these order parameters or features to predicted phases.
    You obtain the results from all the agents. You must decide for yourself which results are the best, or how to combine them.
    There is no timeout restriction for these agents.

    You must provide a sweep of spin configurations at a single fixed representative system size N, corresponding to a sweep of experiments for different values of the tuning parameters A and B (which you also provide).
    You must cover a broad range of the relevant parameter space in your sweep. In view of your experiment budget, decide how many you want to spend on the sweep.

    The inputs A_vals, B_vals and spin_configs are given as strings of Python code, which can access any previously saved variables or functions and can use np (numpy), jnp (jax.numpy), and jax.
    You must set the variables A_vals, B_vals and spin_configs in your respective code strings of the same name.
    These strings are executed SEPARATELY. Any variables you define for the first time in one string will NOT be accessible in the other strings.

    You must define:
    - A_vals: an array containing the values of the tuning parameter A for the sweep of experiments you provide.
    - B_vals: an array of shape A_vals.shape containing the values of the tuning parameter B for the sweep of experiments you provide.
    - spin_configs: an array of shape (A_vals.shape, single config shape), giving the ground state spin configuration for each point in the sweep of experiments. The system size must be fixed within the sweep.

    The 'info' input is a plain-text string with which you can give any additional information that the agents should know for the analysis. In particular, you must explain your chosen sweep in words.
    The agents *do already know* their task, the lattice structure and its encoding, so *do not repeat the task*.

    Each agent returns to you:
    - a ready-to-use Python function 'spin_config_to_order_parameters' that maps arbitrary spin configurations of the given lattice type to their corresponding order parameters or important features.
        This function takes as input a single spin configuration and outputs a fixed number of order parameters/important features as a tuple for that configuration. Each order parameter or feature is a single number or an array.
    - a ready-to-use Python function 'order_parameters_to_phase' that maps such tuples of order parameters/features to predicted phase labels, with suggested default threshold values for distinguishing between phases.
        This function has the signature order_parameters_to_phase(order_parameters_tuple, **kwargs), where the kwargs can be relevant threshold values for distinguishing between phases that have been given default values.
    - explanations of both functions and why the default threshold values are reasonable.
    - the source code for both functions, which you can inspect.
    - a plain-text list of the different phases identified by the agent, along with explanations of their characteristics and how to identify them.

    You can only use the analysis agents successfully once (you can try again if you make a mistake in your input). They all receive the same input.

    Args:
        A_vals: the code defining the variable A_vals (as described above).
        B_vals: the code defining the variable B_vals (as described above).
        spin_configs: the code defining the variable spin_configs (as described above).
        N: an integer giving the system size N you used for the sweep. The system size must be fixed within the sweep.
        info: the plain-text information string where you can give any important information that the agents should know for the analysis.

    Returns (for each agent, with prefixes agent1_, agent2_, ...):
        spin_config_to_order_parameters_code: the Python source code defining the function 'spin_config_to_order_parameters' (as described above).
        order_parameters_to_phase_code: the Python source code defining the function 'order_parameters_to_phase' (as described above).
        spin_config_to_order_parameters: the ready-to-use Python function.
        order_parameters_to_phase: the ready-to-use Python function.
        descriptions: the explanations of what both functions do and how they work, along with explanations of why the default threshold values are reasonable.
        phase_list_with_explanations: the plain-text list of the different phases identified by the agent, along with explanations of their characteristics and how to identify them."""


    global ONLY_PERMIT_SINGLE_TIME_USE_OF_AGENT, CALL_n_multiple_agents

    if CALL_n_multiple_agents == -1:
            raise Exception("Error: you can only use the multiple analysis agents once. Use the results you obtained from your first call.")
    
    CALL_n_multiple_agents += 1  # Count also those that fail due to poor input. But we set to -1 only when everything worked

    ONLY_PERMIT_SINGLE_TIME_USE_OF_AGENT = False  # Allow multiple calls of the analysis agent in this multi-agent setup.

    # We simply order N_AGENTS_FOR_MULTIPLE consecutive agents and return all the results with agent1_, agent2_, agent3_ prefixes.

    if N_AGENTS_FOR_MULTIPLE is None or N_AGENTS_FOR_MULTIPLE < 2:
        raise SystemExit(f"Value {N_AGENTS_FOR_MULTIPLE} for N_AGENTS_FOR_MULTIPLE is invalid. It must be an integer >= 2.")

    print_del("Starting multi-agent analysis sub-agent setup...")

    # Parse and check the inputs ONCE, BEFORE launching any agent: -----------------------------------------------------
    # Otherwise the all("error") check below for the results would kill the run if the input is bad, since all agents would fail to provide a result due to bad input.
    # Also log the inputs and parsed inputs.

    inputs_to_this_tool_for_logging = {
        "A_vals": A_vals,
        "B_vals": B_vals,
        "spin_configs": spin_configs,
        "N": N,
        "info": info
    }
    _fields[f"multi_anag_call{CALL_n_multiple_agents}_inputs_{pwl.pw}"] = inputs_to_this_tool_for_logging

    A_vals_ar, B_vals_ar, spin_configs_ar = parse_and_check_agent_inputs(_fields, A_vals, B_vals, spin_configs)

    name_A_vals_for_agents = "_multiple_agents_input_A_vals"  # No agent ever sees these variable names
    name_B_vals_for_agents = "_multiple_agents_input_B_vals"
    name_spin_configs_for_agents = "_multiple_agents_input_spin_configs"

    fields_for_agents = _fields | {name_A_vals_for_agents: A_vals_ar,
                                   name_B_vals_for_agents: B_vals_ar,
                                   name_spin_configs_for_agents: spin_configs_ar}

    A_vals_code_for_agents = f"A_vals = {name_A_vals_for_agents}"
    B_vals_code_for_agents = f"B_vals = {name_B_vals_for_agents}"
    spin_configs_code_for_agents = f"spin_configs = {name_spin_configs_for_agents}"

    parsed_inputs_for_logging = {
        "A_vals": A_vals_ar,
        "B_vals": B_vals_ar,
        "spin_configs": spin_configs_ar,
        "N": N,
        "info": info
    }
    _fields[f"multi_anag_call{CALL_n_multiple_agents}_parsed_inputs_{pwl.pw}"] = parsed_inputs_for_logging

    if RETURN_BYPASS_ZIPFILE_CALLN_multiple_agents is not None:
        _zipfile, _call_n = RETURN_BYPASS_ZIPFILE_CALLN_multiple_agents
        try:
            _, _, _result_bypass, _functions_bypass = pdu.read_multiple_anag_call_log_classical(_zipfile, _call_n, read_functions=True)
        except Exception as e:
            raise SystemExit(f"@Human: RETURN_BYPASS_ZIPFILE_CALLN_multiple_agents is set, but the log zip '{_zipfile}' could not be read: {e.__class__.__name__}:{e}") from None

        if _result_bypass is None or _functions_bypass is None:
            raise SystemExit(f"@Human: RETURN_BYPASS_ZIPFILE_CALLN_multiple_agents is set, but the logged results and/or result functions of call {_call_n} were not found in {_zipfile}.")

        print_del(f"@Human: BYPASS ACTIVE: not running the multiple analysis agents. Returning the logged results of call {_call_n} from {_zipfile}. Only the inputs of this call are logged.")

        if ONLY_PERMIT_SINGLE_TIME_USE_OF_MULTIPLE_AGENTS:
            CALL_n_multiple_agents = -1

        # The results and functions are logged in separate dicts, so restore the order of the real run: per agent, its results followed by its functions.
        _agent_prefixes = dict.fromkeys(k.split("_", 1)[0] + "_" for k in list(_result_bypass) + list(_functions_bypass))
        _bypass_return = {}
        for _prefix in _agent_prefixes:
            _bypass_return |= {k: v for k, v in _result_bypass.items() if k.startswith(_prefix)}
            _bypass_return |= {k: v for k, v in _functions_bypass.items() if k.startswith(_prefix)}

        return _bypass_return


    results = []
    for i in range(N_AGENTS_FOR_MULTIPLE):

        print_del(f"Calling analysis sub-agent {i+1}/{N_AGENTS_FOR_MULTIPLE}...")

        # Call each time with the same (already parsed) input.
        try:
            result = order_analysis_agent(fields_for_agents, A_vals_code_for_agents, B_vals_code_for_agents,
                                          spin_configs_code_for_agents, N, info)
            results.append(result)

        except Exception as e:
            print_del(f"@Human: Error occurred in analysis sub-agent {i+1}/{N_AGENTS_FOR_MULTIPLE}: {e.__class__.__name__}:{e}. Did it fail to supply a result?")

            results.append({"error": f"Agent {i+1} failed to provide a result. Use the other results you obtained."})

        print_del(f"Analysis sub-agent {i+1}/{N_AGENTS_FOR_MULTIPLE} finished.")

    # Kill run if none of the agents provided a result:
    if all("error" in res for res in results):
        raise SystemExit("@Human: Error: All analysis sub-agents failed to provide a result.")

    # Unite the results in a single dictionary with prefixes for each agent's results.
    result_dict = {}
    for i, res in enumerate(results):
        prefix = f"agent{i+1}_"
        for key, val in res.items():
            result_dict[prefix + key] = val  # In modern Python, iterating through the result_dict should not mix the results of the agents regarding the order of printing the results for the main agent.
    
    call_n_for_logging = CALL_n_multiple_agents  # Must be stored before CALL_n_multiple_agents is possibly set to -1 below, so that the results are logged under the same call number as the inputs.

    if ONLY_PERMIT_SINGLE_TIME_USE_OF_MULTIPLE_AGENTS:
        CALL_n_multiple_agents = -1  # Forbids any future calls of the multiple analysis agents, by raising an exception if the tool is called again.

    # Log the results, but the functions separately:
    result_dict_for_logging = {k: v for k, v in result_dict.items() if not callable(v)}
    _fields[f"multi_anag_call{call_n_for_logging}_results_{pwl.pw}"] = result_dict_for_logging

    result_functions_dict_for_logging = {k: v for k, v in result_dict.items() if callable(v)}
    _fields[f"multi_anag_call{call_n_for_logging}_results_functions_{pwl.pw}"] = result_functions_dict_for_logging

    return result_dict
