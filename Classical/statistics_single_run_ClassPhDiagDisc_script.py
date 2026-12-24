from phasonaut.api_keys import OPENAI_API_KEY, GOOGLE_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY_FOR_STATS
import os
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
os.environ["ANTHROPIC_API_KEY"] = ANTHROPIC_API_KEY
import numpy as np

import matplotlib
matplotlib.use('Agg')
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic

import jax.numpy as jnp
import sciexplorer
import sciexplorer.utils.model_specifics
from sciexplorer.runs.linear_exploration import run_exploration

import hamiltonians as hinfo
import phasonaut.parameter_transforms as partrans
import classical_spins as clspins
import phasonaut.analysis_tool_wrappers as analysis
import phasonaut.execute_code_docstrings_C as excode
import phasonaut.intermediate_prompts as inter_prompts
import phasonaut.system_prompts_C as sys_prompts

from sciexplorer.utils.tool_parsing_utils import replace_argument
import analysis_subAgentC as subagent_tools
import signal
import phasonaut.plot_from_code_docstrings as pfcdoc
import phasonaut.segmentation_tools as segtools
import analysis_subAgentC_system_prompts as sys_prompts_analysis_agent

import re


def print_del(title, msg):
    print("-------------------------------------------------------------------------------------")
    print("-------------------------------------------------------------------------------------")
    print(title)
    print("--------")
    print(msg)
    print("-------------------------------------------------------------------------------------")
    print("-------------------------------------------------------------------------------------")

# ---------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------
# SET OPTIONS ---------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------

# gpt_version = "gpt-5.4"
gpt_version = "gpt-5.2"
# gpt_version = "gpt-5-mini"
openai_reasoning_effort = 'high'  # 'low', 'medium', 'high'

max_iterations = 50  # Max number of steps of the exploration. NOTE THAT THIS DOES NOT INCLUDE THE STEPS OF THE SUB-AGENT.
# We add the number of iterations for the sub-agent to this, if the sub-agent is not used, to make it a fair comparison.

max_tool_uses = max_iterations*4
timeout = 500  # Tool timeout setting for all except the sub-agent and the segmentation fitting.
max_exp = 400  # Set maximal number of experiments allowed. Choose *perfect square* if only_initial_sweep setup is used.
do_log_points_of_measurement = True  # If True, log and plot at the end all the points where the agent did experiments

go = True  # MUST BE TRUE TO START THE EXPLORATION. If False, only prints some info and stops.

is_statistics_run = True

try_number = 144  # Not needed to be set if is_statistics_run is True.
addit_str = ""

# Number of steps and tools allowed for the sub-agent, if used. IF NOT, these are added to the budget of the main agent, to make it a fair comparison.
subagent_tools.MAX_ITERATIONS = 50  
subagent_tools.MAX_TOOL_USES = subagent_tools.MAX_ITERATIONS*4

gemini_version = "gemini-3-pro-preview"
gemini_thinking_level = 'high'
use_gemini_instead = False  # If True, uses Gemini model instead of OpenAi

claude_version = "claude-opus-4-6"
use_claude_instead = False  # If True, uses Claude model instead of OpenAi

# Choose one of the black-box models defined in hamiltonians.py: ----------------------

hamiltonian_info = hinfo.classical_benchmark_model1
# hamiltonian_info = hinfo.classical_benchmark_model2
# hamiltonian_info = hinfo.classical_benchmark_model3
# hamiltonian_info = hinfo.classical_benchmark_model4
# hamiltonian_info = hinfo.classical_NAL_model
# hamiltonian_info = hinfo.new_model1

# Choose whether to override periodic boundary setting in hamiltonian_info: -----------------------------------------
periodic_bdry_override = None   # Set to None if no override. Set to True or False to override.

# Choose a parameter transformation function (or None for no transformation) to OVERWRITE the one already in hamiltonian_info: -----------------------------------------

param_transformation_func_override = None
# -------------------------------------------------------------------------------------

# Choose whether we do the fully reduced version of the exploration, ie without segmentation tool and without sub-agent.
# In this version, the agent only has a basic system prompt (no todo list in particular).
DO_FULLY_REDUCED = False

# Choose whether to run a reduced version where an initial sweep of experiments (e.g. on a grid) is given, but the agent cannot do any further experiments.
# In this version, the system prompts are the same, but in the initial message we tell the agent that it should ignore prompts related to doing experiments.
DO_ONLY_INITIAL_SWEEP = False

# Choose whether to run multiple sub-agents for the full set-up, the results of which are all given to the main agent.
DO_MULTIPLE_SUBAGENTS = False  # Can only be used in conjunction with the full setup.
IF_SO_HOW_MANY_SUBAGENTS = 3  # Number of sub-agents to run in the multiple sub-agent setup if DO_MULTIPLE_SUBAGENTS is True. Each sub-agent is given the same input, but they are independent and can give different results.


# Or choose another ablation option: (these are understood as single run types, cannot combine them.)

DO_NO_ANALYSIS_AGENT = False  # If True, the analysis sub-agent is not used. Uses adapted best system prompt for the main agent, which contains the TODOs of the analysis agent.

DO_NO_SEG_TOOL = False  # If True, the segmentation tool is not used and the result tool is the non-standardized one. Uses adapted best system prompt for the main agent, which does not contain the segmentation-related TODOs but generic replacements.

DO_DEFAULT_PROMPTS_BOTH_AGENTS = False  # If True, uses the full setup except that the system prompts for both agents are the default ones.

# ---------------------------------------

# If set to a tuple (string, int), return the results from the given zip file and call number instead of running the analysis agent:
# subagent_tools.RETURN_BYPASS_ZIPFILE_CALLN = ("zip-file-path-of-ALA", 1)
subagent_tools.RETURN_BYPASS_ZIPFILE_CALLN = None

# If set, bypass multiple agent call
# subagent_tools.RETURN_BYPASS_ZIPFILE_CALLN_multiple_agents = ("zipfile-path-of-ALA", 1)
subagent_tools.RETURN_BYPASS_ZIPFILE_CALLN_multiple_agents = None  # Set to None to run the multiple sub-agent setup normally.

# ---------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------
# END OF OPTIONS ------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------

assert not (DO_NO_SEG_TOOL and subagent_tools.RETURN_BYPASS_ZIPFILE_CALLN is None), "If DO_NO_SEG_TOOL is True, then subagent_tools.RETURN_BYPASS_ZIPFILE_CALLN must be set"

if not is_statistics_run:
    os.environ['OPENAI_API_KEY'] = OPENAI_API_KEY
else:
    os.environ['OPENAI_API_KEY'] = OPENAI_API_KEY_FOR_STATS

assert sum([DO_FULLY_REDUCED, DO_ONLY_INITIAL_SWEEP, DO_NO_ANALYSIS_AGENT, DO_NO_SEG_TOOL, DO_DEFAULT_PROMPTS_BOTH_AGENTS, DO_MULTIPLE_SUBAGENTS]) <= 1, "Only one of the ablation options can be set to True at a time."

assert not (use_claude_instead and use_gemini_instead), "Cannot set both use_claude_instead and use_gemini_instead to True."

assert (periodic_bdry_override is not None or hamiltonian_info["periodic_bdry"] is not None), "periodic_bdry must be set either in hamiltonian_info or in periodic_bdry_override."

periodic_bdry = periodic_bdry_override if periodic_bdry_override is not None else hamiltonian_info["periodic_bdry"]

short_model_name = hamiltonian_info["short_name"] + (f"_{param_transformation_func_override.__name__}" if param_transformation_func_override is not None else "")\
    + ("_periodic-bdry" if periodic_bdry else "_open-bdry") + (f"_{claude_version}" if use_claude_instead else "") + (f"_{gemini_version}" if use_gemini_instead else "") + (f"_{gpt_version}" if not use_claude_instead and not use_gemini_instead else "")

result_foldername = f"Try{try_number}_{short_model_name}" if not is_statistics_run else short_model_name

result_foldername += f"_{max_exp}_exps"

if DO_FULLY_REDUCED:
    result_foldername += "_ABLATED-FULLY-REDUCED"

if DO_ONLY_INITIAL_SWEEP:
    result_foldername += "_ABLATED-ONLY-INITIAL-SWEEP"

if DO_NO_ANALYSIS_AGENT:
    result_foldername += "_ABLATED-NO-ANALYSIS-AGENT"

if DO_NO_SEG_TOOL:
    result_foldername += "_ABLATED-NO-SEG-TOOL"

if DO_DEFAULT_PROMPTS_BOTH_AGENTS:
    result_foldername += "_ABLATED-DEFAULT-PROMPTS-BOTH-AGENTS"

if DO_MULTIPLE_SUBAGENTS:
    result_foldername += f"_MULTIPLE-SUBAGENTS-{IF_SO_HOW_MANY_SUBAGENTS}"
    assert isinstance(IF_SO_HOW_MANY_SUBAGENTS, int) and IF_SO_HOW_MANY_SUBAGENTS >= 2, "IF_SO_HOW_MANY_SUBAGENTS must be an integer and at least 2 if DO_MULTIPLE_SUBAGENTS is True."

if subagent_tools.RETURN_BYPASS_ZIPFILE_CALLN is not None:
    _zipfile, _call_n = subagent_tools.RETURN_BYPASS_ZIPFILE_CALLN

    result_foldername += f"_BYPASS-ANAG-WITH-{os.path.splitext(os.path.basename(_zipfile))[0]}-CALL{_call_n}"

result_foldername += f"_{addit_str}" if addit_str != "" else ""


if is_statistics_run:
    base_foldername = f"ResultsStatistics/{gpt_version + "/" if gpt_version != 'gpt-5.2' else ""}{result_foldername}_Run-"
    run_n = 1
    while True:
        result_foldername = f"{base_foldername}{run_n}/"
        try:
            if go:
                os.makedirs(result_foldername)
            elif os.path.exists(result_foldername):
                raise FileExistsError
            break
        except FileExistsError:
            run_n += 1
else:
    result_foldername = f"Results/{result_foldername}/"
    os.makedirs(result_foldername, exist_ok=True)

segtools.FOLDER = result_foldername
subagent_tools.FOLDER = result_foldername
segtools.CALL_n = 0
subagent_tools.CALL_n = 0
subagent_tools.CALL_n_multiple_agents = 0

print(f"Results will be saved in folder ./{result_foldername}\n")

# -------------------------------------------------------------------------------------
# Prepare the LLM model: --------------------------------------------------------------

if use_gemini_instead:
    ai_kwargs = dict(model=gemini_version,
                     thinking_level=gemini_thinking_level,
                     include_thoughts=True)

    model = ChatGoogleGenerativeAI(**ai_kwargs)
    sciexplorer.utils.model_specifics.MODEL_TYPE = "gemini"
    subagent_tools.MODEL_TYPE = "gemini"
    invoke_kwargs = None

elif use_claude_instead:
    ai_kwargs = dict(model=claude_version)
    model = ChatAnthropic(**ai_kwargs)
    sciexplorer.utils.model_specifics.MODEL_TYPE = "anthropic"
    subagent_tools.MODEL_TYPE = "anthropic"
    if timeout > 4*60+30:
        timeout = 4*60+30  # 4min 30s HARD LIMIT FOR USING THE CACHING OF TOKENS in Claude
        print("Warning: timeout clipped to hard limit of 4min30s for Claude.")
    invoke_kwargs={"thinking": {"type": "adaptive",},  "cache_control": { "type": "ephemeral"},}

else:
    ai_kwargs = dict(model=gpt_version)
    model = ChatOpenAI(**ai_kwargs)
    sciexplorer.utils.model_specifics.MODEL_TYPE = "openai"
    subagent_tools.MODEL_TYPE = "openai"
    invoke_kwargs={'reasoning': {'effort': openai_reasoning_effort,'summary': "auto"}, # kwargs passed when calling the model
                        'verbosity': 'high'}

subagent_tools.AI_MODEL_KWARGS = ai_kwargs
subagent_tools.AI_MODEL_INVOKE_KWARGS = invoke_kwargs
subagent_tools.TIMEOUT = timeout  # This line must be below the setting of MODEL_TYPE, since the timeout could be lowered for anthropic.

# ---------------------------------------------------------------------------------------------------
# Prepare experiment instance: -------------------------------------------
num_initial_guesses = 100

experiment_init = hamiltonian_info | dict(
    max_experiments=max_exp,
    do_log_points_of_measurement=do_log_points_of_measurement,
    savefig_folder=result_foldername,
    periodic_bdry=periodic_bdry,
    num_initial_guesses=num_initial_guesses)

subagent_tools.N_DIM = experiment_init["N_DIM"]  # Set the global variable in the sub-agent tools for the number of dimensions of the lattice, needed for checking the input shapes for the functions provided by the agent.

if param_transformation_func_override is not None:
    experiment_init |= {"param_transformation_func": param_transformation_func_override}

experiment = clspins.ClassicalSpinSystem(**experiment_init)

# ---------------------------------------------------------------------------------------------------
# Set the system prompt and intermediate prompts for the exploration, and the result tool: ----------------------------

if DO_FULLY_REDUCED:
    system_prompt = sys_prompts.default
    intermediate_prompts = inter_prompts.default  # No mention of any todo list, since there is none.
    # No analysis sub-agent
    # is used
    analysis_toolbox_str = 'fully_reduced_setup'
    clspins.ClassicalSpinSystem.save_phase_diagram = clspins.ClassicalSpinSystem.save_phase_diagram_NON_STANDARDIZED
    clspins.ClassicalSpinSystem.save_phase_diagram.__name__ = "save_phase_diagram"
    DO_SUBAGENT = False
    CAN_DO_EXPERIMENTS = True

elif DO_ONLY_INITIAL_SWEEP:
    system_prompt = sys_prompts.best
    intermediate_prompts = inter_prompts.single_msg_v1  # Mention to keep the todo list in mind.
    subagent_tools.SYSTEM_PROMPT = sys_prompts_analysis_agent.best
    subagent_tools.INTERMEDIATE_PROMPTS = inter_prompts.single_msg_v1
    analysis_toolbox_str = 'only_initial_sweep_setup'
    # Standardized
    # save_phase_diagram is used
    DO_SUBAGENT = True
    CAN_DO_EXPERIMENTS = False

elif DO_NO_ANALYSIS_AGENT:
    system_prompt = sys_prompts.best_no_analysis_agent
    intermediate_prompts = inter_prompts.single_msg_v1
    # No analysis sub-agent
    # is used
    analysis_toolbox_str = 'no_analysis_agent_setup'
    # Standardized
    # save_phase_diagram is used
    DO_SUBAGENT = False
    CAN_DO_EXPERIMENTS = True

elif DO_NO_SEG_TOOL:
    system_prompt = sys_prompts.best_no_seg_tool
    intermediate_prompts = inter_prompts.single_msg_v1
    subagent_tools.SYSTEM_PROMPT = sys_prompts_analysis_agent.best
    subagent_tools.INTERMEDIATE_PROMPTS = inter_prompts.single_msg_v1
    analysis_toolbox_str = 'no_seg_tool_setup'
    clspins.ClassicalSpinSystem.save_phase_diagram = clspins.ClassicalSpinSystem.save_phase_diagram_NON_STANDARDIZED
    clspins.ClassicalSpinSystem.save_phase_diagram.__name__ = "save_phase_diagram"
    DO_SUBAGENT = True
    CAN_DO_EXPERIMENTS = True

elif DO_DEFAULT_PROMPTS_BOTH_AGENTS:
    system_prompt = sys_prompts.default
    intermediate_prompts = inter_prompts.default
    subagent_tools.SYSTEM_PROMPT = sys_prompts_analysis_agent.default
    subagent_tools.INTERMEDIATE_PROMPTS = inter_prompts.default
    analysis_toolbox_str = 'full_exploration_setup'  # Same tools and execute_code docstring as the full exploration setup, but with default prompts for both agents.
    # Standardized
    # save_phase_diagram is used
    DO_SUBAGENT = True
    CAN_DO_EXPERIMENTS = True

elif DO_MULTIPLE_SUBAGENTS:
    system_prompt = sys_prompts.best_multiple_agents  # Adapted best prompt
    intermediate_prompts = inter_prompts.single_msg_v1
    subagent_tools.SYSTEM_PROMPT = sys_prompts_analysis_agent.best
    subagent_tools.INTERMEDIATE_PROMPTS = inter_prompts.single_msg_v1
    subagent_tools.N_AGENTS_FOR_MULTIPLE = IF_SO_HOW_MANY_SUBAGENTS
    analysis_toolbox_str = 'full_exploration_setup_multiple_subagents'
    # Standardized
    # save_phase_diagram is used
    DO_SUBAGENT = True
    CAN_DO_EXPERIMENTS = True

else:  # FULL SETUP
    system_prompt = sys_prompts.best
    intermediate_prompts = inter_prompts.single_msg_v1
    subagent_tools.SYSTEM_PROMPT = sys_prompts_analysis_agent.best
    subagent_tools.INTERMEDIATE_PROMPTS = inter_prompts.single_msg_v1
    analysis_toolbox_str = 'full_exploration_setup'
    # Standardized
    # save_phase_diagram is used
    DO_SUBAGENT = True
    CAN_DO_EXPERIMENTS = True


assert system_prompt is not None, "system_prompt is None."
assert intermediate_prompts is not None, "intermediate_prompts is None."

print_del(experiment.save_phase_diagram.__name__, experiment.save_phase_diagram.__doc__)

if experiment.save_phase_diagram.__doc__ is None:
    raise ValueError("The save_phase_diagram tool does not have a docstring.")

# -----------------------------------------------------------------------------------------------------
# If sub-agent is not used, we add the budget of iterations and tool calls to the main agent's budgets, to make it a fair comparison.
if not DO_SUBAGENT:
    max_iterations += subagent_tools.MAX_ITERATIONS
    max_tool_uses += subagent_tools.MAX_TOOL_USES
    print(f"INFO: max_iterations increased to {max_iterations} to account for the sub-agent iterations in the other setups.")
    print(f"INFO: max_tool_uses increased to {max_tool_uses} to account for the sub-agent tool calls in the other setups.")

# ---------------------------------------------------------------------------------------------------
# Prepare the initial fields for the agent: ---------------------------------------------------------
if DO_ONLY_INITIAL_SWEEP:

    n_pts_per_dim = int(np.sqrt(experiment.max_experiments))
    if n_pts_per_dim**2 != experiment.max_experiments:
        raise ValueError(f"max_experiments must be a perfect square for the only_initial_sweep setup, but got {experiment.max_experiments}.")

    Amin, Amax, Bmin, Bmax = experiment.param_region
    A_vals = jnp.linspace(Amin, Amax, n_pts_per_dim)
    B_vals = jnp.linspace(Bmin, Bmax, n_pts_per_dim)
    A_array, B_array = jnp.meshgrid(A_vals, B_vals)

    if experiment.param_transformation_func is not None:
        A_array_transf, B_array_transf = experiment.param_transformation_func(A_array, B_array)
    else:
        A_array_transf, B_array_transf = A_array, B_array

    N_for_init_sweep = experiment.max_N

    print("Computing initial sweep for the agent... (this can take a while, depending on the system size and the number of experiments)")
    print(f"Using N={N_for_init_sweep}...")

    # If we cannot do a single sweep for all, then do successive sweeps:
    if experiment.max_experiments > experiment.max_sweep_size:
        n_sweeps = int(np.ceil(experiment.max_experiments / experiment.max_sweep_size))

        A_array_transf_flat = A_array_transf.flatten()
        B_array_transf_flat = B_array_transf.flatten()

        sub_arrays_A = jnp.array_split(A_array_transf_flat, n_sweeps)
        sub_arrays_B = jnp.array_split(B_array_transf_flat, n_sweeps)

        sub_spin_configs = []
        for i in range(n_sweeps):
            print(f"Doing sweep {i+1}/{n_sweeps}... ({sub_arrays_A[i].shape[0]} points)", flush=True)
            spin_configs, _, _ = experiment.multiple_solve(sub_arrays_A[i], sub_arrays_B[i], N_for_init_sweep)
            spin_configs.block_until_ready()
            sub_spin_configs.append(spin_configs)

        single_spin_config_shape = experiment.spin_config_shape_func(N_for_init_sweep)
        
        sub_spin_configs_concat = jnp.concatenate(sub_spin_configs, axis=0)
        print('Shape of concatenated spin_configs before reshaping:', sub_spin_configs_concat.shape, f'--> should be ({experiment.max_experiments}, {", ".join(str(dim) for dim in single_spin_config_shape)})')
        spin_configs = sub_spin_configs_concat.reshape(A_array_transf.shape + single_spin_config_shape)

    else:
        spin_configs, _, _ = experiment.multiple_solve(A_array_transf, B_array_transf, N_for_init_sweep)
        spin_configs.block_until_ready()
    print("Done. Obtained spin_configs of shape", spin_configs.shape)

    # Save initial experiment locations in the experiment instance:
    if experiment.do_log_points_of_measurement:
        for _A, _B in zip(A_array.flatten(), B_array.flatten()):
            experiment.points_of_measurement.append((_A, _B))

    name_A_array_var = "A_array"
    name_B_array_var = "B_array"
    name_spin_config_var = f"spin_configs_N{N_for_init_sweep}"
    initial_fields = {
        name_A_array_var: A_array,
        name_B_array_var: B_array,
        name_spin_config_var: spin_configs,
    }
else:
    initial_fields = None
# -----------------------------------------------------------------------------------------
# Prepare the first message to the agent: ---------------------------------------------------------

if CAN_DO_EXPERIMENTS:
    system_size_string = f"You must also set the system size N, up to a maximal value of N={experiment.max_N}."

    task_message = f"""You have access to an experimental system of classical continuous spins at zero temperature, arranged on {experiment.lattice_description}.
The system has two tunable parameters A and B that you must set when running an experiment. {system_size_string}
Spin configurations are encoded as arrays of shape {experiment.spin_config_shape_str}, where the last dimension denotes the 3D spin components."""

elif DO_ONLY_INITIAL_SWEEP:
    task_message = f"""You have access to experiment results for a system of classical continuous spins at zero temperature, arranged on {experiment.lattice_description}.
The system has two tunable parameters A and B, and a system size N.
Spin configurations are encoded as arrays of shape {experiment.spin_config_shape_str}, where the last dimension denotes the 3D spin components."""

else:
    raise Exception("This is not a valid option.")

subagent_tools.FULL_LATTICE_DESCRIPTION = f"""The spins are arranged on {experiment.lattice_description}.
Spin configurations are encoded as arrays of shape {experiment.spin_config_shape_str}, where the last dimension denotes the 3D spin components.
{experiment.additional_shape_info if experiment.additional_shape_info is not None else ""}
"""

if DO_SUBAGENT:
    print_del("subagent_tools.FULL_LATTICE_DESCRIPTION", subagent_tools.FULL_LATTICE_DESCRIPTION)

if experiment.additional_shape_info is not None:
    task_message += f" {experiment.additional_shape_info}\n"
else:
    task_message += "\n"

if DO_ONLY_INITIAL_SWEEP:
    task_message += f"""You are given the results of an initial sweep of experiments over a grid of (A, B) values, for a fixed system size N={N_for_init_sweep}. You do not have access to any further experiments.
You can access the results using the fields {name_A_array_var}, {name_B_array_var}, {name_spin_config_var}, which are directly accessible in execute_code and plot_from_code.\n"""

range_str = experiment.param_region_str
if range_str is None:
    range_str = ""
else:
    range_str = f" over the range {experiment.param_region_str}"

if CAN_DO_EXPERIMENTS:
    param_string_task = ", by varying the two system parameters to explore it"
else:
    param_string_task = ""

task_message += f"********************************************\nYOUR TASK: You must establish the phase diagram for this system to the best of your ability{range_str}{param_string_task}. The experimental system is finite, but you must answer with your best guess for the infinite-size case."""
task_message += "\n********************************************"

if DO_MULTIPLE_SUBAGENTS:
    timeout_str = f"Each tool (except for the analysis agents) has a maximum runtime of {timeout} seconds and is automatically terminated if it exceeds this limit."

elif DO_SUBAGENT:
    timeout_str = f"Each tool (except for the analysis agent) has a maximum runtime of {timeout} seconds and is automatically terminated if it exceeds this limit."

else:
    timeout_str = f"Each tool has a maximum runtime of {timeout} seconds and is automatically terminated if it exceeds this limit."

first_message = task_message + f"\n\n{timeout_str}"

if CAN_DO_EXPERIMENTS:
    sweep_size_limit_string = f" Do not perform sweeps over more than {experiment.max_sweep_size} (A, B) pairs in a single tool call." if experiment.max_sweep_size < experiment.max_experiments else ""
    first_message += f"\nYou may perform at most {experiment.max_experiments} experiments. Sweeps do count as multiple experiments.{sweep_size_limit_string}\n"
elif DO_ONLY_INITIAL_SWEEP:
    first_message += "\nIgnore any prompts related to doing experiments, concentrate on analyzing the existing results. Start by checking and understanding the input shapes, and feed the given data to the sub-agent as a first step.\n"
else:
    raise Exception("This is not a valid option.")

print_del("FIRST MESSAGE TO THE AGENT", first_message)

print_del("INTERMEDIATE PROMPT", intermediate_prompts)


# ------------------------------------------------------------------------------------------------
# Adapt execute_code tool to the chosen setup:

execute_code_with_replaced_exp_object = replace_argument(analysis.execute_code, "exp_obj", experiment)

def execute_code_wo_exp_obj(_fields:dict, code:str):
    return analysis.execute_code_wo_exp_obj(_fields, code)

# Insert the correct docstring depending on which tools are allowed in execute_code:
execute_code_with_replaced_exp_object.__doc__ = excode.docstrings[analysis_toolbox_str]
execute_code_wo_exp_obj.__doc__ = excode.docstrings[analysis_toolbox_str]

if CAN_DO_EXPERIMENTS:
    excode_tool = execute_code_with_replaced_exp_object
else:
    excode_tool = execute_code_wo_exp_obj

excode_tool.__name__ = "execute_code"


# Plot from code docstring (changed 'plt.tight_layout()' sentence to 'constrained_layout=True' in the docstring)
def my_plot_from_code(_fields:dict, code: str) -> dict:
    return analysis.plot_from_code(_fields, code)

my_plot_from_code.__name__ = "plot_from_code"
my_plot_from_code.__doc__ = pfcdoc.default

analysis_toolboxes = {
    'fully_reduced_setup': [
        my_plot_from_code,
        excode_tool  # No agent and no fitting for the fully reduced setup + generic system prompt
    ],
    'only_initial_sweep_setup': [
        my_plot_from_code,
        excode_tool,  # Don't give info about number of experiments remaining here, since the agent cannot do any experiments.
        segtools.automated_segmentation_fitting,
        subagent_tools.order_analysis_agent
    ],
    'no_analysis_agent_setup': [
        my_plot_from_code,
        excode_tool,
        segtools.automated_segmentation_fitting
    ],
    'no_seg_tool_setup': [
        my_plot_from_code,
        excode_tool,
        subagent_tools.order_analysis_agent
    ],
    'full_exploration_setup': [  # This is the full setup, the tools are the same in the DO_DEFAULT_PROMPTS_BOTH_AGENTS case.
        my_plot_from_code,
        excode_tool,
        segtools.automated_segmentation_fitting,
        subagent_tools.order_analysis_agent
    ],
    'full_exploration_setup_multiple_subagents': [
        my_plot_from_code,
        excode_tool,
        segtools.automated_segmentation_fitting,
        subagent_tools.order_multiple_analysis_agents  # Multiple agents in this case
    ]
        }

print_del(excode_tool.__name__, excode_tool.__doc__)
print_del(my_plot_from_code.__name__, my_plot_from_code.__doc__)


# Prepare timeout wrapper for all tools except the sub-agent and the segmentation fitting: ----------------------------------------------------
import functools
import time
import datetime
import copy

def get_tool_name(func):
    """Recover the tool name from what the tool node hands to the tool wrapper: this is the *bound* method
    tool.invoke, whose __name__ is 'invoke' for every tool. The real name is the attribute tool.name.
    Falls back to __name__ if a plain function is passed instead."""
    return getattr(getattr(func, "__self__", None), "name", getattr(func, "__name__", ""))


def run_with_timeout_except_for_subagent_and_seg_fitting(func, input, timeout):

    signal.alarm(0)  # Cancel any alarms.
    func_name = get_tool_name(func)
    if func_name == "order_analysis_agent" or func_name == "automated_segmentation_fitting" or func_name == "order_multiple_analysis_agents":
        return func(input)

    # Define a timeout handler
    def handler(signum, frame):
        raise TimeoutError(f"Function {func_name} timed out after {timeout} seconds.")

    signal.signal(signal.SIGALRM, handler)
    signal.alarm(timeout)  # Set the timeout to the specified value
    result = func(input)
    signal.alarm(0)  # Cancel the alarm if finished in time
    return result

timeout_func_except_subagent  = functools.partial(run_with_timeout_except_for_subagent_and_seg_fitting, timeout=timeout)


# TIMEOUT FUNCTION WITH ROLLBACK: careful, this is with deepcopy. So the reference to experiment is unchanged, but in case of timeout all attributes are cleared and rewritten by a clone
# This means that references to attributes of experiment are re-created

def reset_experiment_if_exception(function, input):
    experiment_copy = copy.deepcopy(experiment)
    print(f"Tool called at {datetime.datetime.now()}")
    try:
        ti = time.time()
        res = timeout_func_except_subagent(function, input)
        tf = time.time()
        print(f"Tool call finished at {datetime.datetime.now()}, totalling about {int((tf-ti)//60)} minutes, {(tf-ti)%60:.2f} seconds.")
        return res
    except Exception as e:  # IMPORTANT THAT IT CATCHES ALL EXCEPTIONS AND NOT JUST TIMEOUT (timeout may happen within a try except block in execute_code)
        signal.alarm(0)  # Cancel any alarms, in case the exception was not a timeout and the alarm is still active
        experiment.__dict__.clear()
        experiment.__dict__.update(experiment_copy.__dict__)
        raise e

# -----------------------------------------------------------------------------------------------------------------------------------------------------
# Set the tools:
tools = analysis_toolboxes[analysis_toolbox_str]

# Add the experiment tools if allowed in setup:
if CAN_DO_EXPERIMENTS:
    tools = [experiment.run_ground_state_experiment_with_parameters, experiment.run_ground_state_experiment_with_parameters_sweep] + tools

print_del("LLM has access to the following tools:", "\n".join([t.__name__ for t in tools + [experiment.save_phase_diagram]]))

# --------------------------------------------------------

add_to_saved_dict = {'timeout': timeout, 'max_exp': max_exp}
print_del("Additional info saved:", add_to_saved_dict)


# Start the exploration: --------------------------------------------------------
if go and __name__ == "__main__":
    print_del("Starting exploration...", "")
    final_state = run_exploration(
            model = model, # The language model to use
            initial_message = first_message, # The initial message to the agent
            result_tool = experiment.save_phase_diagram, # The tool to save the final result
            system_message = system_prompt, # The system prompt to guide the agent's behavior
            # List of messages to send to the agent in between iterations, will be cycled through if more iterations than messages
            intermediate_message_list=intermediate_prompts,
            max_iterations=max_iterations, # Maximum number of iterations to run
            max_tool_uses=max_tool_uses, # Maximum number of tool uses
            tools=tools, # tools to be used by the agent
            initial_fields=initial_fields, # Initial fields available eg. in the execute_code tool
            add_tools_to_fields=True, # Whether to add all tools as callable fields to the _fields dictionary, e.g. to call them from execute_code
            save_path= "./" + result_foldername, # Path to save the results
            # Wrapper to apply to each tool call, in this case to add a timeout.
            # Has to have the signature tool_wrapper(tool_function, inputs) (the tool_function should be called with tool_function(inputs))
            # This wrapper is only applied to direct tool calls, not to tools called from within other tools.
            tool_wrapper = reset_experiment_if_exception,
            print_intermediate=True, # Whether to print intermediate messages
            ask_for_final_message_str='Please summarize your exploration.', # Final message to ask the agent after the result tool was called.
            print_long_arrays=False, # Whether to print long arrays into the agents context (as opposed to saving them and providing a summary only)
            invoke_kwargs=invoke_kwargs,
            add_to_saved_dict=add_to_saved_dict, # additional information to add to the saved dictionary
            max_retries = 3, 
            backoff_factor = 2,
            initial_delay = 20,
            debug=False
    )
else:
    print_del("SYSTEM PROMPT", system_prompt)
    print_del("Exploration not started. Set go=True to start the exploration.", "")