import re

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
import quantum_spins as qspins
import phasonaut.analysis_tool_wrappers as analysis
import phasonaut.execute_code_docstrings_Q as excode
import phasonaut.intermediate_prompts as inter_prompts
import phasonaut.system_prompts_Q as sys_prompts

from sciexplorer.utils.tool_parsing_utils import replace_argument
import analysis_subAgentQ as subagent_tools
import signal
import phasonaut.plot_from_code_docstrings as pfcdoc
import phasonaut.segmentation_tools as segtools
import analysis_subAgentQ_system_prompts as sys_prompts_analysis_agent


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
max_exp = 400 * 10  # Set maximal TOTAL number of experiments allowed (one experiment = one operator measured at one (A, B) point). Typically a factor larger than for classical, ...
# ... since in the classical case the agent can compute arbitrarily many observables from just one experiment.
# NOTE: If the sub-agent is used, HALF of this budget is given to the sub-agent and the rest to the main agent (see below). Any budget
# the sub-agent leaves unused is returned to the main agent when it finishes. If the sub-agent is NOT used, the main agent gets the full budget.
do_log_points_of_measurement = True  # If True, log and plot at the end all the points where the agent did experiments

go = True  # MUST BE TRUE TO START THE EXPLORATION. If False, only prints some info and stops.

is_statistics_run = True

try_number = 14  # Not needed to be set if is_statistics_run is True.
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

hamiltonian_info = hinfo.quantum_benchmark_model1
# hamiltonian_info = hinfo.quantum_benchmark_model2
# hamiltonian_info = hinfo.quantum_benchmark_model3
# hamiltonian_info = hinfo.quantum_benchmark_model4

# Choose a parameter transformation function (or None for no transformation) to OVERWRITE the one already in hamiltonian_info: -----------------------------------------

param_transformation_func_override = None
# -------------------------------------------------------------------------------------

# Choose whether we do the fully reduced version of the exploration, ie without segmentation tool and without sub-agent.
# In this version, the agent only has a basic system prompt (no todo list in particular).
DO_FULLY_REDUCED = False

# Or choose another ablation option: (these are understood as single run types, cannot combine them.)

DO_NO_ANALYSIS_AGENT = False  # If True, the analysis sub-agent is not used. Uses adapted best system prompt for the main agent, which contains the TODOs of the analysis agent.

DO_NO_SEG_TOOL = False  # If True, the segmentation tool is not used and the result tool is the non-standardized one. Uses adapted best system prompt for the main agent, which does not contain the segmentation-related TODOs but generic replacements.

DO_DEFAULT_PROMPTS_BOTH_AGENTS = False  # If True, uses the full setup except that the system prompts for both agents are the default ones.

# ---------------------------------------
# If set to a tuple (string, int), return the results from the given zip file and call number instead of running the analysis agent:

subagent_tools.RETURN_BYPASS_ZIPFILE_CALLN = None
# subagent_tools.RETURN_BYPASS_ZIPFILE_CALLN = ("zipfile-path", 1)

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

assert sum([DO_FULLY_REDUCED, DO_NO_ANALYSIS_AGENT, DO_NO_SEG_TOOL, DO_DEFAULT_PROMPTS_BOTH_AGENTS]) <= 1, "Only one of the ablation options can be set to True at a time."

assert not (use_claude_instead and use_gemini_instead), "Cannot set both use_claude_instead and use_gemini_instead to True."

short_model_name = hamiltonian_info["short_name"] + (f"_{param_transformation_func_override.__name__}" if param_transformation_func_override is not None else "")\
    + (f"_{claude_version}" if use_claude_instead else "") + (f"_{gemini_version}" if use_gemini_instead else "") + (f"_{gpt_version}" if not use_claude_instead and not use_gemini_instead else "")

result_foldername = f"Try{try_number}_{short_model_name}" if not is_statistics_run else short_model_name

result_foldername += f"_{max_exp}_exps"

if DO_FULLY_REDUCED:
    result_foldername += "_ABLATED-FULLY-REDUCED"

if DO_NO_ANALYSIS_AGENT:
    result_foldername += "_ABLATED-NO-ANALYSIS-AGENT"

if DO_NO_SEG_TOOL:
    result_foldername += "_ABLATED-NO-SEG-TOOL"

if DO_DEFAULT_PROMPTS_BOTH_AGENTS:
    result_foldername += "_ABLATED-DEFAULT-PROMPTS-BOTH-AGENTS"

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

print(f"\nResults will be saved in folder ./{result_foldername}\n")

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

experiment_init = hamiltonian_info |dict(
    max_experiments=max_exp,  # Adjusted below once we know whether the sub-agent is used (budget split).
    do_log_points_of_measurement=do_log_points_of_measurement,
    savefig_folder=result_foldername)

if param_transformation_func_override is not None:
    experiment_init |= {"param_transformation_func": param_transformation_func_override}

experiment = qspins.QuantumSpinSystem(**experiment_init)

# Sub-agent runs on fresh experiment instance, but needs the original reference to the main agent's experiment
# to pass back remaining budget and to write the new operators into the main agent's experiment instance.
subagent_tools.EXPERIMENT = experiment

# ---------------------------------------------------------------------------------------------------
# Set the system prompt and intermediate prompts for the exploration, and the result tool: ----------------------------

if DO_FULLY_REDUCED:
    system_prompt = sys_prompts.default
    intermediate_prompts = inter_prompts.default  # No mention of any todo list, since there is none.
    # No analysis sub-agent
    # is used
    analysis_toolbox_str = 'fully_reduced_setup'
    qspins.QuantumSpinSystem.save_phase_diagram = qspins.QuantumSpinSystem.save_phase_diagram_NON_STANDARDIZED
    qspins.QuantumSpinSystem.save_phase_diagram.__name__ = "save_phase_diagram"
    DO_SUBAGENT = False

elif DO_NO_ANALYSIS_AGENT:
    system_prompt = sys_prompts.best_no_analysis_agent
    intermediate_prompts = inter_prompts.single_msg_v1
    # No analysis sub-agent
    # is used
    analysis_toolbox_str = 'no_analysis_agent_setup'
    # Standardized
    # save_phase_diagram is used
    DO_SUBAGENT = False

elif DO_NO_SEG_TOOL:
    system_prompt = sys_prompts.best_no_seg_tool
    intermediate_prompts = inter_prompts.single_msg_v1
    subagent_tools.SYSTEM_PROMPT = sys_prompts_analysis_agent.best
    subagent_tools.INTERMEDIATE_PROMPTS = inter_prompts.single_msg_v1
    analysis_toolbox_str = 'no_seg_tool_setup'
    qspins.QuantumSpinSystem.save_phase_diagram = qspins.QuantumSpinSystem.save_phase_diagram_NON_STANDARDIZED
    qspins.QuantumSpinSystem.save_phase_diagram.__name__ = "save_phase_diagram"
    DO_SUBAGENT = True

elif DO_DEFAULT_PROMPTS_BOTH_AGENTS:
    system_prompt = sys_prompts.default
    intermediate_prompts = inter_prompts.default
    subagent_tools.SYSTEM_PROMPT = sys_prompts_analysis_agent.default
    subagent_tools.INTERMEDIATE_PROMPTS = inter_prompts.default
    analysis_toolbox_str = 'full_exploration_setup'  # Same tools and execute_code docstring as the full exploration setup, but with default prompts for both agents.
    # Standardized
    # save_phase_diagram is used
    DO_SUBAGENT = True

else:  # FULL SETUP
    system_prompt = sys_prompts.best
    intermediate_prompts = inter_prompts.single_msg_v1
    subagent_tools.SYSTEM_PROMPT = sys_prompts_analysis_agent.best
    subagent_tools.INTERMEDIATE_PROMPTS = inter_prompts.single_msg_v1
    analysis_toolbox_str = 'full_exploration_setup'
    # Standardized
    # save_phase_diagram is used
    DO_SUBAGENT = True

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

# -----------------------------------------------------------------------------------------------------
# Split the EXPERIMENT budget: if the sub-agent is used, it gets half the total budget and the main agent the rest.
# (Any unused sub-agent budget is returned to the main agent when the sub-agent finishes, so the total stays max_exp.)
# If the sub-agent is not used, the main agent keeps the full budget.
if DO_SUBAGENT:
    subagent_experiment_budget = max_exp // 2
    main_experiment_budget = max_exp - subagent_experiment_budget
    subagent_tools.MAX_EXPERIMENTS = subagent_experiment_budget
    experiment.max_experiments = main_experiment_budget
    print(f"INFO: sub-agent used -> experiment budget split as {main_experiment_budget} (main) + {subagent_experiment_budget} (sub-agent) = {max_exp} total.")
else:
    experiment.max_experiments = max_exp
    print(f"INFO: no sub-agent -> main agent gets the full experiment budget of {max_exp}.")

# ---------------------------------------------------------------------------------------------------
# Prepare the first message to the agent: ---------------------------------------------------------

task_message = f"""You have access to an experimental system of quantum spins at zero temperature, arranged on {experiment.lattice_description}.
The system has two tunable parameters A and B that you must set when running an experiment. You must also set the system size N."""
task_message += "\n"

range_str = experiment.param_region_str
if range_str is None:
    range_str = ""
else:
    range_str = f" over the range {experiment.param_region_str}"


task_message += f"********************************************\nYOUR TASK: You must establish the phase diagram for this system to the best of your ability{range_str}, by varying the two system parameters to explore it. The experimental system is finite, but you must answer with your best guess for the infinite-size case."""
task_message += "\n********************************************"

timeout_str = f"Each tool has a maximum runtime of {timeout} seconds and is automatically terminated if it exceeds this limit."
if DO_SUBAGENT:
    timeout_str = f"Each tool (except for the analysis agent) has a maximum runtime of {timeout} seconds and is automatically terminated if it exceeds this limit."

first_message = task_message + f"\n\n{timeout_str}"

first_message += f"\nYou may perform at most {experiment.max_experiments} experiments (one experiment = measuring one operator at one (A, B) point). Sweeps do count as multiple experiments.\n"

print_del("FIRST MESSAGE TO THE AGENT", first_message)

print_del("INTERMEDIATE PROMPT", intermediate_prompts)


# ------------------------------------------------------------------------------------------------
# Adapt execute_code tool to the chosen setup:

execute_code_with_replaced_exp_object = replace_argument(analysis.execute_code, "exp_obj", experiment)

# Insert the correct docstring depending on which tools are allowed in execute_code:
execute_code_with_replaced_exp_object.__doc__ = excode.docstrings[analysis_toolbox_str]

excode_tool = execute_code_with_replaced_exp_object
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
    ]
        }

print_del(excode_tool.__name__, excode_tool.__doc__)
print_del(my_plot_from_code.__name__, my_plot_from_code.__doc__)


# Prepare timeout wrapper for all tools except the sub-agent and the segmentation fitting: ----------------------------------------------------
import functools
import time
import datetime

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


# Only re-set n_experiments_done and points_of_measurement if an exception occurs, so that we don't copy all the big operator matrices.
def reset_experiment_if_exception(function, input):
    n_experiments_done_before = experiment.n_experiments_done
    points_of_measurement_before = list(experiment.points_of_measurement)
    print(f"Tool called at {datetime.datetime.now()}")
    try:
        ti = time.time()
        res = timeout_func_except_subagent(function, input)
        tf = time.time()
        print(f"Tool call finished at {datetime.datetime.now()}, totalling about {int((tf-ti)//60)} minutes, {(tf-ti)%60:.2f} seconds.")
        return res
    except Exception as e:  # IMPORTANT THAT IT CATCHES ALL EXCEPTIONS AND NOT JUST TIMEOUT (timeout may happen within a try except block in execute_code)
        signal.alarm(0)  # Cancel any alarms, in case the exception was not a timeout and the alarm is still active
        experiment.n_experiments_done = n_experiments_done_before
        experiment.points_of_measurement = points_of_measurement_before
        raise e

# -----------------------------------------------------------------------------------------------------------------------------------------------------
# Set the tools:
tools = analysis_toolboxes[analysis_toolbox_str]

# Add the experiment tools (quantum: measurement, sweep, and operator definition):
tools = [experiment.run_ground_state_experiment_with_parameters,
         experiment.run_ground_state_experiment_with_parameters_sweep,
         experiment.set_operator_for_ground_state_experiment] + tools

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
            initial_fields=None, # Initial fields available eg. in the execute_code tool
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