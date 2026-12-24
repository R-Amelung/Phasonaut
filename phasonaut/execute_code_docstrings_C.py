docstrings = dict(
    default = 
"""Evaluate Python code.
This code can e.g. be used to transform the previously saved fields or to calculate or save new fields.
You cannot see any plots created with this tool.
Print statements are captured and returned in the result under the result_key 'stdout'.
The following variables are available during evaluation:
    all previously saved fields with their previously stated result_labels as variable names (as global variables).
    jax: jax for numerical operations.
    jnp: jax.numpy for numerical operations.
    np: numpy for numerical operations.
    scipy: scipy for numerical operations including optimization and solving differential equations.
    sklearn: scikit-learn.

IMPORTANT: Your code must set the variable 'result' to a dictionary in the end which should contain the newly generated data, for example: result={'<result_key>': <data>, ...}.
IMPORTANT: Via the result dictionary, you can in particular **save functions** that you define in the code, for future use.

Args:
    code: Python code that sets the result variable to a dictionary containing some newly generated data.

Returns:
    the result dictionary, also including an info about the remaining number of experiments allowed (key "n_experiments_left").""",
    default_wo_experiment_obj =
"""Evaluate Python code.
This code can e.g. be used to transform the previously saved fields or to calculate or save new fields.
You cannot see any plots created with this tool.
Print statements are captured and returned in the result under the result_key 'stdout'.
The following variables are available during evaluation:
    all previously saved fields with their previously stated result_labels as variable names (as global variables).
    jax: jax for numerical operations.
    jnp: jax.numpy for numerical operations.
    np: numpy for numerical operations.
    scipy: scipy for numerical operations including optimization and solving differential equations.
    sklearn: scikit-learn.

IMPORTANT: Your code must set the variable 'result' to a dictionary in the end which should contain the newly generated data, for example: result={'<result_key>': <data>, ...}.
IMPORTANT: Via the result dictionary, you can in particular **save functions** that you define in the code, for future use.

Args:
    code: Python code that sets the result variable to a dictionary containing some newly generated data.

Returns:
    the result dictionary.""",
    default_with_tools_in_exec =
"""Evaluate Python code.
This code can e.g. be used to transform the previously saved fields or to calculate or save new fields.
You cannot see any plots created with this tool.
Print statements are captured and returned in the result under the result_key 'stdout'.
The following variables are available during evaluation:
    all previously saved fields with their previously stated result_labels as variable names (as global variables).
    run_ground_state_experiment_with_parameters: This function controls the same experiment as the tool of the same name. You can use this to dynamically perform experiments.
    jax: jax for numerical operations.
    jnp: jax.numpy for numerical operations.
    np: numpy for numerical operations.
    scipy: scipy for numerical operations including optimization and solving differential equations.
    sklearn: scikit-learn.

Even when using other tools within this code, the whole execute_code call only counts as a single tool use. Experiment sweeps *do* count as multiple experiments.

IMPORTANT: Your code must set the variable 'result' to a dictionary in the end which should contain the newly generated data, for example: result={'<result_key>': <data>, ...}.
IMPORTANT: Via the result dictionary, you can in particular **save functions** that you define in the code, for future use.

Args:
    code: Python code that sets the result variable to a dictionary containing some newly generated data.

Returns:
    the result dictionary, also including an info about the remaining number of experiments allowed (key "n_experiments_left")."""
)

docstrings['default_with_tools_in_exec_v2'] = docstrings['default_with_tools_in_exec']
docstrings['default_with_tools_in_exec_v3'] = docstrings['default_with_tools_in_exec']

# -------------------------------------------------------------------------------------------------
# RUN TYPES FOR STATISTICS

docstrings['full_exploration_setup'] = docstrings['default_with_tools_in_exec']

docstrings['only_initial_sweep_setup'] = docstrings['default_wo_experiment_obj']

docstrings['fully_reduced_setup'] = docstrings['default_with_tools_in_exec']
docstrings['no_analysis_agent_setup'] = docstrings['default_with_tools_in_exec']
docstrings['no_seg_tool_setup'] = docstrings['default_with_tools_in_exec']
docstrings['full_exploration_setup_multiple_subagents'] = docstrings['default_with_tools_in_exec']