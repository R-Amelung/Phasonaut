import sciexplorer.tools.coding_tools as coding
from sciexplorer.tools.tool_utils import exec_with_error_line, get_image

import sys
import io
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib
import scipy
import sklearn
import phasonaut.pw_logging as pwl

SHOW_PLOTS = True

def execute_code_wo_exp_obj(_fields:dict, code: str) -> dict:
    # Add docstring at runtime.
    globals_dict = _fields | {'result': None, 'jax': jax, 'jnp': jnp, 'np': np, 'scipy': scipy, 'sklearn': sklearn, 'numpy': np}

    # Remove any keys that end with pwl.pw, since those are just for logging purposes. Also remove tools that must never be called from execute_code.
    globals_dict = {k: v for k, v in globals_dict.items() if not (isinstance(k, str) and k.endswith(pwl.pw)) and not k in ("order_analysis_agent", "automated_segmentation_fitting", "order_multiple_analysis_agents")}
    
    captured_output = io.StringIO()
    old_stdout = sys.stdout
    stdout = ''
    try:
        sys.stdout = captured_output
        globals_dict = exec_with_error_line(code, globals_dict)
    except Exception as e:
        # DO NOT GIVE BACK STDOUT, since the agent could cheat the MAX_EXPERIMENTS limit by printing experiment results (n_experiments_done is reset when an exception happens).
        raise e
    finally:
        stdout = captured_output.getvalue()
        sys.stdout = old_stdout
        captured_output.close()
        try: 
            import matplotlib.pyplot as plt
            plt.close('all') # close any open plots, just in case; avoids possible memory leaks in long runs
        except Exception:
            pass

    if globals_dict['result'] is None:
        # DO NOT GIVE BACK STDOUT, since the agent could cheat the MAX_EXPERIMENTS limit by printing experiment results (n_experiments_done is reset when an exception happens).
        raise ValueError("The code did not set the result variable.")
    
    if not isinstance(globals_dict['result'], dict):
        # DO NOT GIVE BACK STDOUT, since the agent could cheat the MAX_EXPERIMENTS limit by printing experiment results (n_experiments_done is reset when an exception happens).
        raise ValueError("The result variable must be a dictionary.")

    # Attach captured output to the result ONLY IF NO EXCEPTION HAPPENED.
    globals_dict['result']['stdout'] = stdout
    return globals_dict['result']


def execute_code(_fields:dict, code: str, exp_obj) -> dict:
    # Add a docstring dynamically + replace argument exp_obj and then add it to tools
    return execute_code_wo_exp_obj(_fields, code) | {"n_experiments_left": exp_obj.max_experiments - exp_obj.n_experiments_done}


execute_code_wo_exp_obj.__name__ = "execute_code"
execute_code.__name__ = "execute_code"


def plot_from_code(_fields:dict, code: str) -> dict:
    # MUST SET DOCSTRING OF WRAPPER AT RUNTIME.
    try:
        globals_dict = _fields | {'matplotlib': matplotlib, 'plt': plt, 'jax': jax, 'jnp': jnp, 'np': np}

        # Remove any keys that end with pwl.pw. Also remove tools that must never be called from plot_from_code.
        globals_dict = {k: v for k, v in globals_dict.items() if not (isinstance(k, str) and k.endswith(pwl.pw)) and not k in ("order_analysis_agent", "automated_segmentation_fitting", "order_multiple_analysis_agents")}

        globals_dict = exec_with_error_line(code, globals_dict)
        Image = get_image()
        if SHOW_PLOTS:
            plt.show()
        return {'image': Image}
    finally: # since there is no except, the error gets propagated, but we can still make sure that plt.close('all') is called
        try:
            plt.close('all')
        except Exception:
            pass

plot_from_code.__name__ = "plot_from_code"