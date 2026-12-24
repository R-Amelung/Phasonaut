default = """Execute Python code that produces a plot from one or more previously saved arrays.
The following variables are available during evaluation:
    all previously saved fields with their previously stated result_labels as variable names (as global variables).
You may use the following libraries:
    matplotlib: for plotting.
    matplotlib.pyplot as plt: for plotting.
    jax: for numerical operations.
    jax.numpy: for numerical operations.
    numpy: for numerical operations.

Consider using constrained_layout=True to make sure that all parts of the plot are visible.
DO NOT call plt.show() in your code.

Args:
    code: Python code that produces a plot.

Returns:
    Image."""