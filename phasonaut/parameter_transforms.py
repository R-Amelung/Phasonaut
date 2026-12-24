import jax.numpy as jnp


def const(A, B, invert=False):
    return A, B

def f1(A, B, c=-0.2, d=0.6, e=-0.12, g=-0.1, invert=False):
    """Nonlinear, invertible map (A, B) -> (x, y)."""
    if invert:
        return f1_inv(A, B, c, d, e, g)

    x = A + c * B**2 + d + g*B**3
    y = B + e
    return x, y

def f1_inv(x, y, c, d, e, g):
    """Exact inverse of f1."""
    B = y - e
    A = x - c*B**2 - d - g*B**3
    return A, B


def get_linear_trafo_for_minus3_to_3(A_lo, A_hi, B_lo, B_hi):
    """Maps [-3, 3] x [-3, 3] to [A_lo, A_hi] x [B_lo, B_hi]."""

    slope_A = (A_hi - A_lo) / 6
    slope_B = (B_hi - B_lo) / 6

    intercept_A = A_lo + 3 * slope_A
    intercept_B = B_lo + 3 * slope_B

    def trafo(A, B, invert=False):
        if invert:
            return (A - intercept_A) / slope_A, (B - intercept_B) / slope_B
        return slope_A*A + intercept_A, slope_B*B + intercept_B

    return trafo


f5 = get_linear_trafo_for_minus3_to_3(0.25, 0.6, 0.01, 0.3)
f5.__name__ = "f5"


f6 = get_linear_trafo_for_minus3_to_3(-1, 1, 0, 3.0)
f6.__name__ = "f6"


def double_A(A, B, invert=False):
    if invert:
        return 0.5*A, B
    return 2*A, B


def half_A(A, B, invert=False):
    if invert:
        return 2*A, B
    return 0.5*A, B


def double_B(A, B, invert=False):
    if invert:
        return A, 0.5*B
    return A, 2*B


def half_B(A, B, invert=False):
    if invert:
        return A, 2*B
    return A, 0.5*B


def eightfold_B(A, B, invert=False):
    if invert:
        return A, 0.125*B
    return A, 8*B


def eightfold_A(A, B, invert=False):
    if invert:
        return 0.125*A, B
    return 8*A, B


def dozenfold_B(A, B, invert=False):
    if invert:
        return A, B / 12
    return A, 12*B


def dozenfold_A(A, B, invert=False):
    if invert:
        return A / 12, B
    return 12*A, B


def swap(A, B, invert=False):
    return B, A


def half_both(A, B, invert=False):
    if invert:
        return 2*A, 2*B
    return 0.5*A, 0.5*B


def third_both(A, B, invert=False):
    if invert:
        return 3*A, 3*B
    return A/3, B/3


def sixth_both(A, B, invert=False):
    if invert:
        return 6*A, 6*B
    return A/6, B/6


def sixth_A_twelth_B(A, B, invert=False):
    if invert:
        return 6*A, 12*B
    return A/6, B/12