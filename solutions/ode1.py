"""Math exercise sheet 1: solving ordinary differential equations numerically."""

import matplotlib.pyplot as plt
import numpy as np

from shared.plotting import label_plot, parse_args, save_and_show


def euler_method(f, t0, t_end, x0, n, *params):
    """
    Solves the first order ODE dx/dt = f(t, x, *params) with the Euler method.

    :param f: the derivative dx/dt, as a function of t and x.
    :param t0: the initial time.
    :param t_end: the final time.
    :param x0: the initial value x(t0).
    :param n: amount of steps the solver will run for.
    :param params: the constants of the ODE, which are passed on to f.

    :return: the time and the estimated value of x at every step.
    """
    h = (t_end - t0) / n
    ts = [t0]
    xs = [x0]

    for _ in range(n):
        # Follow the slope at the start of the step, so before updating ts.
        xs.append(xs[-1] + h * f(ts[-1], xs[-1], *params))
        ts.append(ts[-1] + h)

    return ts, xs


# The derivatives (and some exact solutions) are named after the question they
# belong to. All derivatives take t and x, even if they do not use them, since
# euler_method passes both.


def f_3_1(t, x):
    """dx/dt = 1, with the exact solution x(t) = t for x(0) = 0."""
    return 1


def f_3_2(t, x):
    """dx/dt = 2t, with the exact solution x(t) = t^2 - 4 for x(0) = -4."""
    return 2 * t


def f_3_3(t, x):
    """dx/dt = -x, with the exact solution x(t) = 4 * e^-t for x(0) = 4."""
    return -x


def f_4_a(t, x, g, k):
    """
    The concentration of a protein that is generated at a constant rate g and
    degrades at a rate k.
    """
    return g - k * x


def f_4_f(t, g, k):
    """The exact solution of f_4_a for x(0) = 0: x(t) = g/k * (1 - e^(-k * t))."""
    return g / k * (1 - np.exp(-k * t))


def f_5_c(t, x, r, k):
    """A population with reproduction rate r and death rate k."""
    return r * x - k * x


def f_5_d(t, r, k):
    """The exact solution of f_5_c for x(0) = 1."""
    return np.exp((r - k) * t)


def f_5_e(t, x, r, k):
    """The same as f_5_c, but r and k fluctuate randomly in every time step."""
    r = r + np.random.uniform(-1, 1)
    k = k + np.random.uniform(-1, 1)

    return f_5_c(t, x, r, k)


def f_5_h(t, x, r, k):
    """A population whose reproduction also depends on its density: r * x^2."""
    return r * x * x - k * x


def f_5_i(t, x, x_max):
    """Logistic growth: the growth stops when x reaches the capacity x_max."""
    return x * (1 - x / x_max)


def f_5_o(t, x, x_max, r):
    """Logistic growth (f_5_i) with an additional death rate r."""
    return x * (1 - x / x_max) - r * x


def problem_3():
    """Solves three simple ODEs with different step sizes."""
    problems = [
        (f_3_1, 0, "3.1 Estimating ODE dx/dt = 1 with x(0) = 0"),
        (f_3_2, -4, "3.2 Estimating ODE dx/dt = 2t with x(0) = -4"),
        (f_3_3, 4, "3.3 Estimating ODE dx/dt = -x with x(0) = 4"),
    ]
    for number, (f, x0, title) in enumerate(problems, start=1):
        for steps in [3, 30, 300]:
            ts, xs = euler_method(f, 0, 3, x0, steps)
            plt.plot(ts, xs, label=f"step size: {3 / steps:g}")

        label_plot(f"{title} \n for varying step sizes", "t", "x(t)")
        plt.legend()
        save_and_show(f"ode1_assignment3_{number}.png")


def problem_4():
    """Studies dx/dt = g - k * x."""
    parameters = [(2, 3), (1, 1.5), (2, 2), (1, 1)]

    # Question e.
    for g, k in parameters:
        ts, xs = euler_method(f_4_a, 0, 5, 0, 1000, g, k)
        plt.plot(ts, xs, label=f"g = {g} and k = {k}")

    label_plot(
        "4.e Estimating ODE dx/dt = g - k * x with x(0) = 0 \n"
        " for varying g and k parameters",
        "t",
        "x(t)",
    )
    plt.legend()
    save_and_show("ode1_assignment4_1.png")

    # Question f.
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8))
    ts = np.arange(0, 5, 0.1)

    for g, k in parameters:
        # Use a step size of 0.1 / k: the faster x changes, the smaller the steps.
        steps = int(1 / (0.1 / k)) * 5
        label = f"g = {g} and k = {k}"
        ax1.plot(
            *euler_method(f_4_a, 0, 5, 0, steps, g, k),
            label=f"{label} and step size {5 / steps:.3g}",
        )
        ax2.plot(ts, f_4_f(ts, g, k), label=label)

    ax1.set_xlabel("t")
    ax1.set_ylabel("x(t)")
    ax1.set_title(
        "4.f Estimating ODE dx/dt = g - k * x with x(0) = 0 \n"
        " for varying g and k parameters"
    )
    ax1.legend()

    ax2.set_xlabel("t")
    ax2.set_title(
        "4.f Exact solution of the ODE plotted on the left \n"
        " x(t) = g / k * (1 - e^(-k * t))"
    )
    ax2.legend()
    save_and_show("ode1_assignment4_2.png")

    # Question h. The fixed point g / k is stable for k > 0: x(t) moves towards it.
    # For k < 0 it is unstable and x(t) moves away from it.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for (g, k), ax in zip([(2, 3), (-2, -3), (-3, 2), (3, -2)], axes.flat, strict=True):
        ax.axhline(g / k, color="r", label="Fixed point")
        ts, xs = euler_method(f_4_a, 0, 5, 0, 1000, g, k)
        ax.plot(ts, xs, label=f"g = {g} k = {k}")
        ax.set_xlabel("t")
        ax.set_ylabel("x(t)")
        ax.legend()

    fig.suptitle("4.h Plot to show whether ODE dx/dt = g - k * x is stable.")
    save_and_show("ode1_assignment4_3.png")


def problem_5():
    """Studies population growth."""
    parameters = [(2, 1), (1, 2), (2, 2)]

    # Question c, starting with ten rabbits in the population.
    for r, k in parameters:
        ts, xs = euler_method(f_5_c, 0, 5, 10, 1000, r, k)
        plt.plot(ts, xs, label=f"r = {r} and k = {k}")

    plt.ylim(0, 100)
    label_plot(
        "5.c Estimating ODE dx/dt = r * x - k * x with x(0) = 10 \n"
        " showing the three typical behaviours of x(t)",
        "t",
        "x(t)",
    )
    plt.legend()
    save_and_show("ode1_assignment5_1.png")

    # Question d, compared with the exact solution.
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8))
    ts = np.arange(0, 5, 0.1)
    for r, k in parameters:
        label = f"r = {r} and k = {k}"
        ax1.plot(*euler_method(f_5_c, 0, 5, 1, 1000, r, k), label=label)
        ax2.plot(ts, f_5_d(ts, r, k), label=label)

    ax1.set_ylim(0, 20)
    ax1.set_xlabel("t")
    ax1.set_ylabel("x(t)")
    ax1.set_title(
        "5.d Estimating ODE dx/dt = r * x - k * x with x(0) = 1 \n"
        " for varying r and k parameters"
    )
    ax1.legend()

    ax2.set_ylim(0, 20)
    ax2.set_xlabel("t")
    ax2.set_title("5.d Exact solution of the ODE plotted on the left \n x(t) = e^((r - k)* t)")
    ax2.legend()
    save_and_show("ode1_assignment5_2.png")

    # Question e.
    fig, axes = plt.subplots(1, 3, figsize=(15, 8))
    for (r, k), ax in zip(parameters, axes, strict=True):
        for _ in range(5):
            ax.plot(*euler_method(f_5_e, 0, 5, 10, 1000, r, k))
        ax.set_xlabel("t")
        ax.set_ylabel("x(t)")
        ax.set_title(f"r = {r} and k = {k}")

    fig.suptitle(
        "5.e Estimating ODE dx/dt = r * x - k * x with x(0) = 10 for varying r "
        "and k parameters. \n There is a little fluctuation for r and k per "
        "time step, each situation is drawn five times to clearly see whether "
        "it is stable."
    )
    save_and_show("ode1_assignment5_3.png")

    # Question h. The fixed point x = 1 is unstable: a population that starts
    # below it dies out and one that starts above it explodes.
    for x0 in [0.5, 1.0, 1.1]:
        ts, xs = euler_method(f_5_h, 0, 5, x0, 1000, 1, 1)
        plt.plot(ts, xs, label=f"x0 = {x0}")

    plt.ylim(-0.1, 10)  # Cut off the curve that explodes, to keep the others visible.
    label_plot(
        "5.h dx/dt = r * x * x - k * x for r = 1 and k = 1 and different x0.",
        "t",
        "x(t)",
    )
    plt.legend()
    save_and_show("ode1_assignment5_4.png")

    # Question i, starting below and above the capacity.
    for x0, x_max in [(5, 10), (10, 5)]:
        ts, xs = euler_method(f_5_i, 0, 10, x0, 1000, x_max)
        plt.plot(ts, xs, label=f"x = {x0} and x_max = {x_max}")

    label_plot("5.i dx/dt = x(1 - x / x_max) with different x and x_max", "t", "x(t)")
    plt.legend()
    save_and_show("ode1_assignment5_5.png")

    # Question l, including a negative start value, which is not realistic but
    # shows that the fixed point x = 0 is unstable.
    x_max = 5
    for x0 in range(-1, x_max + 2):
        ts, xs = euler_method(f_5_i, 0, 10, x0, 1000, x_max)
        plt.plot(ts, xs, label=f"x = {x0}")

    plt.ylim(-15, 12)
    label_plot(
        "5.l dx/dt = x(1 - x / x_max) with x ranging from -1 to x_max + 1 \n"
        " where x_max = 5",
        "t",
        "x(t)",
    )
    plt.legend()
    save_and_show("ode1_assignment5_6.png")

    # Question o. With only 34 steps the step size is too large for a good estimate.
    for r, steps in [(1, 1000), (1, 34), (2, 34)]:
        ts, xs = euler_method(f_5_o, 0, 100, 10, steps, 50, r)
        plt.plot(ts, xs, label=f"r = {r} and step size = {100 / steps:.3g}")

    plt.ylim(-50, 20)
    label_plot(
        "5.o dx/dt = x * (1 - x / x_max) - r*x with an example what happens \n"
        " when the deathrate is twice as high and when the step size is too large.",
        "t",
        "x(t)",
    )
    plt.legend()
    save_and_show("ode1_assignment5_7.png")


def main():
    """Runs problems 3, 4 and 5."""
    problem_3()
    problem_4()
    problem_5()


if __name__ == "__main__":
    parse_args(__doc__)
    main()
