"""CA lab 4: traffic congestion, modelled with Wolfram rule 184."""

import matplotlib.pyplot as plt
import numpy as np

from shared.cellular_automaton import apply_rule_set, build_rule_set, neighbourhood_indices
from shared.plotting import label_plot, parse_args, save_and_show

TRAFFIC_RULE = 184
CRITICAL_DENSITY = 0.5


def setup_initial_row(width, density):
    """Returns a randomly ordered row in which `density' of the cells is a car."""
    num_cars = int(width * density)
    row = [1] * num_cars + [0] * (width - num_cars)
    return sorted(row, key=lambda _: np.random.random())


def run_simulation(density, width=50, height=50):
    """
    Simulates traffic on a circular road.

    :param density: The fraction of the cells that contains a car.
    :param width: The number of cells of the road.
    :param height: The number of time steps, including the initial row.
    :return: The state of the road per time step, and the car flow: the average
    number of cars per time step that crosses the boundary of the road.
    """
    rule_set = build_rule_set(TRAFFIC_RULE, k=2, r=1)
    config = np.zeros([height, width])
    config[0] = setup_initial_row(width, density)

    for t in range(1, height):
        indices = neighbourhood_indices(config[t - 1], k=2, r=1)
        config[t] = apply_rule_set(rule_set, indices)

    # Rule 184 moves every car one cell to the right if that cell is empty.
    # A car crosses the boundary if it is in the last cell while the first cell
    # is empty. The last row is excluded since no step follows it.
    crossings = (config[:-1, -1] == 1) & (config[:-1, 0] == 0)
    return config, np.count_nonzero(crossings) / (height - 1)


def car_flow(time_steps, repetitions):
    """
    Measures the average car flow for 20 densities between 0 and 1.

    :param time_steps: The number of time steps per simulation.
    :param repetitions: The number of random initial states per density.
    :return: The tested densities and the car flow for each of them.
    """
    densities = np.linspace(0, 1, 20)
    flows = [np.mean([run_simulation(d, height=time_steps)[1] for _ in range(repetitions)]) for d in densities]
    return densities, flows


def critical_density_probabilities():
    """
    Estimates the probability of inferring the correct critical density for an
    increasing number of time steps, until it is at least 90%.

    :return: The tested numbers of time steps and the probability for each.
    """
    time_steps = []
    probabilities = []

    while not probabilities or probabilities[-1] < 0.9:
        time_steps.append(len(time_steps) + 2)
        correct = 0
        for _ in range(10):
            densities, flows = car_flow(time_steps[-1], repetitions=10)
            best_density = densities[np.argmax(flows)]
            # The densities are 1/19 apart, so only the two around 0.5 count.
            if abs(best_density - CRITICAL_DENSITY) < 0.05:
                correct += 1
        probabilities.append(correct / 10)

    return time_steps, probabilities


def plot_evolution(density, filename):
    """Plots the state of the road over time for a given density."""
    config, _ = run_simulation(density)
    plt.imshow(config, interpolation="none", vmin=0, vmax=1, cmap="binary")
    label_plot(
        f"Evolution of Wolfram rule 184 with density {density}",
        "Width of the population",
        "Amount of steps in time",
    )
    save_and_show(filename)


def plot_car_flow(time_steps, repetitions, filename):
    """Plots the car flow versus the car density."""
    densities, flows = car_flow(time_steps, repetitions)
    plt.plot(densities, flows)
    label_plot(
        "The car flow for different densities and different initial states. \n"
        f" With T={time_steps} and R={repetitions}.",
        "Density values",
        "Cars that crossed the system boundary",
    )
    save_and_show(filename)


def plot_critical_density(filename):
    """Plots how many time steps are needed to infer the critical density."""
    time_steps, probabilities = critical_density_probabilities()
    plt.plot(time_steps, probabilities)
    label_plot(
        "Amount of time steps taken versus the probability of\n"
        " inferring the correct critical density",
        "Time steps",
        "Probability",
    )
    save_and_show(filename)


def main():
    """Creates the figures for questions 2, 4, 5 and 6."""
    # Question 2.
    plot_evolution(0.4, "assignment4_04_density.png")
    plot_evolution(0.9, "assignment4_09_density.png")

    # Question 4.
    plot_car_flow(1000, 10, "assignment4_carflow.png")

    # Question 5.
    plot_car_flow(5, 3, "assignment4_carflow_undersampled.png")

    # Question 6.
    plot_critical_density("assignment4_tmin.png")


if __name__ == "__main__":
    parse_args(__doc__)
    main()
