"""CA lab 5: the spread of malaria between humans and mosquitoes on a 2D grid."""

from dataclasses import dataclass, field, replace

import matplotlib.pyplot as plt
import numpy as np
from numpy.random import randint, uniform

from shared.plotting import label_plot, parse_args, save_and_show


@dataclass(frozen=True)
class Parameters:
    """The settings of a malaria simulation. One time step is one day."""

    width: int = 50
    height: int = 50

    # Chance that a bite infects a human, and that a mosquito is born infected.
    infection_rate: float = 0.7
    immunity_rate: float = 0.05  # Chance that a human is born immune.
    num_humans: int = 500
    num_mosquitoes: int = 5000

    # Chance per day that a human dies.
    death_rate: float = 6.7 / 1000  # Of malaria, for infected humans.
    natural_death_rate: float = 0.0001  # Of other causes, for all humans.

    # Represents mosquito nets and insect repellents.
    net_probability: float = 0.6  # Chance that a human has a net.
    net_effectiveness: float = 0.9  # Chance that a net stops a bite.


@dataclass
class Cell:
    """A cell of the grid: at most one human and any number of mosquitoes."""

    human: dict | None = None  # See new_human().
    mosquitoes: list = field(default_factory=list)  # See new_mosquito().


def new_human(params):
    """Creates a healthy human, who can be immune or have a mosquito net."""
    return {
        "infected": False,
        "immune": uniform() < params.immunity_rate,
        "net": uniform() < params.net_probability,
    }


def new_mosquito(params):
    """Creates a mosquito, with a timer that tells it when to eat."""
    return {
        "infected": uniform() < params.infection_rate,
        "snack_timer": new_snack_timer(),
    }


def new_snack_timer():
    """Returns the number of days until the next meal: one to three."""
    return randint(1, 4)


def random_cell(grid, params):
    """Returns a random cell of the grid."""
    x = randint(params.width)
    y = randint(params.height)
    return grid[x][y]


def random_cell_without_human(grid, params):
    """Returns a random cell of the grid in which no human lives."""
    while True:
        cell = random_cell(grid, params)
        if cell.human is None:
            return cell


def create_grid(params):
    """Returns a grid that is randomly populated with humans and mosquitoes."""
    grid = [[Cell() for _ in range(params.height)] for _ in range(params.width)]

    for _ in range(params.num_humans):
        cell = random_cell_without_human(grid, params)
        cell.human = new_human(params)

    for _ in range(params.num_mosquitoes):
        random_cell(grid, params).mosquitoes.append(new_mosquito(params))

    return grid


def copy_grid(grid):
    """Returns a copy of the grid (a much faster version of copy.deepcopy)."""
    return [
        [
            Cell(
                human=cell.human and cell.human.copy(),
                mosquitoes=[mosquito.copy() for mosquito in cell.mosquitoes],
            )
            for cell in column
        ]
        for column in grid
    ]


def infected_percentage(grid, params):
    """Returns the percentage of humans that is infected."""
    num_infected = sum(cell.human is not None and cell.human["infected"] for column in grid for cell in column)
    return num_infected / params.num_humans * 100


def step_mosquitoes(grid, next_grid, x, y, params):
    """
    Lets the mosquitoes in cell (x, y) bite, die or move.

    :param grid: The state before this time step, which is only read. This way
    the outcome does not depend on what already happened in this time step.
    :param next_grid: The state after this time step, which is updated.
    """
    human = grid[x][y].human
    mosquitoes = grid[x][y].mosquitoes
    next_human = next_grid[x][y].human
    next_mosquitoes = next_grid[x][y].mosquitoes

    # Mosquito i has the same index in both lists: new arrivals are added at the
    # end, and going backwards means that a removal only shifts mosquitoes that
    # were already handled.
    for i in reversed(range(len(mosquitoes))):
        next_mosquito = next_mosquitoes[i]
        next_mosquito["snack_timer"] -= 1

        if next_mosquito["snack_timer"] < 1:
            # A human without a net can always be bitten, a net sometimes fails.
            can_bite = human is not None and (not human["net"] or uniform() > params.net_effectiveness)
            if not can_bite:
                # The mosquito dies since there was nothing to feed on, and a
                # new one is born somewhere else.
                del next_mosquitoes[i]
                random_cell(next_grid, params).mosquitoes.append(new_mosquito(params))
                continue

            if (mosquitoes[i]["infected"] and not human["immune"] and uniform() < params.infection_rate):
                next_human["infected"] = True

            # A healthy mosquito gets infected by biting an infected human.
            if human["infected"]:
                next_mosquito["infected"] = True

            next_mosquito["snack_timer"] = new_snack_timer()

        # Move to a random cell in the Moore neighbourhood (or stay in place),
        # wrapping around at the borders of the grid.
        new_x = (x + randint(-1, 2)) % params.width
        new_y = (y + randint(-1, 2)) % params.height
        del next_mosquitoes[i]
        next_grid[new_x][new_y].mosquitoes.append(next_mosquito)


def step_human(next_grid, x, y, params):
    """
    Lets the human in cell (x, y) die of malaria or natural causes. In that case
    a new human is born in another cell.
    """
    cell = next_grid[x][y]
    dies_of_malaria = cell.human["infected"] and uniform() < params.death_rate

    if dies_of_malaria or uniform() < params.natural_death_rate:
        # Choose the new cell first, so it is never the cell of the dead human.
        birth_cell = random_cell_without_human(next_grid, params)
        birth_cell.human = new_human(params)
        cell.human = None


def step(grid, params):
    """Returns the state of the grid after one time step."""
    next_grid = copy_grid(grid)

    for x in range(params.width):
        for y in range(params.height):
            step_mosquitoes(grid, next_grid, x, y, params)
            if grid[x][y].human is not None:
                step_human(next_grid, x, y, params)

    return next_grid


def simulate(params, num_steps):
    """Returns the percentage of infected humans after each time step."""
    grid = create_grid(params)
    percentages = []
    for _ in range(num_steps):
        grid = step(grid, params)
        percentages.append(infected_percentage(grid, params))
    return percentages


def plot_malaria(x, y, xlabel, ylabel, title, filename):
    """Generates a plot for one of the experiments."""
    plt.plot(x, y)
    label_plot(title, xlabel, ylabel)
    save_and_show(filename)


def main():
    """
    Runs the experiments:
    1. See how many infected humans there are per day, for five years.
    2. Increase the number of mosquitoes on the grid and check how many humans
       are infected with malaria after 1000 time steps.
    3. Increase the chance of a human receiving a mosquito net and check how
       many humans are infected with malaria after 1000 time steps.
    """
    params = Parameters()
    long_run = 365 * 5
    short_run = 1000
    prevalence_label = "Prevalence of malaria after 1000 time steps"

    print("Experiment 1: infections over time")
    plot_malaria(
        range(1, long_run + 1),
        simulate(params, long_run),
        "Time steps (in days)",
        "Percentage of infected humans",
        "Percentage of infected humans over time.",
        "assignment5_malaria_time.png",
    )

    print("Experiment 2: number of mosquitoes")
    population_sizes = np.linspace(0, 5000, 10)
    prevalences = []
    for size in population_sizes:
        print(f"  {int(size)} mosquitoes")
        variant = replace(params, num_mosquitoes=int(size))
        prevalences.append(simulate(variant, short_run)[-1])
    plot_malaria(
        population_sizes,
        prevalences,
        "Total number of mosquitoes on the grid",
        prevalence_label,
        "Spread of malaria with a variable number of mosquitoes.",
        "assignment5_density_mosquitoes.png",
    )

    print("Experiment 3: mosquito nets")
    net_probabilities = np.linspace(0, 1, 20)
    prevalences = []
    for probability in net_probabilities:
        print(f"  net probability {probability:.2f}")
        variant = replace(params, net_probability=probability)
        prevalences.append(simulate(variant, short_run)[-1])
    plot_malaria(
        net_probabilities,
        prevalences,
        "Chance for a human to acquire a net",
        prevalence_label,
        "Spread of malaria with a variable amount of mosquito nets.",
        "assignment5_net_prob.png",
    )


if __name__ == "__main__":
    parse_args(__doc__)
    main()
