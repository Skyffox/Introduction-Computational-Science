"""CA lab 2: cycle lengths of the 256 elementary (Wolfram) cellular automata."""

import csv
from pathlib import Path

# Import pyics before pyplot: it selects the matplotlib backend for the GUI.
from pyics import GUI, Model  # isort: skip

import matplotlib.pyplot as plt
import numpy as np

from shared.cellular_automaton import apply_rule_set, build_rule_set, neighbourhood_indices
from shared.plotting import parse_args, save_and_show

CLASSES_FILE = Path(__file__).parents[1] / "data" / "rule_class_wolfram.csv"
NUM_RULES = 256
SIMULATIONS = 5  # Number of random starting rows per rule.
LABEL_STRIDE = 5  # Only label every n-th rule, so the axis stays readable.

TITLE = (
    "Plot of the average cycle time for each Wolfram rule. The standard "
    "deviation is shown with error bars. Each rule was tested 5 times. Each "
    "time with a random start configuration. \n"
    "The simulations are run with width=10 (since 2^8 already has 256 "
    "configurations so this should be enough) and height=1000 since I did not "
    "see any cycle finish after this. \n"
    "In the first plot we see most rules have fixed cycle lengths. In the "
    "second plot we can see the different classes with their corresponding "
    "behaviour. Class 1 has cycle times of 1 and a \n"
    "standard deviation of zero. Class 2 has cycle times greater than 1 but a "
    "standard deviation of zero. Class 3 contains chaotic non-periodic "
    "patterns and the class 4 \n"
    "rules turn into complex structures."
)


class Simulate(Model):
    """One-dimensional cellular automaton that follows a Wolfram rule."""

    def __init__(self, rule=30, k=2, r=1, width=50, height=50, random_start=False):
        """
        :param rule: The Wolfram rule.
        :param k: The number of states a cell can have.
        :param r: The number of neighbours on each side of a cell.
        :param width: The width of the population.
        :param height: The number of time steps, including the initial row.
        :param random_start: Whether to start with a random row, instead of a
        single 1 in the middle.
        """
        super().__init__()
        self.random_start = random_start
        self.make_param("r", r)
        self.make_param("k", k)
        self.make_param("width", width)
        self.make_param("height", height)
        self.make_param("rule", rule, setter=self.setter_rule)
        self.reset()

    def setter_rule(self, val):
        """Clips the rule between 0 and the maximum possible rule number."""
        rule_set_size = self.k ** (2 * self.r + 1)
        max_rule_number = self.k**rule_set_size
        return max(0, min(val, max_rule_number - 1))

    def setup_initial_row(self):
        """Returns the initial state for each of the cells in the first row."""
        if self.random_start:
            return np.random.randint(low=0, high=self.k, size=self.width)
        row = np.zeros(self.width)
        row[self.width // 2] = 1
        return row

    def reset(self):
        """Initializes the cells and converts the rule number to a rule set."""
        self.t = 0
        self.config = np.zeros([self.height, self.width])
        self.config[0] = self.setup_initial_row()
        self.rule_set = build_rule_set(self.rule, self.k, self.r)
        self.seen_rows = {}  # Maps each row to the time it first occurred.
        self.cycle = None  # Start and end time of the first cycle found.

    def draw(self):
        """Draws the current state of the grid."""
        plt.cla()
        plt.imshow(self.config, interpolation="none", vmin=0, vmax=self.k - 1, cmap="binary")
        plt.axis("image")
        plt.title(f"t = {self.t}")

    def step(self):
        """
        Performs a single step of the simulation by advancing time (and thus
        row) and applying the rule to determine the state of the cells.
        Returns True when the last row has been reached.
        """
        self.t += 1
        if self.t >= self.height:
            return True

        indices = neighbourhood_indices(self.config[self.t - 1], self.k, self.r)
        self.config[self.t] = apply_rule_set(self.rule_set, indices)

        # The next row only depends on the current one, so a row that has occurred
        # before means that we are in a cycle.
        first_seen = self.seen_rows.setdefault(tuple(self.config[self.t]), self.t)
        if self.cycle is None and first_seen != self.t:
            self.cycle = (first_seen, self.t)
        return False


def cycle_length(rule):
    """
    Runs a rule from a random initial row until it repeats itself.

    :return: The cycle length, or 0 if no cycle was found.
    """
    sim = Simulate(rule=rule, width=10, height=1000, random_start=True)
    while sim.cycle is None:
        if sim.step():
            return 0

    start, end = sim.cycle
    return end - start


def read_rule_classes():
    """Returns a list with the Wolfram class (1 to 4) of every rule."""
    with open(CLASSES_FILE, newline="", encoding="utf-8") as f:
        return [int(wolfram_class) for _, wolfram_class in csv.reader(f)]


def run_experiment():
    """
    Measures the average cycle length of all Wolfram rules. Outputs two plots:
    one ordered by rule number and one with the rules grouped by their class.
    """
    rules = np.arange(NUM_RULES)
    means = np.zeros(NUM_RULES)
    stds = np.zeros(NUM_RULES)

    for rule in rules:
        lengths = [cycle_length(rule) for _ in range(SIMULATIONS)]
        means[rule] = np.mean(lengths)
        stds[rule] = np.std(lengths)

        if means[rule] == 0:
            print(f"Rule {rule} does not have a cycle.")
        else:
            print(f"Rule {rule} has an average cycle time of {means[rule]} steps.")

    _, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 11))
    style = {"linestyle": "None", "markersize": 3, "marker": "o"}

    # Plot the rules ordered by their number.
    ax1.errorbar(rules, means, stds, **style)
    ax1.set_xticks(rules[::LABEL_STRIDE])
    ax1.set_xticklabels(rules[::LABEL_STRIDE], rotation=90)
    ax1.set_ylabel("Cycle steps")
    ax1.set_title(TITLE)

    # Plot the rules grouped by their class, with the classes next to each other.
    classes = np.array(read_rule_classes())
    colors = plt.cm.rainbow(np.linspace(0, 1, 4))
    grouped_rules = []
    for wolfram_class, color in enumerate(colors, start=1):
        members = rules[classes == wolfram_class]
        x = np.arange(len(members)) + len(grouped_rules)
        label = f"Class {wolfram_class}"
        ax2.errorbar(x, means[members], stds[members], c=color, label=label, **style)
        grouped_rules.extend(members)

    ax2.set_xticks(rules)
    ax2.set_xticklabels(grouped_rules, rotation=90)
    ax2.set_xlabel("Rules")
    ax2.set_ylabel("Cycle steps")
    ax2.legend()

    save_and_show("assignment2_cycle_lengths.png")


if __name__ == "__main__":
    args = parse_args(__doc__, gui=True)
    if args.gui:
        GUI(Simulate()).start()
    else:
        run_experiment()
