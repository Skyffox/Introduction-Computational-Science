"""CA lab 3: Shannon entropy of random cellular automata versus Langton's lambda."""

# Import pyics before pyplot: it selects the matplotlib backend for the GUI.
from pyics import GUI, Model  # isort: skip

import matplotlib.pyplot as plt
import numpy as np

from shared.cellular_automaton import apply_rule_set, neighbourhood_indices
from shared.plotting import parse_args, save_and_show

REPETITIONS = 10

TITLE = (
    "Plot of the Shannon entropy versus lambda for different values of k. The "
    "Shannon entropy is used to find the average minimum number of bits to "
    "represent a series of symbols based on the \n"
    "frequency of those symbols. The higher the Shannon entropy in these plots "
    "means more randomness in our random table. We can see the most chaotic "
    "states happen at 1 - 1/k. \n"
    "The entropy usually decreases after this point."
)


class Simulate(Model):
    """One-dimensional cellular automaton with a random rule set."""

    def __init__(self, k=2, r=1, width=50, height=50, langton=0.5):
        """
        :param k: The number of states a cell can have.
        :param r: The number of neighbours on each side of a cell.
        :param width: The width of the population.
        :param height: The number of time steps, including the initial row.
        :param langton: The Langton parameter (lambda), between 0 and 1.
        """
        super().__init__()
        self.make_param("r", r)
        self.make_param("k", k)
        self.make_param("langton", langton, param_type=float)
        self.make_param("width", width)
        self.make_param("height", height)
        self.reset()

    def build_langton_rule_set(self):
        """
        Returns a random rule set (Langton's random-table method), where the
        Langton parameter is the chance that a neighbourhood does not lead to
        the quiescent state.
        """
        states = list(range(self.k))
        quiescent_state = np.random.choice(states)
        states.remove(quiescent_state)

        rule_set = []
        # The rule set has one new state for every possible neighbourhood.
        for _ in range(self.k ** (2 * self.r + 1)):
            if np.random.random_sample() > self.langton:
                rule_set.append(quiescent_state)
            else:
                rule_set.append(np.random.choice(states))
        return rule_set

    def reset(self):
        """Initializes the first row and the rule set with random values."""
        self.t = 0
        self.config = np.zeros([self.height, self.width])
        self.config[0] = np.random.randint(low=0, high=self.k, size=self.width)
        self.rule_set = self.build_langton_rule_set()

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
        return False


def shannon_entropy(values):
    """Returns the Shannon entropy (in bits) of the values in an array."""
    _, counts = np.unique(values, return_counts=True)
    probabilities = counts / counts.sum()
    return -np.sum(probabilities * np.log2(probabilities))


def simulate_entropy(k, langton):
    """
    Runs one random automaton and returns the Shannon entropy of the
    neighbourhoods that occurred in it.
    """
    sim = Simulate(k=k, langton=langton)
    while not sim.step():
        pass

    # Skip the initial row, which is always random. The last row is skipped
    # too, since its neighbourhoods are never used.
    return shannon_entropy([neighbourhood_indices(row, sim.k, sim.r) for row in sim.config[1:-1]])


def run_experiment():
    """
    Plots the Shannon entropy versus the Langton parameter for 2 to 5 states,
    using the random-table method.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    for k, ax in zip(range(2, 6), axes.flat, strict=True):
        print(f"Running the simulations for k={k}...")
        # With k^3 neighbourhoods, lambda can only be a multiple of 1 / k^3.
        langton_values = np.linspace(0, 1, k**3 + 1)

        for _ in range(REPETITIONS):
            entropies = [simulate_entropy(k, langton) for langton in langton_values]
            ax.scatter(langton_values, entropies, c="k", s=3)

        ax.set_xlabel("Lambda")
        ax.set_ylabel("H(X)")
        ax.set_title(f"Shannon entropy over lambda space for k={k} for {REPETITIONS} runs")

    # Shift the subplots down so the title fits.
    fig.suptitle(TITLE, y=0.97)
    fig.tight_layout()
    fig.subplots_adjust(top=0.85)

    save_and_show("assignment3_entropy.png")


if __name__ == "__main__":
    args = parse_args(__doc__, gui=True)
    if args.gui:
        GUI(Simulate()).start()
    else:
        run_experiment()
