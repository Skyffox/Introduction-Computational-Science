"""Final assignment: graph theory and epidemics on networks."""

from collections import Counter

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from shared.plotting import label_plot, parse_args, save_and_show

NUM_NODES = 10**5
TIME_STEPS = 500
INITIAL_INFECTED = 0.001  # Fraction of the nodes that is infected at the start.

# The two studied epidemics: (infection rate i, average degree <k>).
EPIDEMIC_1 = (0.01, 5)
EPIDEMIC_2 = (0.1, 0.8)


def simulate_epidemic(graph, i, time_steps):
    """
    Spreads an infection over a network. Infected nodes never recover.

    :param graph: The network, with nodes numbered from 0.
    :param i: The chance per time step that a node infects a neighbour.
    :param time_steps: The number of time steps.
    :return: The fraction of infected nodes and the average degree of the newly
    infected nodes, both per time step.
    """
    num_nodes = graph.number_of_nodes()
    neighbours = [list(graph.neighbors(v)) for v in range(num_nodes)]
    infected = (np.random.random(num_nodes) < INITIAL_INFECTED).tolist()
    num_infected = sum(infected)

    prevalence = []
    average_degree = []
    for _ in range(time_steps):
        # Start counting at 1 to avoid a division by zero. Time steps without new
        # infections therefore get an average degree of 1.
        total_degree = 1
        new_infections = 1
        for v in range(num_nodes):
            if infected[v]:
                continue
            # Every infected neighbour gets one chance to infect this node. This
            # includes neighbours that were infected earlier in this time step.
            for n in neighbours[v]:
                if infected[n] and np.random.random() < i:
                    infected[v] = True
                    new_infections += 1
                    total_degree += len(neighbours[v])
                    break

        num_infected += new_infections - 1
        prevalence.append(num_infected / num_nodes)
        average_degree.append(total_degree / new_infections)

    return prevalence, average_degree


def growth_rates(prevalence):
    """
    Approximates the reproduction number R0: the number of new infections per
    infected node in every time step, (I(t + 1) - I(t)) / I(t).
    """
    prevalence = np.asarray(prevalence)
    return np.diff(prevalence) / prevalence[:-1]


def simulate_erdos_renyi(i, k, time_steps, repetitions=3):
    """
    Simulates an epidemic on multiple random Erdos-Renyi networks.

    :param i: The infection rate.
    :param k: The average degree of the network.
    :return: The fraction of infected nodes and the reproduction number per time
    step, both averaged over the repetitions.
    """
    prevalences = []
    for _ in range(repetitions):
        graph = nx.fast_gnp_random_graph(NUM_NODES, k / NUM_NODES)
        prevalences.append(simulate_epidemic(graph, i, time_steps)[0])

    r0 = [growth_rates(prevalence) for prevalence in prevalences]
    return np.mean(prevalences, axis=0), np.mean(r0, axis=0)


def create_scale_free_graph(k):
    """Creates a network with p(k) ~ k^(-2.5) and the given average degree."""
    # Generate the expected degree of each node, then rescale to the average.
    degrees = np.array(nx.utils.powerlaw_sequence(NUM_NODES, 2.5))
    degrees = degrees / np.mean(degrees) * k
    return nx.expected_degree_graph(degrees, selfloops=False)


def mean_field_epidemic(time_steps, b):
    """
    Solves the coupled mean-field equations for the number of infected (I) and
    susceptible (S) nodes with the Euler method and a step size of 1.

    :param b: The infection probability per pair of nodes.
    :return: The fraction of infected nodes per time step, starting at t=0 (so
    one value more than time_steps).
    """
    infected = INITIAL_INFECTED * NUM_NODES
    susceptible = NUM_NODES - infected

    prevalence = [infected / NUM_NODES]
    for _ in range(time_steps):
        new_infections = (1 - (1 - b) ** infected) * susceptible
        infected += new_infections
        susceptible -= new_infections
        prevalence.append(infected / NUM_NODES)
    return prevalence


def plot_epidemics(x, y1, y2, ylabel, title, filename):
    """Plots a property (ylabel) of both epidemics over time."""
    plt.plot(x, y1, label=f"{ylabel}: i=0.01, <k>=5")
    plt.plot(x, y2, label=f"{ylabel}: i=0.1, <k>=0.8")
    label_plot(title, "Time t", ylabel)
    plt.legend()
    save_and_show(filename)


def questions_1():
    """Analyses a small example graph."""
    graph = nx.Graph([("1", "2"), ("2", "3"), ("3", "4"), ("4", "5"), ("3", "5")])

    nx.draw_networkx(graph, nx.spring_layout(graph), node_size=500)
    plt.title("Graph of questions 1")
    save_and_show("graphs_questions_1.png")

    # 1.a
    degree_counts = Counter(degree for _, degree in graph.degree())
    plt.bar(degree_counts.keys(), degree_counts.values(), width=0.80, color="b")
    label_plot("Degree Histogram", "Degree", "Count")
    save_and_show("graphs_questions_1_a.png")

    # 1.b
    print("Adjacency matrix:")
    print(nx.adjacency_matrix(graph).todense())

    # 1.f
    print("Clustering coefficients:", nx.clustering(graph))


def epidemics_1():
    """
    Simulates both epidemics on Erdos-Renyi networks.

    :return: The fraction of infected nodes per time step for both epidemics.
    """
    # 1.b. The times start at 1, since the initial state is not recorded.
    times = range(1, TIME_STEPS + 1)
    y1, r0_1 = simulate_erdos_renyi(*EPIDEMIC_1, TIME_STEPS)
    y2, r0_2 = simulate_erdos_renyi(*EPIDEMIC_2, TIME_STEPS)
    title = "Infected density for N=10^5 and different values for i and k, \nfor"
    plot_epidemics(
        times,
        y1,
        y2,
        "Infected density",
        f"{title} {TIME_STEPS} time steps.",
        "graphs_epidemics_1_b.png",
    )

    # Do the same but now for 30 time steps.
    short_y1, _ = simulate_erdos_renyi(*EPIDEMIC_1, 30)
    short_y2, _ = simulate_erdos_renyi(*EPIDEMIC_2, 30)
    plot_epidemics(
        range(1, 31),
        short_y1,
        short_y2,
        "Infected density",
        f"{title} 30 time steps.",
        "graphs_epidemics_1_b_2.png",
    )

    # 1.h. R0 compares two successive steps, so it has one value less.
    plot_epidemics(
        times[1:],
        r0_1,
        r0_2,
        "R0",
        "Approximated average of R0 over time for N=10^5 and \n"
        f"different i and k, for {TIME_STEPS} time steps.",
        "graphs_epidemics_1_h.png",
    )
    return y1, y2


def epidemics_3(y1, y2):
    """Compares the Erdos-Renyi epidemics with the mean-field approximation."""
    # 3.a. Choosing b = 1 - (1 - i)^(k / N) gives the mean-field model the same
    # initial R0 as the network. These are the rounded values from the assignment.
    mean_field_1 = mean_field_epidemic(TIME_STEPS, b=5e-7)
    mean_field_2 = mean_field_epidemic(TIME_STEPS, b=8.4e-7)

    times = range(TIME_STEPS + 1)
    plt.plot(times[1:], y1, label="Infected density: i=0.01, <k>=5")
    plt.plot(times[1:], y2, label="Infected density: i=0.1, <k>=0.8")
    plt.plot(times, mean_field_1, label="Approximated density for b=5 * 10**(-7)")
    plt.plot(times, mean_field_2, label="Approximated density for b=8.4 * 10**(-7)")
    label_plot(
        "The numerically approximated density over time for N=10^5 and \n"
        "different i and k, compared with the Erdos-Renyi graphs.",
        "Time t",
        "Y(t)",
    )
    plt.legend()
    save_and_show("graphs_epidemics_3_a.png")


def epidemics_4(y1, y2):
    """Compares the Erdos-Renyi epidemics with those on scale-free networks."""
    i1, k1 = EPIDEMIC_1
    i2, k2 = EPIDEMIC_2
    graph_1 = create_scale_free_graph(k1)
    graph_2 = create_scale_free_graph(k2)

    # 4.a
    scale_free_1, _ = simulate_epidemic(graph_1, i1, TIME_STEPS)
    scale_free_2, _ = simulate_epidemic(graph_2, i2, TIME_STEPS)

    times = range(1, TIME_STEPS + 1)
    plt.plot(times, y1, label="erdos renyi for i=0.01 and k=5")
    plt.plot(times, scale_free_1, label="scale free for i=0.01 and k=5")
    plt.plot(times, y2, label="erdos renyi for i=0.1 and k=0.8")
    plt.plot(times, scale_free_2, label="scale free for i=0.1 and k=0.8")
    label_plot(
        "Comparison of the infection rate in a Erdos-Renyi \n"
        "network and scale free network.",
        "Time t",
        "Y(t)",
    )
    plt.legend()
    save_and_show("graphs_epidemics_4_a.png")

    # 4.c
    _, average_degree_1 = simulate_epidemic(graph_1, i1, 50)
    _, average_degree_2 = simulate_epidemic(graph_2, i2, 50)

    plt.plot(range(1, 51), average_degree_1, label="i=0.01, k=5")
    plt.plot(range(1, 51), average_degree_2, label="i=0.1 and k=0.8")
    label_plot("Average degree of infections over time", "Time t", "Infected degrees")
    plt.legend()
    save_and_show("graphs_epidemics_4_c.png")


def main():
    """Runs all questions; parts 3 and 4 reuse the epidemics of part 1."""
    questions_1()
    y1, y2 = epidemics_1()
    epidemics_3(y1, y2)
    epidemics_4(y1, y2)


if __name__ == "__main__":
    parse_args(__doc__)
    main()
