"""Command line options and figure output, shared by all scripts."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).parents[2] / "output"

# Set by parse_args(), used by save_and_show().
_show_figures = True


def parse_args(description, gui=False):
    """
    Parses the command line options of a script.

    :param description: Text to show for --help.
    :param gui: Whether the script has an interactive GUI (adds --gui).
    :return: The parsed options. --no-show is already handled here.
    """
    # Remembers --no-show for save_and_show(), so the scripts do not have to pass it on.
    global _show_figures

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="only save the figures, do not open a window for each of them",
    )
    if gui:
        parser.add_argument(
            "--gui",
            action="store_true",
            help="explore the model interactively instead of running the experiment",
        )

    args = parser.parse_args()
    _show_figures = not args.no_show
    return args


def label_plot(title, xlabel, ylabel):
    """Sets the title and axis labels of the current plot."""
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)


def save_and_show(filename):
    """
    Saves the current figure in the output directory, displays it (unless
    --no-show is used) and closes it, so the next plot starts empty.
    """
    OUTPUT_DIR.mkdir(exist_ok=True)
    plt.savefig(OUTPUT_DIR / filename)
    if _show_figures:
        plt.show()
    plt.close()
