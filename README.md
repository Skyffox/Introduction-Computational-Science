# Introduction Computational Science

Coursework for the bachelor course *Introduction Computational Science* at the
University of Amsterdam (2019). Each script simulates a model and plots the
results as figures. The scripts are in the `solutions/` folder.

| Script | Subject |
| --- | --- |
| `assignment2.py` | Cycle lengths of the 256 Wolfram rules (1D cellular automata) |
| `assignment3.py` | Shannon entropy versus Langton's lambda parameter |
| `assignment4.py` | Traffic congestion with Wolfram rule 184 |
| `assignment5.py` | Spread of malaria between humans and mosquitoes on a 2D grid |
| `ode1.py` | Solving differential equations with the Euler method |
| `graphs.py` | Graph theory and epidemics on random and scale-free networks |

## Requirements

- Python 3.12 or newer (tested with 3.13 and 3.15), including Tkinter. Tkinter
  is part of the standard Python installer for Windows and macOS.
- The packages in `requirements.txt`: NumPy, SciPy, Matplotlib and NetworkX.

Create a virtual environment and install the packages (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate it with `source .venv/bin/activate` instead.

## How to run

Run any of the scripts from the table, for example:

```powershell
python solutions/assignment4.py
```

Every figure is saved in `output/` and shown in a window. **The script waits until
you close the window** before it continues. To only save the figures:

```powershell
python solutions/assignment4.py --no-show
```

Assignments 2 and 3 also have an interactive mode, in which you can change the
parameters and step through the automaton:

```powershell
python solutions/assignment2.py --gui
```

Most scripts take one or two minutes. `graphs.py` takes about 5 minutes and
`assignment5.py` roughly 45 minutes (an estimate). The simulations are random, so
the results differ slightly between runs.

## Project layout

```text
solutions/
  assignment2.py ... assignment5.py   Cellular automata assignments
  ode1.py                             Differential equations assignment
  graphs.py                           Graphs assignment
  shared/
    cellular_automaton.py             Shared code for assignments 2, 3 and 4
    plotting.py                       Shared command line options and figure saving
  pyics/                              Model and GUI framework supplied by the course
data/
  rule_class_wolfram.csv              Wolfram class (1-4) of every rule, for assignment 2
output/                               Generated figures (created by the scripts, not in Git)
requirements.txt                      Python packages
.pylintrc                             Pylint rules
.gitignore                            Files that Git should ignore
```
