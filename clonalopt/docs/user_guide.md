# clonalopt user guide

This guide shows how to install clonalopt, run it on a built-in problem, define your own problem
as formulas or as a Python function, use it from Python, and read and download the results.

1. [Install and start](#1-install-and-start)
2. [A first run](#2-a-first-run)
3. [Your own problem as formulas](#3-your-own-problem-as-formulas)
4. [Your own problem as a Python function](#4-your-own-problem-as-a-python-function)
5. [Using clonalopt from Python](#5-using-clonalopt-from-python)
6. [Reading the results](#6-reading-the-results)
7. [Downloaded files](#7-downloaded-files)
8. [Choosing the budget, the runs and the seed](#8-choosing-the-budget-the-runs-and-the-seed)
9. [Troubleshooting](#9-troubleshooting)
10. [Privacy and safety](#10-privacy-and-safety)

## 1. Install and start

clonalopt needs Python 3.10 or newer and a current web browser.

1. Install Python from https://www.python.org/downloads/ if the computer does not have it. On
   Windows, select "Add python.exe to PATH" in the installer.
2. Download the repository. On its page, choose Code and then Download ZIP, and extract the file.
   With Git, type `git clone https://github.com/aalbata/clonalopt` instead.
3. Open a command line in the folder that contains `requirements.txt`. On Windows 11, right-click
   the folder and choose Open in Terminal.
4. Create an environment, which keeps the packages apart from other Python projects, and activate
   it. On Windows, type

       python -m venv .venv
       .venv\Scripts\activate

   and on macOS or Linux

       python3 -m venv .venv
       source .venv/bin/activate

   If PowerShell answers that running scripts is disabled, type
   `Set-ExecutionPolicy -Scope Process RemoteSigned` and then the second line again. This applies
   only to the open window. The Command Prompt (cmd) does not need it.
5. Install both packages. This needs internet access, because pip also fetches NumPy, threadpoolctl
   and its own build tool.

       pip install ./rwcop ./clonalopt

Start the tool with

    python -m clonalopt

or with the command `clonalopt`, which pip installs. The page opens in your default browser at
http://127.0.0.1:8765/. The program prints the address and keeps running until you press Ctrl+C in
its window. In every new window, go to the same folder and activate the environment before you start
the tool. Options:

| Option | Effect |
|---|---|
| `--port N` | first port to try. When it is busy, the next 19 ports are tried. The program prints the address that it uses |
| `--no-browser` | start without opening the browser. Open the printed address yourself |
| `--problems FILE` | add the problems defined in a Python file (section 4). May be given several times |

The power system problems RC34 to RC43 and the livestock feed problems RC51 to RC57 use 15 data
tables of the official code of the suite, which are downloaded once, the first time one of these
problems is run. The card of such a problem announces the download. The other 40 built-in problems
and your own problems never need these tables. Section 9 explains how to install the tables
without internet access.

## 2. A first run

![The page after five runs on the welded beam design problem RC19](../../paper/figures/interface.png)

The page has four numbered panels.

1. **Problem.** Under "Built-in problems", choose a category or type a name or number in Search,
   for example `RC19` or `welded`, and click a problem or choose it with the arrow keys. The card
   below the list shows its category, variables, constraints, best known value and notes. The list
   also holds the worked example "RC ladder identification". Problems loaded with `--problems` form
   the category "Your Python problems", and the first of them is selected at the start.
2. **Budget and settings.** "Evaluation budget" is the number of evaluations of each run; one
   evaluation computes the objective and all constraints of one design. The buttons 1,000, 10,000
   and 100,000 set the budget, and "Suite budget" sets the budget that the rules of the suite allow
   for a built-in problem. "Runs" repeats the search with other seeds, for example with the seeds 5, 6
   and 7 for the seed 5 and three runs. Leave "Seed" empty for a random seed, or enter one to repeat a
   run (section 8 states when a repeated run is identical). "Advanced settings" holds the settings of
   the search method. An empty field stands for the default value, and "Restore defaults" resets all
   of them.
3. **Run.** Run starts the job and Stop ends it. A stopped run keeps the best design it found. The
   line below the progress bar shows the run and the number of evaluations used.
4. **Results.** The first line names the problem, the runs and the evaluations to which the results
   belong. During the first run, the page shows the objective and the constraint violation of the best
   design of the population. During later runs, it shows those of the best finished run. The
   convergence curves include the run in progress. When a run finishes, the page lists the
   best design, the value of every constraint, quantities derived from the design (for problems
   that define them) and a table of all runs. Section 6 explains each item.

Only one job runs at a time. A run can have at most 2,000,000 evaluations and a job at most 50 runs.
From Python there are no such limits (section 5). A job continues when you close the page. When you
open the page again, it shows the last job. The program keeps the last 20 jobs until it ends, so
download the results that you want to keep (section 7).

## 3. Your own problem as formulas

Open "Your own problem". The editor shows an example, which is a quick way to see the format. To
see another one, choose it under "Start from an example" and press "Load example". The page asks before
an example replaces a problem that you have typed.

1. Give the problem a name.
2. Add one row per variable with its name, lower bound, upper bound and, optionally, its unit.
   Names use letters, digits and underscores, do not start with a digit, and cannot be a Python
   keyword or the name of a function or constant such as `sin` or `pi`. Units are labels. Nothing is
   converted.
3. Write the objective to minimize, for example `(2*sqrt(2)*A1 + A2) * 100`. To maximize a quantity,
   write its negative value, for example `-(A1*A2)`.
4. Add one constraint per row, written as a comparison: `a <= b`, `a >= b` or `a = b` (also `==`).
   `<` counts as `<=`, and `>` counts as `>=`.
5. Press "Check problem". It names the formula that has an error, such as an unknown name or a
   misplaced operator, tries the formulas on three designs inside the bounds and warns when a value is
   not finite or a variable appears in no formula.

The page keeps your formulas while its browser tab is open. The file "Download results (JSON)" also
holds the formulas and the bounds, and section 7 shows how to use them again.

An inequality `a <= b` is met when a - b is at most 0. An equality `a = b` is met when |a - b| is at
most 0.0001, the tolerance of the suite. The results list this difference as the value of the
constraint, that is, a - b for `a <= b` and `a = b`, and b - a for `a >= b`. For example, the value of
`x1 + x2 >= 3` at a design with the sum 9 is -6, which means that the constraint is met with a margin
of 6. Inequalities are listed first and then the equalities, each in the order in which you wrote them.

Designs that violate a constraint are compared by their mean
violation, the average over all constraints of the amounts by which they are violated, in the units
in which the constraints are written. A constraint with large numbers therefore outweighs one with
small numbers. Divide both sides by the limit, for example `stress / 250 <= 1` instead of
`stress <= 250`, to give all constraints a similar weight. For an equality, the tolerance of 0.0001
then applies to the divided values.

Formulas may use numbers, the variable names, `+ - * / ^` (or `**`), the remainder `%`, parentheses,
`pi`, `e` and the functions `sin cos tan asin acos atan atan2 sinh cosh tanh exp log log10 log2 sqrt
abs floor ceil round min max`. The following rules apply.

- Write decimal numbers with a point, for example `0.5`. A comma separates the arguments of a function.
- Write every multiplication, for example `2*x1` and not `2 x1`.
- `-x^2` is -(x^2), as in Python.
- `log` is the natural logarithm.
- Angles are in radians. For an angle a in degrees, write `sin(a*pi/180)`.
- `round` rounds halves away from zero, so `round(2.5)` is 3.
- For a variable n that must be a whole number, write `round(n)` instead of n in every formula. The table
  of the best design shows n before it is rounded.
- The signs ≤ ≥ − × · ÷, which copied formulas often contain, are read as `<= >= - * * /`, and special
  spaces as ordinary ones.

A design is a failed evaluation (section 6) when its objective or one of its constraints has no finite
value, for example after a division by zero or for the logarithm of a negative number. It does not stop
the run. Only the operations and functions listed above are accepted, and a formula is never run as
Python code.

## 4. Your own problem as a Python function

When a design is evaluated by code (a simulation, a loop, a file read), write a Python file that
defines `PROBLEMS`, a list of problems, or `problem`, a single problem:

```python
from clonalopt import FunctionProblem

def beam(x):
    width, height = x
    stress = 6000.0 / (width * height**2)
    return width * height, [stress - 100.0]   # objective, inequality values g <= 0

variables = [("width", 1, 10, "cm"), ("height", 1, 20, "cm")]
PROBLEMS = [FunctionProblem("Beam", variables, beam)]
```

and start the tool in the folder of this file with `python -m clonalopt --problems beam.py`. The page
selects the problem, which belongs to the category "Your Python problems". Do not give the file the
name of a Python module, such as `numbers.py` or `random.py`, because Python would then load your file
in place of the module. `FunctionProblem` takes:

| Argument | Meaning |
|---|---|
| `name` | name shown in the page and the results |
| `variables` | one `(name, lower, upper)` or `(name, lower, upper, unit)` per variable. The bounds must be finite with lower < upper |
| `function` | returns `f`, `(f, g)` or `(f, g, h)` for one design: the objective, the inequality values (met when <= 0) and the equality values (met when abs(h) <= 0.0001). Write `[]` when there are no inequalities |
| `vectorized` | `True` when `function` takes all designs of a batch at once (see the example below), which can be faster for functions that are cheap to evaluate |
| `outputs` | optional function of one design returning rows `(label, value, unit, reference)` that the page lists under the best design, such as stresses or recovered parameters |
| `reference` | optional objective value to compare results with, such as a known optimum. The page then shows the relative gap |
| `description` | text shown with the problem |
| `notes` | one text or a list of texts, which are shown as separate paragraphs |
| `category` | heading of the problem in the list, "Your Python problems" by default |

With `vectorized=True`, the function receives an array with one row per design and one column per
variable. It returns the objective values of the n designs, an array of n rows with one column per
inequality, and one of n rows with one column per equality if there are any:

```python
def beam(X):
    width, height = X[:, 0], X[:, 1]
    stress = 6000.0 / (width * height**2)
    return width * height, (stress - 100.0)[:, None]

PROBLEMS = [FunctionProblem("Beam", variables, beam, vectorized=True)]
```

Return the constraints as numbers and not as conditions: `[1 - x[0]]` stands for x[0] >= 1, and a
value True or False is refused, as is None, which a helper function without `return` gives. Write all
inequalities in one list, `return f, [g1, g2]`, because the third part holds the equalities. A complex
value with an imaginary part other than zero, which Python gives for a negative number to a fractional
power, counts as undefined.

When a simulation fails for a design, return `float("nan")` alone. The design then counts as a failed
evaluation (section 6) and the search continues:

```python
def beam(x):
    try:
        stress = simulate(*x)
    except RuntimeError:
        return float("nan")
    return x[0] * x[1], [stress - 100.0]
```

An exception that the function raises and does not catch ends the job. The page shows its message with
the line of your file. Runs that have finished are kept, but the designs of the current run are lost,
and the remaining runs do not start. An exception in `outputs` is shown in place of its rows, and the
run is kept.

When the file is loaded, the function is called once at the middle of the bounds to count the
constraints. If it fails there without returning constraint values, up to ten other designs are tried.

Three complete examples are part of the repository: `clonalopt/examples/python_problem.py` is the
pattern above with an additional output, `clonalopt/examples/suspension.py` obtains its objective
from a simulation in the time domain, and `clonalopt/src/clonalopt/rc_ladder.py` is the worked
example of the page with derived outputs. A Python file can run any code, so load only files that
you trust.

## 5. Using clonalopt from Python

```python
import rwcop
from clonalopt import Settings, optimize

problem = rwcop.get_problem("RC19")
result = optimize(problem, budget=10_000, settings=Settings(), seed=1)
print(result.status, result.f, result.x)
```

Check `status` before using a design. Only the status `"feasible"` marks a design that meets every
constraint, each equality within 0.0001.

`optimize(problem, budget, settings=Settings(), seed=None, on_generation=None, should_stop=None)`
accepts a built-in problem, a `FunctionProblem` or any object with `dimension`, `lower`, `upper` and
`evaluate(batch)`. For an array of n designs with D variables, which has the shape (n, D), `evaluate`
returns the objective values f of shape (n,), the values g of the p inequality constraints of shape
(n, p) and the values h of the q equality constraints of shape (n, q), as a tuple or as an object with
these attributes. `on_generation(info, evaluations_used)` is called after each generation. Its first
argument has the fields `generation` (number of the generation), `scale` (step scale s), `success_share`
(share of improved copies), `best_f` and `best_violation` (objective and mean violation of the best
design of the population). The best design so far can be slightly better, because it can come from a
gradient estimate. The run stops early when `should_stop()` returns True. If this happens before the
first evaluation, there is no result, and `optimize` raises `clonalopt.StopRequested`. The result holds:

| Field | Meaning |
|---|---|
| `status` | `"feasible"`, `"infeasible"` or `"failed"` (section 6) |
| `x`, `f`, `g`, `h` | best design under the feasibility rules (section 6), its objective and its constraint values. In a failed run, `x` is the first design and the values are not usable |
| `violation`, `feasible` | mean constraint violation of the best design, and whether it is 0. The violation is infinite in a failed run |
| `evaluations`, `budget` | evaluations used and allowed; every design that is evaluated is counted |
| `evaluations_by_purpose` | evaluations used for the initial designs (`initial`), the copies (`clones`), the estimates of the constraint gradients (`gradients`), the repair steps (`repair`) and the random new designs (`newcomers`) |
| `failed_evaluations` | evaluations that gave no finite objective or constraint value |
| `history` | (evaluations, best objective, best mean violation) after each evaluated batch |
| `generations` | per generation: number, step scale, share of improved copies, objective and mean violation of the best design of the population |
| `seconds`, `evaluation_seconds` | run time, and the part of it spent in the function that evaluates the designs |
| `seed`, `settings`, `stopped` | seed, settings, and "budget" or "stop requested" |
| `problem_name`, `variable_names` | name of the problem and of its variables |

`result.to_dict()` gives the same content as plain Python types, with the names `problem` and
`variables` for the last two fields. The settings, with their defaults, are:

| Setting | Default | Meaning |
|---|---|---|
| `population` | 20 | number N of candidate designs (antibodies) kept |
| `clone_factor` | 1.39 | the design of rank r (r = 1 for the best) receives round(clone_factor x population / r) copies, the best design at least one |
| `cloning` | `"proportional"` | `"equal"` gives every design round(clone_factor x population) copies, at least one |
| `decay` | 1 | step size s exp(-decay a), but at most 1, as a fraction of the range of each variable. The affinity a is 1 for the best and 0 for the worst of the kept designs |
| `newcomer_share` | 0.1 | share of the N designs that random ones replace in each generation, beginning with the lowest-ranked |
| `adaptive` | `True` | adjust the common step scale s by the one-fifth success rule |
| `target_success` | 0.2 | share of improved copies at which s stays unchanged |
| `step_factor` | 1.3 | factor by which s grows or shrinks |
| `repair_steps` | 6 | largest number of repair steps for a copy of the best design. 0 switches the repair off. With the repair, one copy of the best design is repaired without being mutated, so keep clone_factor x population at 2 or more |

Values that no search needs are refused, because they could exceed the memory or make a single generation
endless. The limits are a `population` of 100,000, a `clone_factor` and a `step_factor` of 1,000, a `decay`
of 100, 1,000,000 `repair_steps`, and 1,000,000 copies and newcomers in a generation. `cloning` and
`adaptive` can be set only from Python. The method and the sources of the defaults are described in the
docstring of `clonalopt/src/clonalopt/algorithm.py` and in the [README of the tool](../README.md).

## 6. Reading the results

Every run ends with one of three states.

| State | Meaning |
|---|---|
| feasible | the best design meets every constraint, each equality within 0.0001 |
| infeasible | no evaluated design met every constraint; the design with the smallest mean violation is reported |
| failed | no evaluation gave a usable result; the page shows "No usable result" |

A design is a failed evaluation when its objective or one of its constraint values is not a finite
number, that is, when it is undefined or plus or minus infinity. A failed evaluation uses one
evaluation of the budget, ranks below every other design and is never reported as feasible.

- **Objective of the best design** and **Feasible.** The best design is chosen by the feasibility
  rules: a design that meets every constraint ranks above one that does not, feasible designs are
  compared by the objective and infeasible designs by their constraint violation. Over several
  runs, the best run is chosen in the same way.
- **Mean constraint violation.** The mean over all constraints of the amount by which each is
  violated, as in the rules of the suite; 0 means that every constraint is met.
- **Failed evaluations** appears when some evaluations gave no usable result.
- **Evaluations**, **Seed**, **Run time** and **Evaluations per second** belong to the best run.
- **Time in the problem's functions** is the share of the run time spent in evaluating designs. The
  rest is the time of the search method. When this share is large, a faster model saves more time
  than a change of the search settings.
- **Best known value** and **Relative gap to best known.** For built-in problems, the gap is
  (f - f*) / max(1, |f*|), where f* is the best known value listed with the suite. For RC13, RC18,
  RC28, RC29, RC30 and RC32 the listed value lies below the optimum of the official code, which is
  used instead. For a Python problem with a `reference`, the same gap is shown against that value.
  The gap is shown only for feasible results.
- **Feasible runs** counts the runs whose best design meets every constraint.
- **Summary of N runs** gives the number of feasible runs and the objective of the best, the median and
  the worst run, marked when that run is infeasible. The runs are ordered by the same rules as designs.
  For an even number of runs, the median run is the better of the two middle runs.
- **Best feasible objective** shows, for each run, the objective of the best feasible design found
  so far against the evaluations used; "Logarithmic scale" changes the vertical axis.
  **Mean constraint violation of the best design** shows how quickly each run reached feasibility.
- **Best design** lists each variable with its bounds. A marker shows a variable at one of its
  bounds. **Constraints at the best design** lists each constraint value with its status. For your own
  formulas, section 3 explains the sign of the value.
- **Derived quantities** appears for problems that calculate further values from the design, such as
  the component values of the RC ladder. The column "True or reference value" holds the value to
  compare with, if there is one.
- **All runs** lists, for each run, its seed, whether it is feasible, the objective, the violation,
  the relative gap (when a reference exists), the evaluations and the run time.

## 7. Downloaded files

The names of the files contain the number or the name of the problem.

**Download results (JSON)** gives the complete record: the tool name and version, the numerical
environment (Python, NumPy, the linear algebra library of NumPy with the processor type for which it
runs, operating system and processor), the problem description with your formulas and bounds, the
budget, the settings and, for each run, the fields of section 5 together with
`run` (index), `gap` (when a reference exists and the run is feasible) and `derived` (rows of
`outputs`), or `derived_error` with the message when that function failed. Numbers that are not
finite are written as `null`.

The file of a problem typed as formulas can be used in Python, for example to repeat a run or to change
the problem without typing it again:

```python
import json
from clonalopt import Settings, optimize
from clonalopt.custom import CustomProblem

with open("clonalopt_Beam_results.json", encoding="utf-8") as file:
    record = json.load(file)
problem = CustomProblem.from_dict(record["problem"]["spec"])
seed = record["results"][0]["seed"]
result = optimize(problem, record["budget"], Settings(**record["settings"]), seed)
```

**Download runs (CSV)** gives one row per run with the columns

| Column | Meaning |
|---|---|
| `run` | index of the run, from 0 (the page numbers runs from 1) |
| `seed` | seed of the run |
| `status` | feasible, infeasible or failed (section 6) |
| `feasible` | True when the best design meets every constraint |
| `objective` | objective of the best design; `inf` for a failed run |
| `mean_violation` | mean constraint violation of the best design |
| `evaluations` | evaluations used |
| `failed_evaluations` | evaluations that gave no finite objective or constraint value |
| `seconds` | run time in seconds |
| `evaluation_seconds` | part of the run time spent in evaluating designs |
| one column per variable | value of the variable at the best design |
| one column per constraint | value of the constraint at the best design. `g1, g2, ...` are inequalities, which are met when the value is at most 0, and `h1, h2, ...` are equalities. A problem typed as formulas has the formulas as names, and section 3 explains the sign of the value |

A name that is in use already receives a number, for example `seed (2)` for a variable named `seed`.

**Download convergence (CSV)** gives one row per evaluated batch with the columns `run`, `seed`,
`evaluations`, `best_objective` and `best_mean_violation`, the best design so far under the
feasibility rules.

## 8. Choosing the budget, the runs and the seed

The search is random, so different seeds can give different designs. For a new problem, start with
10,000 evaluations and several runs, for example five, and keep the best run. If most runs end
without a feasible design, raise the budget; problems with many equality constraints, such as the
power system problems of the suite, need much larger budgets. "Suite budget" gives the budget
allowed by the rules of the suite. The file `clonalopt/evaluation/results/problems.csv` holds the
results of the built-in problems at 1,000, 10,000 and 100,000 evaluations and at the budget of the
suite. For a problem of similar size and kind, its columns `feasible_rate` (share of the runs with a
feasible design) and `median_gap` (gap of the median run) show what to expect.

The runs of these problems support the following advice.

- **Up to about 30 variables.** The best of ten runs of 10,000 evaluations with different seeds was
  usually better than one run of 100,000. The number of antibodies in "Advanced settings" should grow
  with the budget of a run, from about 10 for 1,000 evaluations over the default 20 to 50 or more for
  100,000.
- **More variables.** Use about 100,000 evaluations for each run and the default settings. When such a run
  ends without a feasible design, another seed helps more than a longer run.

clonalopt is not the best method for every problem. The following alternatives need Python.

- **Smooth functions and continuous variables.** A gradient-based local search from several starting
  designs was more accurate, for example SLSQP, which SciPy offers as
  `scipy.optimize.minimize(..., method="SLSQP")`.
- **No equality constraints.** Differential evolution, which SciPy offers as
  `scipy.optimize.differential_evolution`, and CMA-ES often found better designs.
- **Slow simulations.** When one evaluation takes a minute or more, consider methods that replace most
  evaluations by a surrogate model.

The default settings were chosen on 12 development problems (`clonalopt/evaluation/protocol.py`).
The repair changes each variable a little to learn how the constraints react. For D variables, this
needs D + 1 evaluations. With 0 repair steps it is switched off.

The same problem, settings, budget and seed repeat a run exactly on the same computer with the same
versions of Python and NumPy. On another processor or operating system, or with another NumPy build,
the last digit of some operations can differ. The search compares designs, so such a difference can
change which design is kept and with it the rest of the run. Compare runs from different computers
through their feasibility and objective values. The JSON file records the environment of each run.
The linear algebra of the search always uses one thread, so the number of processor cores has no
influence on it.

## 9. Troubleshooting

| Situation | What to do |
|---|---|
| "running scripts is disabled on this system" | type `Set-ExecutionPolicy -Scope Process RemoteSigned` in this window and activate the environment again (section 1) |
| "No module named clonalopt" or "No module named clonalopt.\_\_main\_\_", "module 'rwcop' has no attribute 'get_problem'" or "cannot import name 'optimize' from 'clonalopt'" | the environment is not active in this window. Activate it and start again (section 1) |
| The browser does not open | open the address printed by the program, or start it with `--no-browser` and open the address yourself |
| "The optimizer cannot be reached" | the program has ended or its window was closed. Start it again |
| "no free port" | the default port and the next 19 are in use. Start with `--port` and another number |
| A run of RC34 to RC43 or RC51 to RC57 fails with a message about the official data tables | connect to the internet once and run the problem again. Without internet, download the file SOFTWARE.zip on another computer from https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation or from the archive address given in the message. The archive gives the file another name, so save it as SOFTWARE.zip. Copy it to the folder in which you type the commands, and run `python -m rwcop.official_data --from-zip SOFTWARE.zip`. `python -m rwcop.official_data --where` shows where the tables are kept, and the environment variable `RWCOP_DATA_DIR` selects another folder |
| "Cannot load FILE" at start | the file must define `PROBLEMS` or `problem`. The message names the error and its line in the file |
| "a run is already in progress" | only one job runs at a time. Stop it or wait for it to finish |
| Results are gone after a restart | the program keeps results only while it runs. Download them to keep them |
| The page shows "No usable result" | no evaluated design gave finite values. Check the formulas or the function at a design that you know, and narrow the bounds to the region where the model is defined |
| The formulas are rejected | press "Check problem" and correct the reported name or operator. "Formula rules" in the editor lists what is allowed |

## 10. Privacy and safety

The server listens only on the address 127.0.0.1, so the page cannot be reached from other
computers. It refuses requests from pages of other web sites, and nothing you enter is uploaded.
After the installation, the only network access is the one-time download of the official data tables
described in section 1.
Formulas are never executed as Python code. Python problem files are ordinary Python programs, so
load only files that you wrote or trust.
