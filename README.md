# clonalopt

clonalopt is an open-source tool for constrained engineering design. It searches for the design
variables that minimize an objective while every constraint is met. The search method is a clonal
selection algorithm, which follows the way immune cells are selected and copied, combined with a
control of the step size and a gradient-based repair of violated constraints. The tool opens a page
in your web browser and runs on your own computer. Nothing is uploaded.

A problem can be defined in three ways:

- as one of the 57 real-world problems of the CEC 2020 constrained optimization suite,
- as formulas typed in the page,
- as a Python function, which may call any simulation code.

The repository also holds the study of the accompanying paper, with the run records, a comparison
with six other optimizers, and the scripts that compute the figures, the tables of results and most
of the numbers quoted in the text.

| Folder or file | Content |
|---|---|
| `clonalopt/` | The tool: search method and browser page (`clonalopt/src/`), examples, user guide and tests |
| `clonalopt/evaluation/` | The study: rules, scripts, run records and result tables ([description of all files and columns](clonalopt/evaluation/README.md)) |
| `rwcop/` | The 57 problems in Python (`rwcop/src/`), checked against the official MATLAB code, with tests and the record of the check |
| `paper/` | Scripts for the figures, tables and quoted numbers of the paper, with their outputs |
| `reproduce.py` | Repeats the analysis, the tests, a sample of the runs or the whole study |
| `requirements.txt` | Exact versions of all packages used for the study |
| `SHA256SUMS.txt` | Checksums of all other files |

## Installation

clonalopt needs Python 3.10 or newer and a current web browser.

1. Install Python from https://www.python.org/downloads/ if the computer does not have it. On
   Windows, select "Add python.exe to PATH" in the installer.
2. Download the repository. On its page, choose Code and then Download ZIP, and extract the file. With
   Git, type `git clone https://github.com/aalbata/clonalopt` instead.
3. Open a command line in the folder that contains `requirements.txt`. On Windows 11, right-click the
   folder and choose Open in Terminal.
4. Create an environment for the packages and activate it. On Windows, type

       python -m venv .venv
       .venv\Scripts\activate

   and on macOS or Linux

       python3 -m venv .venv
       source .venv/bin/activate

   If PowerShell answers that running scripts is disabled, type
   `Set-ExecutionPolicy -Scope Process RemoteSigned` and then the second line again. This applies only
   to the open window. The Command Prompt (cmd) does not need it.
5. Install both packages with one command on every system:

       pip install ./rwcop ./clonalopt

The two packages are not published on PyPI, and clonalopt needs rwcop from this repository. The command
also installs the packages that they use, NumPy (1.24 or newer) and threadpoolctl (3.5 or newer), and
needs internet access for this. Later, only the first use of the official data tables needs it (see
below).

## First run

    python -m clonalopt

In every new window, go to the same folder and activate the environment before this command. The page
opens at http://127.0.0.1:8765/ and can be reached only from your own computer. Choose a problem and
press Run. During the first run, the page shows the objective and the constraint violation of the best
design of the population, and during later runs those of the best finished run. The convergence curves
include the run in progress. When a run finishes, the page lists the best design and the value of every
constraint. The [user guide](clonalopt/docs/user_guide.md) explains each step, the definition of your own
problems, the results and the downloaded files.

![The page of clonalopt after five runs of the welded beam design problem](paper/figures/interface.png)

The same search can be called from Python:

```python
import rwcop
from clonalopt import optimize

result = optimize(rwcop.get_problem("RC19"), budget=10_000, seed=1)    # welded beam design
print(result.status, result.f, result.x)
```

Only the status `feasible` marks a design that meets every constraint.

## Official data tables of 17 problems

The power system problems RC34 to RC43 and the livestock feed problems RC51 to RC57 use 15 data
tables of the official code of the suite. The organizers' repository states no license, so the
tables are not part of this repository. The first time one of these problems is evaluated, the file
SOFTWARE.zip (43 KB) is downloaded from a fixed commit of
https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation or, when that repository cannot
be reached, from the Software Heritage archive. Its SHA-256 checksum is compared with the expected
value, and the tables are kept in a folder on your computer. Later changes of the organizers'
repository therefore have no effect.

Without internet access, the run of such a problem ends with a message that names the missing file. In
this case, download the file on another computer from the address in the message, save it as
SOFTWARE.zip, copy it to the folder in which you type the commands, and run

    python -m rwcop.official_data --from-zip SOFTWARE.zip

The other 40 problems, formulas and Python functions never need these tables.

## Results

### Default settings

Each problem received 25 runs with the evaluation budget that the rules of the suite allow (100,000
evaluations for 27 problems and 200,000 to 1,000,000 for the others). The best design of each run
was recorded after 1,000, 10,000 and 100,000 evaluations and at the end.

| Group of problems | Problems | Feasible in most runs (1,000 / 10,000 / 100,000 / suite budget) | Near the best known value (1,000 / 10,000 / 100,000 / suite budget) |
|---|---|---|---|
| Chemical processes | 7 | 4 / 5 / 6 / 6 | 0 / 0 / 1 / 1 |
| Process synthesis and design | 7 | 7 / 7 / 7 / 7 | 5 / 6 / 6 / 6 |
| Mechanical design | 19 | 18 / 18 / 18 / 18 | 5 / 11 / 11 / 11 |
| Power systems | 11 | 1 / 2 / 8 / 9 | 0 / 1 / 1 / 1 |
| Power electronics | 6 | 6 / 6 / 6 / 6 | 0 / 1 / 1 / 1 |
| Livestock feed rations | 7 | 2 / 3 / 5 / 5 | 0 / 1 / 3 / 3 |
| All problems | 57 | 38 / 41 / 50 / 51 | 10 / 20 / 23 / 23 |
| Problems not used for choosing the settings | 45 | 29 / 32 / 39 / 40 | 8 / 16 / 19 / 19 |

### Comparison with other optimizers

Seven methods were run on all 57 problems with the same evaluation counter, 25 runs each. The settings
of clonalopt were chosen on 12 of the 57 problems, the development problems. The options of the other
optimizers were chosen on the same 12 problems and by the same rule. Random search has no options.

| Method | Feasible in most runs (1,000 / 10,000 / 100,000) | Near the best known value (1,000 / 10,000 / 100,000) | Time for 10,000 evaluations (s) |
|---|---|---|---|
| clonalopt | 38 / 41 / 50 | 10 / 20 / 23 | 0.44 |
| Evolution strategy with the same repair | 38 / 53 / 55 | 9 / 20 / 26 | 0.39 |
| Differential evolution (SciPy) | 24 / 27 / 35 | 10 / 19 / 23 | 0.39 |
| ISRES (pymoo) | 22 / 27 / 35 | 4 / 17 / 23 | 0.37 |
| CMA-ES (cma) | 25 / 34 / 39 | 9 / 21 / 25 | 0.89 |
| SLSQP with repeated starts (SciPy) | 36 / 46 / 50 | 18 / 30 / 43 | 0.63 |
| Random search | 19 / 21 / 22 | 3 / 4 / 4 | 0.01 |

No method is best in every respect. SLSQP is preferable when all functions are smooth and all variables
continuous. From 10,000 evaluations on, the evolution strategy with the same repair is feasible on the
most problems. clonalopt is feasible on more problems than differential evolution, ISRES and CMA-ES,
because of its repair for equality constraints. On the 24 problems without equality constraints, these three
are usually better from 10,000 evaluations on. After 10,000 evaluations, the differences on these problems
were significant in favor of differential evolution on 13, of ISRES on 12 and of CMA-ES on 13, and in favor
of clonalopt on 1, 4 and 2.

### Published runs of the 2020 competition

The organizers of the competition on this suite published 25 runs per problem for eight algorithms,
with the evaluation budget of the suite. The default settings of clonalopt with the same budget
compare as follows on 54 problems. RC22, RC28 and RC30 are left out, because some of the published
runs belong to other versions of them than the present official code
(`clonalopt/evaluation/competition.py` gives the reasons).

| Algorithm | Feasible in most runs | Near the best known value | Feasible runs (%) | Performance measure |
|---|---|---|---|---|
| clonalopt | 48 | 21 | 89 | 0.18 |
| SASS | 53 | 41 | 98 | 0.05 |
| COLSHADE | 39 | 29 | 73 | 0.08 |
| sCMAgES | 52 | 28 | 96 | 0.13 |
| BPMAgES | 48 | 24 | 88 | 0.19 |
| EnMODE | 31 | 18 | 57 | 0.24 |
| VMCH | 34 | 21 | 62 | 0.25 |
| DEQL | 33 | 22 | 61 | 0.57 |
| FCHA | 24 | 13 | 44 | 0.84 |

### Columns

- **Feasible in most runs**: number of problems on which more than half of the 25 runs hold a design
  that meets every constraint. An equality constraint counts as met within 0.0001, as in the rules
  of the suite.
- **Near the best known value**: number of problems whose median run is feasible with an objective f
  that satisfies f - f* <= 0.01 max(1, |f*|). The runs are ordered by the feasibility rules, that is,
  feasible runs first, by their objective, and then infeasible runs, by their mean violation. f* is
  the best known value listed with the suite. For the six problems whose listed value cannot be
  reached, f* is the optimum of the official code instead ([rwcop/README.md](rwcop/README.md)). The
  margin is one-sided, so a value below f* also counts.
- **Feasible runs**: share of the 25 runs of each compared problem that end with a design that meets
  every constraint.
- **Performance measure**: measure of the competition for the nine algorithms together, from 0 to 1.
  Lower is better.
- **Time for 10,000 evaluations**: median over the 57 problems of the median run time on the
  computer below, one run at a time, without the start of Python and the browser page.

One of the 57 problems, RC51, has no design that meets every constraint
([rwcop/README.md](rwcop/README.md)), so at most 56 problems can be feasible in most runs. The results of
every problem are in `clonalopt/evaluation/results/problems.csv` and `comparison.csv`. The columns of
all files are defined in
[clonalopt/evaluation/README.md](clonalopt/evaluation/README.md).

### Computer and software

Apart from the runs in other numerical environments, all results were computed on a laptop with the
processor 13th Gen Intel Core i9-13900H (14 cores, 20 logical processors) and 63.7 GB of memory under
Windows 11 Pro 10.0.26300, with Python 3.13.17, NumPy 2.5.2 and the packages listed in
`requirements.txt`. The official code of the suite was run there in MATLAB R2026b Update 4 and in GNU
Octave 11.3.0.

The same seed repeats a run exactly in this environment. Another processor, operating system or
NumPy build can round the last digit of an operation differently, and the search can then follow
another path. The runs of 10,000 evaluations were made in seven other environments as well, with
other versions of Python and NumPy, with other settings of the numerical libraries, under Linux and
on another computer. 40 or 41 problems were then feasible in most runs, against 41 here.

## Reproducing the results

The study used the package versions in `requirements.txt`, which need Python 3.12 or newer. Install
them together with both packages:

    pip install -r requirements.txt
    pip install ./rwcop ./clonalopt

| Command | What it does | Time |
|---|---|---|
| `python reproduce.py` | Computes the tables of results, the figures and `paper/numbers.csv` again from the stored run records and compares every file with the stored copy. It repeats only one run, the circuit example of the paper with 10,000 evaluations, which can end with other last digits on another computer. | under 1 minute |
| `python reproduce.py tests` | Runs the tests of both packages. | 1 minute |
| `python reproduce.py sample --runs 40 --workers 12` | Repeats 40 stored runs, chosen at random from all experiments, for their first 10,000 evaluations and compares them with the records. | under 1 minute |
| `python reproduce.py study --workers 12` | Repeats all experiments and the timing, compares the new run records with the stored ones and repeats the analysis. | 14 hours |

`--workers` is the number of runs at the same time. Use at most the number of processor cores. The times
are those of the computer above. The comparison with the published runs of the competition needs a file
of the organizers that carries no license. `python -m evaluation.competition`, called in the folder
`clonalopt`, downloads it (211 KB), checks it and computes the comparison again.

The four steps of `python reproduce.py` can also be run one by one. The files are then not compared
with the stored copies:

    cd clonalopt
    python -m evaluation.summarize
    python -m evaluation.robustness
    cd ../paper
    python scripts/figures.py
    python scripts/make_tables.py

Two parts need other software and are not repeated by `reproduce.py`: the picture of the page
(`clonalopt/tools/screenshot.py`, which needs Microsoft Edge or Google Chrome) and the check of the
problems against the official code ([rwcop/README.md](rwcop/README.md), which needs GNU Octave or MATLAB).

The files themselves can be checked with `sha256sum -c SHA256SUMS.txt` on Linux and in Git Bash, or
with `shasum -a 256 -c SHA256SUMS.txt` on macOS. In PowerShell, `Get-FileHash FILE` shows the checksum of
one file. Do this before `reproduce.py`, which writes the results again.

## Tests

The tests need pytest, which `requirements.txt` installs. Without the pinned versions, use
`pip install pytest`.

    cd rwcop
    python -m pytest
    cd ../clonalopt
    python -m pytest

All tests pass with the pinned packages under Windows with Python 3.13.17 and Python 3.12.10. They also
pass under Linux (Debian 13, Python 3.13.5), apart from the 24 tests that show the page in a browser,
which were skipped because that computer had none. The tests of the problem library and of the tool
itself, without those of the study, also pass with the lowest versions that the packages allow,
Python 3.10.11 and NumPy 1.24.0.

There are 231 tests of the problem library and 479 tests of the tool. They cover the
agreement with the official code, the evaluation counter, the search method, the three ways to define
a problem from the page to the downloaded files, invalid input, infeasible problems, failed
evaluations and stopped runs. Four tables of the supplement are compared with the result files.

A test is skipped when something that it needs is missing. These are the official data tables for the
tests of the 17 problems that use them, SciPy, pymoo and cma for the tests of the study, and Microsoft
Edge or Google Chrome for the tests that show the page. `python -m pytest -rs` lists the reasons.

## License

MIT, see [LICENSE.txt](LICENSE.txt). The official data tables of the suite are not part of this
repository and are not covered by this license.

## Citation

Citation information is in [CITATION.cff](CITATION.cff).

## Contact

Ali Al Bataineh, Higher Colleges of Technology, Ras Al-Khaimah, United Arab Emirates,
aalbataineh@hct.ac.ae
