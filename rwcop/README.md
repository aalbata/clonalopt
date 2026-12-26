# rwcop

rwcop is a Python implementation of the 57 problems of the real-world constrained optimization
suite of the 2020 IEEE Congress on Evolutionary Computation (CEC), published by Kumar et al.
(2020). Each problem follows the official MATLAB code of the suite and was checked against it. rwcop
needs only Python 3.10 or newer and NumPy; nothing has to be compiled.

## Install

rwcop is not published on PyPI. From the folder that contains this one:

    pip install ./rwcop

## Use

```python
import rwcop

problem = rwcop.get_problem("RC19")              # welded beam design
x = (problem.lower + problem.upper) / 2          # one design, or an (n, D) array of designs
e = problem.evaluate(x)
print(e.f, e.g, e.h)                             # objective, inequality and equality values
print(rwcop.mean_violation(e.g, e.h))            # 0 for a design that meets every constraint
```

An inequality constraint is met when its value is at most 0, and an equality constraint when its
absolute value is at most 1e-4, as in the guidelines of the suite. Each problem also carries its
name, category, dimension, bounds, numbers of constraints, best known value (`best_known`), the
evaluation budget of the suite (`max_evaluations`) and notes (`notes`) on differences between the
official code and its documentation. `rwcop.all_problems()` lists all 57 problems.

`rwcop.CountedProblem` counts every evaluated design, stops exactly at the budget (also within a
batch), keeps the best design under the feasibility rules and records the best design at chosen
fractions of the budget. Any search method can be run on it:

```python
counted = rwcop.CountedProblem(problem, 1000)
counted.evaluate(x)
print(counted.used, counted.best_f, counted.best_violation)
```

After the budget is used, a further call raises `rwcop.BudgetExhausted`. A design whose
objective or constraint values are not finite numbers is a failed evaluation: it is counted, receives
an infinite violation and is never reported as feasible. The official code returns such values for
some designs of RC02, RC12, RC17 (where x1 equals x2), RC20, RC25, RC28 (where x2 is 35/3), RC34 to
RC43 (where a voltage is zero) and RC51 to RC54.

## Data tables of 17 problems

The power system problems RC34 to RC43 and the livestock feed problems RC51 to RC57 use 15 data
tables of the official code. The organizers' repository states no license, so rwcop does not
redistribute the tables. The first time one of these problems is evaluated, rwcop downloads the
file SOFTWARE.zip (43 KB) from commit a148874a233f9fb8fa82fdae3b5739d1bba7020d of
https://github.com/P-N-Suganthan/2020-RW-Constrained-Optimisation, checks its SHA-256 checksum and
the checksum of each table, and keeps the tables in a folder on your computer (shown by
`python -m rwcop.official_data --where`; the environment variable `RWCOP_DATA_DIR` selects
another folder). Nothing is uploaded.

- Later changes of the organizers' repository have no effect, because the commit is fixed and a file
  with another checksum is refused.
- When GitHub does not deliver the file, rwcop asks Software Heritage, a public archive that holds
  the same file.
- When neither source can be reached, the evaluation ends with the error `DataUnavailable`. Its
  message names the 17 problems, the file and the command below. The other 40 problems work without
  the tables.

Without internet access, download SOFTWARE.zip on another computer from the commit named above or
from the address of the archive in the message. The archive gives the file another name, so save it as
SOFTWARE.zip. Copy it to the folder in which you type the command, and run

    python -m rwcop.official_data --from-zip SOFTWARE.zip

## Differences from the official code

- The official code keeps problem data in persistent variables between calls and reloads them only
  when the global variable `initial_flag` is reset. The official test script resets it before it
  evaluates a problem, but code that evaluates several problems one after another must reset it as
  well. rwcop evaluates each design independently and keeps no state between calls.
- For RC22, the official code applies a fallback constraint value to the whole batch when one
  candidate of the batch needs it, so a design can receive different values in different batches.
  rwcop evaluates each candidate on its own, which equals the official result for one candidate
  per call.
- RC17, RC21 and RC44 return 4, 8 and 91 inequality constraints, while the parameter file of the
  suite declares 3, 7 and 105. rwcop returns the constraints of the official code. The additional
  constraints of RC17 and RC21 exclude no design that meets the others, so the feasible designs are
  the same, but the mean violation of an infeasible design is divided by a larger number.
- RC44 asks for a distance of at least 200 m between its 15 turbines, but the official code does not
  check the 14 distances to the last turbine. A design can therefore be feasible although this turbine
  stands too close to another one.
- The official code returns one inequality and one equality constraint for RC31 that are always
  zero, and rwcop returns them as well. Every design within the bounds is feasible.
- The best known values listed for six problems lie below the optima of the official code. Those of
  RC18, RC28 and RC30 belong to versions with other variables. The official code uses plate
  thicknesses in steps of 0.0625 inch (RC18), at least 5 balls (RC28), and a whole number of coils
  and a wire diameter from a table (RC30). Those of RC13, RC29 and RC32 are rounded down.

  | Problem | Listed value | Optimum of the official code |
  |---|---|---|
  | RC13 | 26887 | 26887.422210752055 |
  | RC18 | 5885.3327736 | 6059.714335048436 |
  | RC28 | 14614.135715 | 16958.202286942123 |
  | RC29 | 2964895.4173 | 2964895.417339159 |
  | RC30 | 2.6138840583 | 2.6585591659695993 |
  | RC32 | -30665.538672 | -30665.538671783317 |

  The organizers' revision notes state the optimum of RC18, and `tests/test_optima.py` derives all
  six. rwcop keeps the listed values as `best_known` and records the optima in the notes of the
  problems.
- The best known values listed for at least eleven problems lie below the lowest objective of a design
  that meets the equality constraints exactly. A run can reach them only by using the tolerance of these
  constraints. On RC57, the difference is 1.1 percent of the listed value, so a design without any
  deviation cannot come within 1 percent of it. On the other ten problems it is at most 0.13 percent.

  | Problem | Listed value | Lowest objective with exact equality constraints | Difference |
  |---|---|---|---|
  | RC01 | 189.31162966 | 189.311629687 | 2.7e-8 |
  | RC02 | 7049.036954 | 7049.03695431 | 3.1e-7 |
  | RC04 | -0.38826043623 | -0.388082209188 | 1.8e-4 |
  | RC05 | -400.0056 | -400 | 0.0056 |
  | RC09 | 2.557654574 | 2.55781650604 | 1.6e-4 |
  | RC11 | 99.238463653 | 99.2396350536 | 0.0012 |
  | RC23 | 16.069868725 | 16.0902734933 | 0.020 |
  | RC52 | 3348.9821493 | 3348.98624977 | 0.0041 |
  | RC53 | 4997.606929 | 4998.05011433 | 0.44 |
  | RC54 | 4240.5482538 | 4241.33975383 | 0.79 |
  | RC57 | 3213.2917019 | 3248.95448431 | 36 |

  `tests/test_optima.py` checks these values. The exact optima of RC06, RC07, RC34 to RC43 and RC45 to
  RC50 were not derived, so the same can hold for them.
- The best known value listed for RC22, 0.52576870748, is not the optimum. The notes of the problem
  name a feasible design with 0.52325.
- The objective of RC24 is the largest minus the smallest gripping force over the stroke. The official
  code finds both forces with a local search (`fminbnd`), which can miss the smallest force at the end of
  the stroke. For example, the design (150, 149.9, 200, 0, 150, 101, 2.3) is feasible and gets 2.669,
  although its gripping force varies by 70.65. The objective then also jumps between designs that are
  almost equal. rwcop returns the values of the official code, and `tests/test_optima.py` shows the
  difference for this design.
- RC51 has no feasible design. The concentrates must weigh at least 9.2 kg and the roughages at least
  0.295 of the mass M of the ration, so M is at least 9.2 / 0.705 = 13.04965 kg. At most 0.4712 M may be
  moisture. The dry matter is therefore at least 0.5288 M = 6.90065 kg, but the equality constraint asks
  for 6.9 kg and allows 6.9001 kg with the tolerance of the suite. `tests/test_optima.py` repeats this
  calculation in exact arithmetic with the official table. The other 56 problems have feasible designs.
- RC55 and RC56 have feasible designs only within the tolerance of the equality constraints. For every
  design, at least one of the six constraints deviates from zero by more than 1.4e-5 on RC55 and by more
  than 5.1e-5 on RC56. `tests/test_optima.py` proves both limits in exact arithmetic.
- The seventh constraint of RC30 is zero in exact arithmetic. Rounding errors make it slightly
  positive for some designs, which then count as infeasible. rwcop computes it in the same order as
  the official code, but the last digit of a power can depend on the program and the processor. At 3 of
  the 10,000 random points of the check below, MATLAB and rwcop return different rounding errors.
  `tests/test_reference.py` therefore allows this constraint a difference of 1e-7.

## Differences between the suite article and the official code

The equations that Kumar et al. (2020) print in Section 2 of their article define other problems than
the official code in 32 cases. rwcop follows the code, which the organizers provided for the competition.
The table uses the symbols of the article. It leaves out rounded coefficients, small numerical terms,
constants and limits for which the article gives no numbers, equivalent formulations and clear misprints
such as a missing bracket. It also leaves out that the code lets the binary variables of RC08 to RC12
take the value -1, because this gives no better design. It does not say which version agrees with the
original source of a problem.

| Problem | Suite article | Official code and rwcop |
|---|---|---|
| RC06 | last term of h11: x18 x35 | x18 x38 |
| RC07 | x1 to x20 at most 150 | at most 140 for x4, 90 for x2, x3, x5, x13, x14 and x15, and 35 for the others |
| RC11 | exp(0.5 x5) in h2 and exp(0.4 x6) in h3 | exp(-0.5 x5) and exp(-0.4 x6) |
| RC12 | (1 - x1)^2 in f | (x1 - 1)^22 |
| RC13 | 5.357854 x1^2 + 0.835689 x4 x3 in f, a2 x4 x3 - a4 x4 x3 in g1, a10 x4 x3 in g3 | -5.357854 x1^2 - 0.835689 x4 x3, a2 x5 x3 - a4 x4^2 x3, a10 x4 x2 |
| RC14 | S_ij B_i <= V_j for each product i | sum of S_ij B_i over i <= V_j |
| RC19 | denominator 6 L^2 in the buckling load P_c | sqrt(30) L^2 |
| RC21 | five integer variables, M_h in N mm, M_s and M_f in N m | continuous variables, numbers used without a conversion of units |
| RC22 | f = max abs(i_k - i_0k) | f = max (i_k - i_0k) |
| RC23 | first bracket of f begins with 11, no factor pi/4 in f, no factor d_i^2 in the second fraction of C_i, 1 - R_i in P_i, a = 3 mm, -R_i <= 2 | 1, both factors, 1 - 1/R_i, a = 3 m, R_i >= 2 |
| RC24 | smallest and largest force over the stroke z in f | one local search for each of them, which can miss it |
| RC25 | g1, g2, g3, g5, g6 and g7 with the opposite sign, P0 >= 50 as g4, P = (log10(log10(8.122e6 mu + 0.8)) + 3.55)/10.04, 559.7 in the temperature rise | P0 <= 1000 as g1, temperature rise <= 50 as g4, P = (log10(log10(8.122e6 mu + 0.8)) - 10.04)/(-3.55), 560, f divided by 12 |
| RC26 | phi = 120 degrees, d_min = 25, -1/N_pi in the first root and the second root added in g9 to g12, gear of stage i - 1 in g22 to g24, g26 to g28, g30 to g32 and g34 to g36, pinion of stage i in c_i, no factor -1 in g61 to g64, N_p3 and N_p4 in g79 and g80 | 20 degrees, 25.4, 1/N_pi and both roots subtracted, gear of stage i, first pinion in all c_i, factor -1, N_p2 and N_p3 |
| RC28 | f maximized, Z >= 4, D_b <= zeta B_w as g4 | f minimized, Z >= 5, D_b >= zeta B_w, two additional factors in f_c |
| RC30 | a wire diameter of 0.0331 | 0.331 |
| RC31 | numbers of teeth, x_i >= 60 as g5 to g8, although the text gives 60 as the maximum | continuous variables, x_i <= 60 |
| RC32 | coefficient 0.00125447 of x1 x3 in G3 | 0.0012547 |
| RC33 | volume fraction equal to a given value | no limit of the volume; 30 filtered derivatives of the objective as inequality constraints |
| RC34 | squared magnitudes in f, positive sequence (Ia + a Ib + a^2 Ic) | magnitudes, negative sequence (Ia + a^2 Ib + a Ic) |
| RC41 | sums in h_k and h_(N+k) begin with the second bus | first bus |
| RC43 | f = sum of Q_i | f = 0.5 (sum of P_i + sum of Q_i) |
| RC44 | expected power minimized, although the text asks for its maximum, distances between all pairs of turbines | power maximized, no distances to the last turbine |
| RC45 to RC50 | harmonic orders 5, 7, 11, 13, ..., 97 | the order 89 is left out |
| RC51 to RC54 | g9 to g12 limit the masses of roughage and moisture | the masses are divided by the mass of the ration |

With the printed equations, no design is feasible for at least six of these problems, RC06, RC11, RC13,
RC23, RC25 and RC26. Two other differences affect the interpretation of results of the official code and
rwcop:

- In exact arithmetic, the constraints of RC33 are never positive, so every design within the bounds is
  feasible. At designs with many densities at the lower bound 0.001, rounding errors can make them
  positive. The design with all densities equal to 1 is the best, and its objective is the listed best
  known value.
- A search can shift the distortion in RC45 to RC50 to the order 89, which the code does not count. The
  design for RC45 in `clonalopt/evaluation/results/lower_values.csv` has the objective 0.0307, and 0.0585
  when the order 89 is included.

`tests/test_optima.py` checks the statement on RC33, the missing order and the missing distances of RC44,
and `paper/scripts/make_tables.py` computes the two objectives of RC45.

## Check against the official MATLAB code

The official code was run in MATLAB R2026b Update 4 at 67 fixed points per problem (the lower bounds,
the upper bounds, the midpoint and 64 random points), one candidate per call and as a batch. The
results are stored in `tests/data/reference`, compressed and without the column of zeros that the
official code returns when a problem has no inequality or no equality constraints.
`tests/test_reference.py` compares them with rwcop, and `tools/verification_table.py` summarizes the
agreement in `tools/output/verification.csv`. A second check used 10,000 random points per problem.
All 18.25 million values agree with rwcop, with a largest relative difference of 8.8e-9
(`tools/output/random_check.csv`). `tools/output/persistent_state_check.csv` records the effect of the
persistent data described above.

The official code also runs in GNU Octave, which is free. In Octave 11.3.0, it was run at 112,100
random designs, 2,000 per problem and 100 for RC44, whose official code needs several seconds per
design there. All 3,475,200 values agree with rwcop, with a largest relative difference of 3.1e-10
(`tools/output/octave_check.csv`).

To repeat this check, extract SOFTWARE.zip. Its folder `Software/CEC2020` holds the official code
(`cec20_func.m`). Open a command line in the folder of this file and write the designs:

    python tools/official_checks/check_points.py write points

Start Octave or MATLAB in the same folder and evaluate the designs with the official code:

    addpath('tools/official_checks')
    evaluate_points('<path of Software/CEC2020>', 'points', 'values')

Then compare the values with those of rwcop in the command line:

    python tools/official_checks/check_points.py compare points values octave_check.csv

The best designs of all runs of the default settings of clonalopt were evaluated with the official code
as well, in MATLAB and in Octave. These are 2,175 designs from the file
`clonalopt/evaluation/results/runs_released.csv`: the best design of each of the 1,425 runs after
100,000 evaluations, and the best design at the end of the 750 runs with a larger budget. rwcop and the
official code find the same 1,889 designs feasible, and their objective values and mean violations agree
within 2.3e-13, relative to values above 1. The files `study_designs_matlab.csv` and
`study_designs_octave.csv` in `tools/output` hold, for each problem, the numbers of designs that rwcop
and the official code find feasible, the largest differences and, as `largest_excess`, the largest amount
by which a constraint of a feasible design exceeds its limit in the official code. The steps are those of
the check above, with the script `check_study_designs.py`:

    python tools/official_checks/check_study_designs.py write <runs_released.csv> study_points
    evaluate_points('<path of Software/CEC2020>', 'study_points', 'study_values')
    python tools/official_checks/check_study_designs.py compare <runs_released.csv> study_points study_values study_designs_octave.csv

Some runs of the study ended below the best known value that the suite lists. The file
`clonalopt/evaluation/results/lower_values.csv` holds the best design for each of these problems. The
official code was run at these designs in the same way, and the results are in
`lower_values_matlab.csv` and `lower_values_octave.csv` in `tools/output`.

The official code of RC24 searches for the extreme values of a gripping force that is complex for
some designs. MATLAB compares complex numbers by their real parts and Octave by their absolute
values. In Octave, `evaluate_points` therefore uses the function `fminbnd` of the folder
`tools/official_checks/octave`, which follows MATLAB.

The stored values of the first two checks and the check of the persistent data were made in MATLAB with
these three commands, after `addpath` as above. They need MATLAB:

    make_reference_values('<path of Software/CEC2020>', 'reference_values')
    make_random_check('<path of Software/CEC2020>', 'random_values', 10000)
    check_persistent_state('<path of Software/CEC2020>', 'persistent_state_check.csv')

The values at the random points are then compared in the command line. The script needs SciPy, which
reads the files of MATLAB:

    python tools/official_checks/compare_random_check.py random_values random_check.csv

## Tests

    python -m pytest

The tests of the 17 problems with official data tables are skipped, with the reason, when the
tables cannot be downloaded.

## License

MIT, see LICENSE. The official data tables are not part of rwcop and are not covered by this
license.

## Reference

Kumar, A., Wu, G., Ali, M. Z., Mallipeddi, R., Suganthan, P. N. and Das, S. (2020). A test-suite
of non-convex constrained optimization problems from the real-world and some baseline results.
Swarm and Evolutionary Computation, 56, 100693. https://doi.org/10.1016/j.swevo.2020.100693
