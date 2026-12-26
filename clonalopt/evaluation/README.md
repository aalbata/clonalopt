# Evaluation of clonalopt

This folder holds the study of the search method: its rules, the scripts, the record of every run and
the result tables. All methods are run through the same counter
(`rwcop.budget.CountedProblem`), which charges one evaluation for every design, computes its
objective and all its constraints together, stops exactly at the budget and keeps the best design
under the feasibility rules.

| Module | Purpose |
|---|---|
| `protocol.py` | Rules of the study: random streams, development problems, configurations, options of the other optimizers, budgets, scores and the rule that chooses settings |
| `methods.py` | clonalopt and the six other optimizers on the common counter |
| `study.py` | The experiments listed below |
| `runner.py` | Parallel execution; continues an interrupted experiment |
| `environments.py` | The runs of the default settings in changed numerical environments, and with `--record NAME` the same runs as they come out on your own computer |
| `competition.py` | The default settings against the published runs of the 2020 competition on the suite, which are downloaded from the organizers' repository |
| `diagnosis.py` | Local searches, repairs and a test of the step sizes at the best designs of the runs, and runs with scaled constraints, to find the causes of poor results |
| `acceptance.py` | Count of the new designs that differential evolution accepts with its two treatments of the constraints |
| `lower_values.py` | Feasible designs below the best known values that the suite lists |
| `timing.py` | Run times, one run at a time |
| `summarize.py` | The result tables, computed from the run records |
| `robustness.py` | The tests of the result tables with other statistical rules |
| `options.py` | The option `--workers`, which several scripts share |

## Repeating the study

From the folder `clonalopt`, with both packages and the packages of `requirements.txt` installed:

    python -m evaluation.study all --workers 12
    python -m evaluation.diagnosis --workers 12
    python -m evaluation.environments --workers 12
    python -m evaluation.acceptance --workers 12
    python -m evaluation.lower_values
    python -m evaluation.timing
    python -m evaluation.competition
    python -m evaluation.summarize
    python -m evaluation.robustness

`--workers` is the number of runs at the same time and should not exceed the number of processor cores.
Finished runs are kept, so an interrupted experiment continues where it stopped. Delete a file of
`results` to repeat its runs, also after a change of the code, which the scripts do not notice.
`python reproduce.py study` in the main folder does all steps with a new results folder and compares
the new records with the stored ones. The timing should run on mains power with no other program
active.

## Run records

One row per run. `f` is the objective and `v` the mean constraint violation of the best design under
the feasibility rules, by which feasible designs rank first, ordered by their objective, and infeasible
designs follow, ordered by their mean violation. `v = 0` marks a feasible design, and both values are
`inf` as long as no evaluation has given a usable result. The files and scripts call the default settings
`released`.

| File | Runs |
|---|---|
| `runs_released.csv` | default settings, 25 runs per problem with the evaluation budget of the suite |
| `runs_short.csv` | default settings in separate runs of 1,000 and 10,000 evaluations |
| `runs_comparison.csv` | the six other optimizers with their chosen options, 25 runs per problem of 100,000 evaluations |
| `runs_control.csv` | default settings without the step-size control, on the same random streams |
| `runs_settings.csv` | one setting changed at a time, 10,000 evaluations. With equal numbers of copies, the clone factor is 0.25, so that a generation again makes about 100 copies |
| `runs_populations.csv` | populations of 50 and 100, 100,000 evaluations |
| `runs_elements.csv` | the evolution strategy (method `es` of `methods.py`) with the parameter values of the default settings, on the same random streams. Like clonalopt, it does not start again when its steps have become very small |
| `runs_configurations.csv` | the 24 configurations examined for the default settings, 11 runs per problem of 10,000 evaluations. Run r starts from the same random numbers as run r in `runs_released.csv`. After 1,000 and 10,000 evaluations, the 11 runs of the chosen configuration are therefore equal to the first 11 runs there |
| `runs_candidates.csv` | the candidate options of the other optimizers on the 12 development problems, 11 runs of 10,000 evaluations. Candidates of `de` with `handling=mean` receive the mean violation as the only constraint, the others every constraint separately |
| `runs_environment_NAME.csv` | the runs of the default settings in a changed numerical environment, 10,000 evaluations. NAME is `numpy-kernels`, `blas-kernel` or `math-library` when the named part of the calculation was changed and `all-changed` when all three were (`environments.py` gives the details) |
| `runs_environment_older-packages.csv` | the same with the lowest versions that the packages allow (Python 3.10.11, NumPy 1.24.0) on the computer of the study, 10,000 evaluations |
| `runs_environment_linux.csv` | the same under Linux (Debian 13.8, Python 3.13.5, NumPy 2.5.2) on two identical emulated computers with an Intel Haswell processor, 10,000 evaluations |
| `runs_environment_other-computer.csv` | the runs of the default settings on another computer (Intel Core Ultra 7 155U, Python 3.12.10), 100,000 evaluations. Their counter did not record failed evaluations or the use of the evaluations, so these columns are missing |

| Column | Meaning |
|---|---|
| `label` | what was run: a setting, a configuration, or a method with its options |
| `problem`, `run` | number of the problem (1 for RC01 to 57 for RC57) and index of the run from 0 |
| `options` | the method with its options, written as in `label` of `runs_candidates.csv` (`runs_comparison.csv` and `acceptance.csv`) |
| `f_1000`, `v_1000`, `f_10000`, `v_10000`, `f_100000`, `v_100000` | best design after this number of evaluations |
| `f_end`, `v_end` | best design at the end of the run |
| `used`, `failed` | evaluations used, and evaluations without a finite objective or with a constraint value that is not finite |
| `generations`, `scale` | generations completed and step scale after the last one (clonalopt only) |
| `initial`, `clones`, `gradients`, `repair`, `newcomers` | evaluations used for the initial designs, the copies, the estimates of the constraint gradients, the repair steps and the random new designs (clonalopt only) |
| `design_100000`, `design_end` | variables of the best design, separated by spaces (`runs_released.csv` only) |
| `status` | `ok`, or the error that ended the run |

`local_search.csv` holds searches that start from the best design of a run of the default settings after
100,000 evaluations: this design (`f_before`, `v_before`, evaluated once more, so that the last digit can
differ from `runs_released.csv`), the better of it and the result of the search
(`f_after`, `v_after`), the `evaluations` of the search and the largest change of a variable as a
fraction of its range (`distance`). The column `search` names the search.

| `search` | Meaning |
|---|---|
| `slsqp` | gradient-based local search with the options chosen for the comparison, from every run |
| `slsqp-scaled` | the same with the objective and every constraint scaled down to a largest derivative of at most 1, from every run |
| `repair` | the repair of clonalopt with new gradients before every step, from every infeasible run |
| `repair-scaled` | the same with every constraint divided by the length of its gradient |
| `repair-keep` | `repair-scaled` with a step that also keeps the equality constraints that are met |
| `repair-bounds` | `repair-scaled` with a step that is computed within the bounds of the variables |
| `repair-limits` | `repair-scaled` with both changes |

Three columns describe the design at which the search starts. `gradient_ratio` is the length of the longest gradient of a
constraint on the unit box divided by that of the shortest, without constraints that have no gradient.
`dependent` is the number of equality constraints minus the rank of their gradients. For the rank, the gradients
on the unit box are divided by their lengths, constraints without a gradient are left out, and singular values
of at most 1e-8 of the largest one count as zero. `jumps` is the number
of variables for which a step of 1e-7 of the range changes the objective by more than 1e-3 max(1, |f|) and
by more than half of the change of a step of 1e-5.

`success_by_step.csv` holds a test of the step sizes at the same designs. For each of nine step sizes
(`step`, a fraction of the ranges of the variables), 100 copies of the design are changed and repaired as
in clonalopt, and `better` counts the copies that rank above the design. The success rule shortens the
steps when fewer than one fifth of the copies do so.

`scaled_constraints.csv` shows whether constraints of different sizes hinder clonalopt. On the 24
problems without equality constraints, every run of the default settings was repeated with the same
random numbers and 100,000 evaluations after each constraint had been divided by the length of its
gradient on the unit box at the best design of the original run after 100,000 evaluations. This leaves
the feasible designs unchanged. `f` and `v` are the objective and the mean violation of the original
constraints, and `scale` is the last step scale.

`acceptance.csv` compares two ways to pass the constraints to differential evolution (`handling`): every
constraint separately (`each`) and the mean violation as the only constraint (`mean`). Every run of the
best candidate with `each` was repeated with `mean`, so there are two rows per run. `new_designs` counts
the designs that a search evaluates after its initial population, without its first generation, because
SciPy does not show the population before it, and without an incomplete last generation. `accepted`
counts those of them that entered the population.

`lower_values.csv` holds one row per problem on which feasible runs of the default settings or of the other
optimizers ended below the best known value of the suite (`listed`) after 100,000 evaluations, by more than
1e-6 max(1, |listed|). `runs` counts these runs by method. The other columns describe the run with the lowest
objective and its best design. The official code confirmed these designs in MATLAB and in GNU Octave
(`lower_values_matlab.csv` and `lower_values_octave.csv` in `rwcop/tools/output`).

## Result tables

The tables are computed from the run records. Values that do not exist are left empty, for example the
mean objective of a problem without a feasible run. These columns occur in several tables:

| Column | Meaning |
|---|---|
| `method` | `clonalopt` with the default settings, `es` (evolution strategy with the repair of clonalopt), `de` (differential evolution of SciPy), `isres` (pymoo), `cmaes` (cma), `slsqp` (SLSQP of SciPy with repeated starts) or `random` |
| `problem`, `name`, `category` | number, name and group of the problem |
| `variables`, `inequality`, `equality` | number of variables and of constraints that the official code returns. `equality` is also 1 for RC31, whose two constraints are always zero |
| `development` | `True` for the 12 problems on which the settings and options were chosen |
| `budget` | evaluations after which the best designs are compared, or `suite` for the budget of the rules of the suite |
| `suite_budget` | `True` for the record at the end of a run. The 27 problems with a suite budget of 100,000 evaluations have two rows with this `budget` |
| `runs` | number of runs |
| `feasible_in_most_runs` | `True`, or the number of problems, when more than half of the runs hold a feasible design |
| `near_best_known` | `True`, or the number of problems, when the median run is feasible with a gap of at most 0.01 |
| `p`, `p_holm` | p-value of a test, and its value after Holm's correction |

The gap is (f - f*) / max(1, |f*|) with the best known value f* (column `reference` of `problems.csv`),
which is the listed value of the suite except for the six problems named in
`clonalopt/src/clonalopt/references.py`. The median run is the middle one of the runs ordered by the
feasibility rules.

Comparisons of methods and settings count feasible runs as equal when their objectives lie within
1e-6 max(1, |f|) of the lowest objective f of the compared runs. For paired runs, f is the lower
objective of the two runs of a pair. The margin is needed because six of the eight files with published
runs of the 2020 competition give seven or eight digits. The scores that choose the settings
(`selection.csv`, `draws.csv`) and the performance measure of the suite compare the objectives without
this margin.

All tests are two-sided. The rank-sum test uses the normal approximation with corrections for ties and
for continuity. The sign test is the exact binomial test and leaves out tied pairs. In the signed-rank
test, differences of equal size receive the mean of their ranks, zero differences are ranked but do not
enter the sum, and the distribution of the rank sum is computed exactly for the ranks obtained.

The tests over problems do not treat all problems as independent. `rwcop` computes RC35 and RC36 with one
model, and also RC37 to RC39, the three problems RC40, RC42 and RC43, RC45 to RC50, RC51 to RC54 and RC55 to
RC57. The problems of such a group differ in their data or objectives only, and a method tends to succeed or
fail on all of them. Each group therefore counts as one unit. The signed ranks of its problems are added, and
without a difference between the methods, their sum is equally likely to be positive or negative. The 57
problems form 42 units, the 45 problems not used to choose the settings form 34, and the 12 development
problems form 10.

Holm's procedure is applied over the problems of one method and budget for the tests of single problems,
and over all settings or optimizers and budgets of one experiment (`family`) for the tests over problems.
When `p_holm` is at most 0.05, `result` is `clonalopt better` or `method better` in `comparison.csv` and
`control better` or `control worse` in `control.csv`. Otherwise it is `no significant difference`.

### `problems.csv`

The default settings, one row per problem and budget.

| Column | Meaning |
|---|---|
| `feasible_runs`, `feasible_rate` | number and share of the runs with a feasible design |
| `near_runs` | runs with a feasible design and a gap of at most 0.01 |
| `success_runs` | runs with a feasible design and f - f* of at most 1e-8, the success rule of the suite article |
| `best_f`, `best_v`, `median_f`, `median_v`, `worst_f`, `worst_v` | objective and mean violation of the best, median and worst run |
| `mean_f`, `std_f` | mean and standard deviation (divisor n - 1) of the objective over the feasible runs |
| `mean_v` | mean of the mean violation over all runs |
| `best_gap`, `median_gap` | gap of the best and of the median run, when they are feasible |
| `violated_over_1`, `violated_0.01_to_1`, `violated_below_0.01` | number of constraints that the median run violates by more than 1, by 0.01 to 1 and by less than 0.01, after 100,000 evaluations and at the budget of the suite. An equality constraint counts with its absolute value when this is above 1e-4 |

### `totals.csv`

Counts of problems for every method, budget and group of problems.

| Column | Meaning |
|---|---|
| `group`, `name`, `problems` | short name, description and size of the group. RC31 belongs to the problems without equality constraints. `rounded variables` separates the 12 problems in which the official code rounds variables |
| `feasible_low`, `feasible_high`, `near_low`, `near_high` | limits of a 95 percent bootstrap interval for the two counts. The runs of every problem are drawn with replacement, and the limits are the 2.5 and 97.5 percent points of the resulting number of problems. Its distribution is calculated and not simulated |
| `feasible_rate`, `near_rate` | mean share of the runs that are feasible and that are near the best known value |

### `repeated_runs.csv`

The default settings, one row per problem: the best of ten runs of 10,000 evaluations against one run of
100,000 evaluations, which costs the same.

| Column | Meaning |
|---|---|
| `short_runs_better`, `long_run_better` | probability that the ten runs or the long run end with the better design. It is exact for ten runs drawn without replacement from the 24 stored runs with another index than the long run, and averaged over the 25 long runs. Objectives within the margin of a pair count as equal |
| `better` | the side with the larger probability, `short runs` or `long run`, or `equal` |
| `feasible_short_runs`, `near_short_runs` | probability that at least one of ten drawn runs is feasible or near the best known value |
| `feasible_long_run`, `near_long_run` | share of the long runs that are |

### `repeated_populations.csv`

The same short runs of the default settings against one run of 100,000 evaluations with more antibodies,
one row per number of antibodies of the long run (`antibodies`, 50 or 100) and problem. The other columns
are those of `repeated_runs.csv`.

### `comparison.csv`

clonalopt against each other optimizer, one row per problem and budget. Columns that begin with
`clonalopt_` belong to clonalopt and those that begin with `method_` to the other optimizer.

| Column | Meaning |
|---|---|
| `clonalopt_feasible_runs`, `method_feasible_runs` | runs with a feasible design |
| `clonalopt_near_runs`, `method_near_runs` | runs near the best known value |
| `clonalopt_near_best_known`, `method_near_best_known` | whether the median run is near the best known value |
| `clonalopt_median_f`, `clonalopt_median_v`, `method_median_f`, `method_median_v` | objective and mean violation of the median run |
| `share_won_by_clonalopt` | share of the 625 pairs of runs in which clonalopt has the better design, with a tie counted as one half |
| `p`, `p_holm`, `result` | rank-sum test of the two sets of runs |

### `ranks.csv`

| Column | Meaning |
|---|---|
| `mean_rank` | the runs of all methods on a problem are ranked together, and the ranks of the runs of a method are averaged over runs and problems. Lower is better |
| `competition_measure` | performance measure of the rules of the suite, from 0 (best) to 1. It combines the best, median and mean result of each method. The mean result is the mean objective with the mean violation over all runs. The rules leave two cases open: a result that is not finite counts as the worst, and equal results of all methods count as 0 |

### `competition.csv`

The default settings with the budgets of the suite against the published runs of the eight algorithms of
the 2020 competition. RC22, RC28 and RC30 are left out of the counts, the tests and `measure`, because
some algorithms were run on another version of these problems (`competition.py` gives the reasons).

| Column | Meaning |
|---|---|
| `algorithm`, `entry` | name of the algorithm and number of its entry in the competition. DEQL has no objective for 350 of its runs (RC24, RC27 and RC33 to RC44). They count as infeasible runs and as the worst result in the measure |
| `feasible_rate` | mean share of feasible runs |
| `published_measure` | performance measure published by the organizers |
| `recomputed_measure` | the same measure of the eight algorithms, computed here from their published runs on all 57 problems |
| `measure` | the measure with clonalopt included. The weights of the 54 problems are divided by their sum |
| `measure_all_problems` | the measure with clonalopt included, over all 57 problems |
| `clonalopt_better`, `no_significant_difference`, `clonalopt_worse` | numbers of problems by the result of the rank-sum test |

### `competition_problems.csv`

| Column | Meaning |
|---|---|
| `compared` | `False` for the three problems that are left out |
| `lowest_published` | lowest objective of the feasible published runs |
| `ALGORITHM_feasible_runs`, `ALGORITHM_median_gap` | feasible runs of 25, and gap of the median run when it is feasible. ALGORITHM is `clonalopt` or the name of a published algorithm |
| `ALGORITHM_runs_below` | feasible runs with an objective below the best known value f* by more than 1e-6 max(1, \|f*\|). On RC22, RC28 and RC30, published runs of this kind belong to another version of the problem |

### `control.csv`

The default settings with and without the step-size control, in 25 pairs of runs per problem and budget.

| Column | Meaning |
|---|---|
| `wins`, `ties`, `losses` | pairs in which the run with the control has the better design, an equal one or the worse one |
| `p`, `p_holm`, `result` | sign test |

### `variants.csv`

Changed settings against the default settings, one row per variant and budget.

| Column | Meaning |
|---|---|
| `variant`, `runs_file` | the changed setting, and the file with its runs |
| `score` | share of the pairs of runs won against the default settings plus half of the ties, averaged over the problems. 0.5 means no difference |
| `score_other_45` | the same over the 45 problems that were not used to choose the settings |
| `feasible, GROUP`, `score, GROUP` | problems feasible in most runs and score for the problems with 2 to 5, 6 to 10, 11 to 30 and 31 to 158 variables and for the power system problems |

### `overall.csv`

Signed-rank tests over the problems. Related problems count as one unit, as described above.

| Column | Meaning |
|---|---|
| `family`, `comparison`, `problems`, `units` | the experiment, what is compared with what, and the numbers of problems and of units |
| `effect` | for changed settings and the step-size control, the value of a problem is the number of pairs won minus the number lost, and `effect` is the `score` of `variants.csv`. For the other optimizers, the value is the difference of the rank sums of the 25 runs, and `effect` is the mean rank of the optimizer minus that of clonalopt, so clonalopt is better above 0 |
| `p`, `p_holm` | p-value and its value after Holm's correction over the tests of the experiment |
| `p_separate`, `p_holm_separate` | the same with every problem as its own unit |
| `same_sign_within`, `same_sign_between` | shares of the pairs of problems of one unit, and of different units, whose values have the same sign. Problems with the value zero are left out |

### `robustness.csv`

The tests of `comparison.csv`, `control.csv` and `overall.csv` computed once more with other rules: without
the margin for equal objectives, with every problem as its own unit, with the normal approximation of the
signed-rank test, in which the ranks of zero differences are divided between the two signs, and with Holm's
correction for each budget separately. The tests of the step-size control over all problems are corrected over
the three budgets with both sets of rules. One row per test.

| Column | Meaning |
|---|---|
| `table`, `test`, `budget`, `problem` | `comparison`, `control` or `overall`, the file with the test, the method or setting that is tested, and the budget and problem. `all` stands for a test over all problems |
| `p_holm`, `result` | corrected p-value and result with the rules of the study. The result of a test over all problems is `significant` or `not significant` |
| `p_holm_other`, `result_other` | the same with the other rules |

### `selection.csv`

All candidates for the settings of clonalopt and the options of the other optimizers. The candidate of a
method with the lowest `score_10000` is chosen, among equal ones the one with the lowest `score_1000`, and
then the first label in alphabetical order. The five configurations of clonalopt without the step-size
control take no part.

| Column | Meaning |
|---|---|
| `candidate` | the settings or options |
| `score_10000`, `score_1000` | mean rank of the runs of the candidate among the runs of all candidates of its method after 10,000 and 1,000 evaluations, averaged over the 12 development problems. Lower is better |
| `development_problems_feasible_in_most_runs` | number of the 12 problems after 10,000 evaluations |
| `chosen` | `True` for the chosen candidate |

### `draws.csv`

The choice of the settings of clonalopt repeated for 10,000 random draws of the 12 development problems,
one row per configuration that was chosen.

| Column | Meaning |
|---|---|
| `chosen`, `released` | the configuration, and whether it is the one of the default settings |
| `draws`, `share_of_draws` | number and share of the draws that choose it |
| `score_on_all_problems` | its mean rank as in `selection.csv`, over all 57 problems |
| `mean_feasible_of_other_45`, `mean_feasible_of_other_45_released` | number of the 45 problems that were not drawn on which this configuration, and the default settings, are feasible in most runs, averaged over these draws |
| `mean_score_above_best_of_other_45` | mean rank of this configuration minus the lowest mean rank of all configurations on the 45 problems, averaged over these draws |

### `environments.csv`

Runs in changed numerical environments against `runs_released.csv`.

| Column | Meaning |
|---|---|
| `environment` | NAME of the file of runs |
| `runs_compared` | runs that enter the next five columns. The counter used for the runs of `other-computer` treated failed evaluations differently. They are not compared when `runs_released.csv` reports a failed evaluation |
| `identical` | runs whose objective and violation are equal in all digits |
| `same_feasibility`, `both_feasible` | runs that agree on whether the design is feasible, and runs with a feasible design in both environments |
| `objective_within_1e-6`, `objective_within_0.01` | runs feasible in both environments whose objectives differ by at most this share of max(1, \|f\|), with f from `runs_released.csv` |
| `feasible_in_most_runs`, `near_best_known` | numbers of problems in the changed environment, over all runs |
| `feasible_in_most_runs_released`, `near_best_known_released` | numbers of problems in `runs_released.csv` |
| `problems_with_another_majority` | problems that are feasible in most runs in only one of the two environments |
| `RC06_feasible_runs` | feasible runs of RC06 in the changed environment |

### `effort.csv`

What the evaluations of the default settings were used for, one row per problem and budget (1,000 and
10,000 from `runs_short.csv`, the budget of the suite from `runs_released.csv`).

| Column | Meaning |
|---|---|
| `median_generations`, `median_scale` | medians of the completed generations and of the last step scale |
| `initial_share`, `clones_share`, `gradients_share`, `repair_share`, `newcomers_share` | mean shares of the evaluations used for the initial designs, the copies, the gradient estimates, the repair steps and the random new designs. They add up to 1 |
| `failed_share` | mean share of evaluations without finite values, which are contained in the other shares |

### `local_search_summary.csv`

Effect of the searches from the best designs after 100,000 evaluations, one row per `search` and problem.

| Column | Meaning |
|---|---|
| `runs` | searches, which are the infeasible runs for the five repairs |
| `infeasible_before`, `infeasible_after` | runs without a feasible design before and after the search |
| `median_v_of_infeasible_before` | median of the mean violation of the runs that were infeasible before it |
| `near_before`, `near_after` | runs near the best known value |
| `feasible_runs_improved_by_more_than_0.01` | feasible runs whose objective fell by more than 0.01 max(1, \|f*\|) |
| `median_evaluations`, `median_distance`, `median_gradient_ratio` | medians of the evaluations of the search, of `distance` and of `gradient_ratio` |
| `runs_with_dependent_equalities`, `runs_with_jumps` | searches from designs with `dependent` or `jumps` above zero |

### `success_by_step_summary.csv`

Share of better copies by step size, one row per problem and `step`: the number of `runs` and
`better_share`, the mean over the runs of `better` divided by the 100 copies.

### `scaled_constraints_summary.csv`

The runs with scaled constraints (`after`) against the runs of the default settings with the same random
numbers (`before`), one row per problem without equality constraints. The last row, `all`, counts the runs
of all these problems.

| Column | Meaning |
|---|---|
| `feasible_before`, `feasible_after`, `near_before`, `near_after` | feasible runs and runs near the best known value |
| `median_gap_before`, `median_gap_after` | relative gap of the median run |
| `wins`, `ties`, `losses` | pairs of runs in which the run with scaled constraints was better, equally good or worse |
| `p`, `p_holm` | two-sided sign test and its value after Holm's correction over the problems. In the row `all`, `p` belongs to the signed-rank test over the problems |

### `timing.csv`, `timing_complexity.csv` and `timing_simulation.csv`

Run times in seconds, one run at a time.

| Column | Meaning |
|---|---|
| `dimension`, `constraints`, `evaluations` | number of variables, of all constraints and of evaluations per run |
| `median_seconds`, `smallest_seconds`, `largest_seconds` | run time over the `runs` |
| `median_problem_seconds` | median of the time spent in the problem functions |
| `problem_seconds`, `seconds` | the same two times of one run of 100,000 evaluations (`timing_complexity.csv`) |
| `steps`, `milliseconds_per_evaluation` | time steps of one simulation of the vehicle suspension, and the time that one simulation takes (`timing_simulation.csv`) |

`machine.json` describes the processor, memory, operating system and software versions of the study.
