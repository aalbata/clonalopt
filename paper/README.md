# Figures, tables and numbers of the paper

The scripts in `scripts/` compute the figures and the tables of results of the paper and its supplement,
and most of the numbers quoted in the text, from the code and the result files of this repository. Their
outputs are stored here.

| File | Produced by | Content |
|---|---|---|
| `figures/architecture.pdf`, `.png` | `scripts/figures.py` | Components of clonalopt |
| `figures/flowchart.pdf`, `.png` | `scripts/figures.py` | Steps of the search method |
| `figures/rc_ladder.pdf`, `.png`, `figures/rc_example.json` | `scripts/figures.py` | Circuit example with simulated measurements, one run of 10,000 evaluations with seed 1 |
| `figures/comparison.pdf`, `.png` | `scripts/figures.py` | Feasible runs of clonalopt and six other optimizers on every problem |
| `figures/cost.pdf`, `.png` | `scripts/figures.py` | Run time and use of the evaluations against the number of variables |
| `figures/interface.png`, `figures/interface_run.json` | `../clonalopt/tools/screenshot.py` | The page after five runs on the welded beam design problem RC19, and the record of these runs |
| `tables/*.tex` | `scripts/make_tables.py` | Tables of the paper and its supplement |
| `numbers.csv` | `scripts/make_tables.py` | Numbers of the text: `name`, `value` and `source`, the file from which it is computed. A few counts that can be read from the tables or that describe test runs are not included |

Values are rounded to the printed digits. The rounding can go either way when a value lies exactly halfway
between two of them, because the values are computed in binary arithmetic. The names in `numbers.csv` end
with the budget (`_1k`, `_10k`, `_100k`, `_suite`) and, where it applies, with the group of problems. Names
that need an explanation are:

| Name | Meaning |
|---|---|
| `strict_near_*`, `*_strict_near_*` | problems near the best known value when the margin is 0.01 \|f*\| for all problems, also when \|f*\| is below 1, for the default settings and for the other optimizers |
| `success_problems_*` | problems with success (f - f* of at most 1e-8) in more than half of the runs |
| `*_continuous`, `*_rounded`, `*_equality`, `*_no_equality` | groups of problems without and with rounded variables, and with and without equality constraints |
| `*_up_to_30` | problems with up to 30 variables |
| `*never_feasible_*`, `*smallest_gap_*` | from `comparison.csv`: number of problems without a feasible run, and number of problems on which the method has the smallest relative gap of the median run as printed in the table |
| `smallest_default_ratio`, `largest_default_ratio` | from `selection.csv`: range over the methods of the score of the library defaults divided by the score of the chosen options |
| `*_rank_p_*`, `*_rank_p_separate_*` | from `overall.csv`: corrected p-value of the test of an optimizer against clonalopt over all problems, with the problems of a shared model as one unit and with every problem as its own unit |
| `units_*`, `same_sign_*` | from `overall.csv`: numbers of units among all problems, the 45 problems not used to choose the settings and the 12 development problems, and percent of the pairs of problems of one unit (`within`) and of different units (`between`) whose differences have the same sign, averaged over the tests of the other optimizers |
| `overall_significant`, `overall_significant_separate` | from `overall.csv`: number of significant tests over all problems, with the problems of a shared model as one unit and with every problem as its own unit |
| `evolution_strategy_elements_*` | from `variants.csv`: the evolution strategy with the parameter values of the default settings (`runs_elements.csv`) against clonalopt |
| `next_candidates`, `next_scores`, `best_score_without_repair` | from `selection.csv`: the repair steps and scores of the two candidates after the chosen one, and the lowest score without the repair |
| `draws_repair_*`, `draws_with_other_settings` | from `draws.csv`: percent of the draws that choose this number of repair steps, with the mean numbers of the other 45 problems feasible in most runs for this configuration and for the released settings, and the number of draws that choose another setting |
| `*_identical`, `*_same_feasibility` | percent of the compared runs of a changed numerical environment |
| `*_objective` | percent of the pairs with two feasible designs whose objectives agree within 0.01 |
| `lowest_feasible_other_environment`, `highest_feasible_other_environment` | smallest and largest number of problems feasible in most runs after 10,000 evaluations over the changed environments |
| `changed_majorities`, `lowest_*_other_environment`, `highest_*_other_environment` | from `environments.csv`: the problems on which the majority of the runs changed, and the range of a count over the changed environments |
| `lowest_optimizer_seconds`, `highest_optimizer_seconds` | from `timing.csv`: range of the median run times of clonalopt and the other optimizers without random search |
| `tuning_evaluations`, `*_tuning_evaluations` | millions of evaluations spent on the choice of the settings |
| `*_candidates`, `*_chosen` | number of candidate options of a method, and the chosen ones in words |
| `*_listed`, `*_optimum`, `*_listed_gap` | best known value listed with the suite, optimum of the present official code, and by how many percent the optimum lies above the listed value, rounded down |
| `rc24_lowest` | lowest objective of RC24 over the feasible designs of all runs in `runs_*.csv`, of `local_search.csv` and of the published runs, rounded down |
| `rc44_close_last_turbine` | from `runs_released.csv`: runs whose design for RC44 after 100,000 evaluations is feasible, although its last turbine is closer to another one than the 200 m that the constraints ask for |
| `rc45_lowest`, `rc45_lowest_with_89` | objective of the design for RC45 in `lower_values.csv`, with the harmonic orders of the official code and with the order 89 in addition |
| `rc30_rounding_share` | percent of 100,000 random designs of RC30 whose seventh constraint, a difference of two equal terms, is computed as positive |
| `largest_gradients_*`, `largest_repair_*` | mean shares of the evaluations, in percent, that the default settings used for gradient estimates and for repair steps on the problem with the most variables (`largest_problem`) |
| `acceptance_*` | from `acceptance.csv`: the development problems on which differential evolution accepts fewer than one in 10,000 new designs when it receives every constraint separately, the numbers of accepted and of all new designs on them, and the smallest and largest percentage of a problem that are accepted with the mean violation |
| `repeated_*` | from `repeated_runs.csv`: `repeated_short_*`, `repeated_equal_*` and `repeated_long_*` count the problems of a group by the column `better`, and the others are mean probabilities over these problems in percent. Names that end with `_50_antibodies` or `_100_antibodies` count the same for long runs with this number of antibodies, from `repeated_populations.csv` |
| `*_clonalopt_better_*`, `*_equal_*`, `*_method_better_*` | from `comparison.csv`: number of problems on which clonalopt was significantly better than another optimizer, not different and worse, over all problems and, with `_no_equality` and `_equality`, without and with equality constraints |
| `new_runs_smallest_chance` | smallest probability in percent, over the problems in `repair_partly_problems`, that at least one run is feasible when the budget of the suite is divided into runs of 100,000 evaluations, rounded down |
| `longer_runs_feasible` | smallest and largest number of feasible runs with the budget of the suite over the same problems |
| `gradient_ratio_*`, `dependent_*`, `jumps_*` | from `local_search_summary.csv`: the median gradient ratio of a problem, and its numbers of designs with dependent equality constraints and next to a jump |
| `searched_*`, `repair_*`, `success_*` | from `local_search.csv`, `local_search_summary.csv` and `success_by_step_summary.csv`: results of the searches and of the test of the step sizes that start from the best designs after 100,000 evaluations |
| `searched_gained_*` | the problems that only the local search brought near the best known value: the searches that did so (`runs`), their median distance in percent of the range (`distance`), and the number of these problems that repeated local searches from random designs bring near this value (`from_random`, from `comparison.csv`) |
| `repair_solved_*`, `repair_partly_*` | the problems on which the changed repair step (`repair-limits`) leads to a feasible design from more than half of the infeasible runs, and those on which it does so from some of them. The endings `own`, `scaled`, `keep`, `bounds` and `limits` name the repair steps, `starts` counts the infeasible runs |
| `scaled_constraints_*` | from `scaled_constraints_summary.csv`: the runs with scaled constraints against the runs of the default settings, over the problems without equality constraints and on RC18 and RC25 |
| `other_rules_*`, `*_other_rules_p_*` | from `robustness.csv`: numbers of tests of single problems, over all problems and of the other optimizers over all problems, how many of them have another result with the other statistical rules, and the corrected p-values of these tests of the optimizers with the other rules |
| `feasible_later`, `feasible_later_problems` | from `problems.csv`: the problems that are feasible in most runs after 100,000 evaluations but not after 10,000 |
| `study_designs*` | from `study_designs_matlab.csv` and `study_designs_octave.csv` in `rwcop/tools/output`: designs evaluated with the official code, those that rwcop and the official code find feasible, and the largest relative difference of an objective or a mean violation in either program |
| `competition_*_all_problems` | from `competition.csv`: performance measure and place of an algorithm when all 57 problems count |
| `competition_below`, `competition_*_below_*` | from `competition_problems.csv`: the compared problems on which published runs ended below the best known value, the number of such runs of an algorithm, and by how much the lowest of them lies below it (`_by`) |
| `lower_*`, `*_near_lower_*`, `*_near_lost_*` | from `lower_values.csv`: the problems on which this study found feasible designs below the listed best known value, the number of problems near the best known value when these lower values are the references, and the problems that then no longer count |
| `ladder_held_out`, `ladder_held_out_points` | error of the fitted circuit at the held-out frequencies in percent, and the number of these frequencies |

Run the scripts from this folder after `python -m evaluation.summarize` and
`python -m evaluation.robustness` in the folder `clonalopt`:

    python scripts/figures.py
    python scripts/make_tables.py

`python reproduce.py` in the main folder runs these four programs and compares the outputs with the
stored copies. `figures.py` repeats one run, the circuit example of 10,000
evaluations. On another computer, this run can end with other last digits, and then its figure,
`rc_example.json` and the quoted number `ladder_held_out` can differ.
