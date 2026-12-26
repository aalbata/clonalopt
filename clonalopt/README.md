# clonalopt

clonalopt searches for designs of constrained engineering problems with a clonal selection
algorithm and shows the results in your web browser. You can choose one of 57 real-world problems
of the CEC 2020 constrained optimization suite, type your own problem as formulas, or connect a
problem written as a Python function. Everything runs on your own computer, and nothing is uploaded.

The [user guide](docs/user_guide.md) covers a first run, both ways of defining your own problem, the
Python interface, the meaning of every result and downloaded column, and troubleshooting.

## Installation

clonalopt needs Python 3.10 or newer, NumPy 1.24 or newer, threadpoolctl 3.5 or newer and the package
`rwcop`, which holds the 57 problems and is part of this repository. From the folder that contains
both packages:

    pip install ./rwcop ./clonalopt
    python -m clonalopt

The page opens at http://127.0.0.1:8765/. `python -m clonalopt --no-browser` starts the server
without opening the browser, `--port` chooses another port, and `--problems FILE` adds problems from
a Python file. The user guide shows every step, from the installation of Python to a separate
environment for the packages.

## Three ways to define a problem

**Built-in problems.** The 57 problems come from chemical processes, process synthesis, mechanical
design, power systems, power electronics and livestock feed formulation. The page lists each problem
with its size, its best known value and notes on differences between the official code and its
documentation. The data tables of 17 problems are downloaded once, when one of these problems is
first run ([rwcop/README.md](../rwcop/README.md)).

**Formulas.** Under "Your own problem", enter the variables with their bounds, the objective to
minimize and one constraint per row, for example

    variables:    A1 and A2, each from 0 to 1
    objective:    (2*sqrt(2)*A1 + A2) * 100
    constraints:  (sqrt(2)*A1 + A2) / (sqrt(2)*A1^2 + 2*A1*A2) * 2 <= 2
                  A2 / (sqrt(2)*A1^2 + 2*A1*A2) * 2 <= 2
                  1 / (sqrt(2)*A2 + A1) * 2 <= 2

Only the operations and functions listed in the user guide are accepted. A formula is never run as
Python code.

**Python function.** When a design is evaluated by code, such as a simulation, write a function that
returns the objective and the constraint values, and start the page with
`python -m clonalopt --problems my_problem.py`:

```python
from clonalopt import FunctionProblem

def beam(x):
    width, height = x
    stress = 6000.0 / (width * height**2)
    return width * height, [stress - 100.0]     # objective, inequality values (met when <= 0)

variables = [("width", 1, 10, "cm"), ("height", 1, 20, "cm")]
PROBLEMS = [FunctionProblem("Beam", variables, beam)]
```

| Example | Content |
|---|---|
| `examples/python_problem.py` | the pattern above with an additional output |
| `examples/suspension.py` | a vehicle suspension whose objective comes from a simulation in the time domain. The example shows how much of the run time the simulation needs and how much the search needs |
| `src/clonalopt/rc_ladder.py` | the worked example "RC ladder identification" of the page, which recovers two resistors and two capacitors from simulated measurements with 1 percent noise |

Each of the first two files names the command that starts it from the main folder of the repository.

## Use from Python

```python
import rwcop
from clonalopt import Settings, optimize

problem = rwcop.get_problem("RC19")          # welded beam design
result = optimize(problem, budget=10_000, settings=Settings(), seed=1)
print(result.status, result.f, result.x)
```

`result.status` is `feasible` when the best design meets every constraint, `infeasible` when no
evaluated design does, and `failed` when no evaluation gave a finite objective and finite constraint
values.

## The search method

The method is the clonal selection algorithm CLONALG of de Castro and Von Zuben (2002) with published
additions for constrained design problems.

- Designs are real numbers within their bounds and are changed by Gaussian steps.
- Designs are ranked by the feasibility rules of Deb (2000). A design that meets every constraint
  ranks above one that does not. A design whose objective or constraint values are not finite ranks
  below all others and is never reported as feasible.
- Better designs receive more copies and smaller steps, and the lowest-ranked designs are replaced
  by random ones.
- All steps share one scale. It grows when more than one fifth of the copies are better than the design
  that was copied, and it shrinks when fewer are. This is the one-fifth success rule of evolution
  strategies (Hansen, Arnold and Auger, 2015), as Wang, Deshpande and Dadi (2017) used it in a clonal
  selection algorithm.
- When the problem has constraints, copies of the best design that violate a constraint are repaired
  with Newton steps along constraint gradients estimated at the best design. This is the gradient-based
  repair of Chootinan and Chen (2006) with the step described by Molina-Perez et al. (2024).

Every evaluated design counts toward the budget, and a run ends exactly at its budget. This includes
every repair step and the D + 1 designs of a gradient estimate, where D is the number of variables.
`Result.evaluations_by_purpose` reports what the evaluations were used for. The docstring of
`src/clonalopt/algorithm.py` describes every step and its source.

| Setting | Meaning | Default |
|---|---|---|
| Antibodies N | number of candidate designs kept | 20 |
| Clone factor beta | the design of rank r (r = 1 for the best) receives round(beta N / r) copies per generation, the best design at least one | 1.39 |
| Decay rho | step size s exp(-rho a), but at most 1, as a fraction of the range of each variable, for the step scale s and the affinity a, which is 1 for the best and 0 for the worst of the N designs | 1 |
| Newcomer share d/N | share of the N designs that random ones replace in each generation, beginning with the lowest-ranked | 0.1 |
| Target success share | the step scale s grows above this share of improved copies and shrinks below it | 0.2 |
| Step factor c | factor by which the step scale grows or shrinks | 1.3 |
| Repair steps K | largest number of repair steps for a copy of the best design (0 = off) | 6 |

The defaults were chosen on 12 of the 57 problems by the rule in `evaluation/protocol.py`.
[evaluation/README.md](evaluation/README.md) describes the study, its files and how to repeat it.

## Tests

    python -m pytest

The tests of the study need SciPy, pymoo and cma, which `requirements.txt` of the repository
installs, and the tests that show the page need Microsoft Edge or Google Chrome. They are skipped
when these are missing.

## License

MIT, see LICENSE.

## References

Chootinan, P. and Chen, A. (2006). Constraint handling in genetic algorithms using a gradient-based
repair method. Computers & Operations Research, 33(8), 2263-2281.
https://doi.org/10.1016/j.cor.2005.02.002

de Castro, L. N. and Von Zuben, F. J. (2002). Learning and optimization using the clonal
selection principle. IEEE Transactions on Evolutionary Computation, 6(3), 239-251.
https://doi.org/10.1109/TEVC.2002.1011539

Deb, K. (2000). An efficient constraint handling method for genetic algorithms. Computer Methods in
Applied Mechanics and Engineering, 186(2-4), 311-338. https://doi.org/10.1016/S0045-7825(99)00389-8

Hansen, N., Arnold, D. V. and Auger, A. (2015). Evolution strategies. In Springer Handbook of
Computational Intelligence, 871-898. https://doi.org/10.1007/978-3-662-43505-2_44

Wang, X., Deshpande, A. S. and Dadi, G. B. (2017). Application of parameters-free adaptive clonal
selection in optimization of construction site utilization planning. Journal of Construction
Engineering and Project Management, 7(2), 1-10. https://doi.org/10.6106/JCEPM.2017.7.2.001

Molina-Perez, D., Portilla-Flores, E. A., Mezura-Montes, E., Vega-Alvarado, E. and Calva-Yanez,
M. B. (2024). Efficiently handling constraints in mixed-integer nonlinear programming problems
using gradient-based repair differential evolution. PeerJ Computer Science, 10, e2095.
https://doi.org/10.7717/peerj-cs.2095
