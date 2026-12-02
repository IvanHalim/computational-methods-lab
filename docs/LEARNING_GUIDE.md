# Learning guide

## Start with a question

Open `book/index.html` to browse the executed reading edition. To change and run
experiments, follow the root README and open `notebooks/00_start_here.ipynb` in
JupyterLab. Each notebook is independent: it imports the installed package,
creates its own data, and requires no hidden state from another chapter.

At each code cell, predict what will happen before running it. Inspect the
intermediate arrays, not just the final chart. When an assertion fails after
an intentional experiment, identify which assumption or tolerance changed.

## Paths through the curriculum

| Interest | Sequence | Destination |
|---|---|---|
| Numerical computing | 01 → 02 → 03 → 05 → 16 | Fit a physical parameter through a numerical model |
| Statistical reasoning | 04 → 07 → 08 → 11 → 19 | Relate inference and simulation to uncertainty |
| Machine learning | 01 → 04 → 09 → 10 → 14 → 18 | Build and evaluate an explanation for predictive failures |
| Optimization and decisions | 05 → 06 → 07 → 13 → 17 → 20 | Compare exact decisions, heuristics, and learned policies |
| Signals and dynamics | 02 → 03 → 12 → 15 | Recover hidden state from noisy observations |

For broad coverage, read 01–14 in order before choosing the case studies.
Prerequisites include basic Python functions, array indexing, matrix notation,
and elementary probability/calculus. The notebooks introduce the relevant
formulas but do not substitute for complete mathematics courses.

## How a chapter is built

1. A concrete question motivates the method.
2. A mathematical identity or recurrence explains its mechanism.
3. Small code cells expose intermediate computations.
4. The reusable implementation is exercised and checked.
5. A plot makes a behavior or tradeoff visible.
6. Assumptions, limitations, and exercises bound the conclusion.

Some chapters implement the entire method in the package; others combine custom
code with library primitives or reference estimators. Consult COVERAGE.md for
the distinction. To inspect a function from a notebook:

```python
import inspect
from cml.linalg import gaussian_elimination
print(inspect.getsource(gaussian_elimination))
```

## Exercises and extensions

The exercises are optional learning prompts, not unfinished implementation tasks.
They intentionally have no automatic grader or separate solution notebook.
Use the checks and reference examples to evaluate your extensions. Interesting
next projects include preconditioned sparse solvers, adaptive ODE integration,
multivariate mixture models, or alternative exploration strategies.

For a deeper portfolio project, use this repository as the mathematical
foundation and let specialized repositories investigate larger systems or
domain-specific decisions. The integrated cases here remain small and legible.
