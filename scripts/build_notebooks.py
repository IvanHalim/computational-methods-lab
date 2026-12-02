"""Regenerate the teaching notebook sources (clears saved outputs).

Run from any directory. Content lives here to keep the sequence reviewable in
plain text; notebooks are first-class deliverables and do not require this script.
"""

from pathlib import Path
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
NOTEBOOKS.mkdir(exist_ok=True)
CATALOG = []

SETUP = """
import numpy as np
import matplotlib.pyplot as plt
from numpy.testing import assert_allclose
import cml

rng = np.random.default_rng(42)
np.set_printoptions(precision=5, suppress=True)
plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True,
                     "grid.alpha": 0.2, "font.size": 11})
print("Computational Methods Lab", cml.__version__)
"""


def clean(text):
    return textwrap.dedent(text).strip()


def chapter(number, slug, title, introduction, steps, limitations, exercises, module=None):
    filename = f"{number:02d}_{slug}.ipynb"
    cells = [
        nbf.v4.new_markdown_cell(f"# {number:02d} · {title}\n\n" + clean(introduction)),
        nbf.v4.new_markdown_cell(
            "**How to use this notebook:** run from top to bottom in a fresh kernel. "
            "Predict the result before running a cell. Assertions verify selected numerical properties; "
            "plots alone are not evidence of correctness.\n\n"
            'Install from the project root with `python -m pip install -e ".[learn,dev]"`. '
            "All data used here are generated locally or bundled with scikit-learn."
        ),
        nbf.v4.new_code_cell(clean(SETUP)),
    ]
    for heading, explanation, code in steps:
        cells.append(nbf.v4.new_markdown_cell(f"## {heading}\n\n" + clean(explanation)))
        if code:
            cells.append(nbf.v4.new_code_cell(clean(code)))
    cells.extend(
        [
            nbf.v4.new_markdown_cell("## Assumptions and limits\n\n" + clean(limitations)),
            nbf.v4.new_markdown_cell("## Exercises\n\n" + clean(exercises)),
        ]
    )
    if module:
        cells.append(
            nbf.v4.new_markdown_cell(
                f"**Continue in the source:** [`cml/{module}.py`](../src/cml/{module}.py). "
                "See [coverage](../docs/COVERAGE.md), [API guide](../docs/API_GUIDE.md), and "
                "[references](../docs/REFERENCES.md) for implementation depth and further reading."
            )
        )
    notebook = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Computational Methods Lab",
                "language": "python",
                "name": "cml",
            },
            "language_info": {"name": "python", "version": "3.12"},
            "cml": {"number": number, "title": title},
        },
    )
    # Stable IDs make regenerations diffable.
    for i, cell in enumerate(notebook.cells):
        cell.id = f"cml-{number:02d}-{i:03d}"
    nbf.write(notebook, NOTEBOOKS / filename)
    CATALOG.append((filename, title))


chapter(
    0,
    "start_here",
    "Build, inspect, experiment, verify",
    r"""
This is a computational learning lab: fourteen connected subject areas and six
case studies. The goal is to learn how to choose a method, understand its
mechanism, and decide whether its answer deserves trust.

Prerequisites: basic Python, arrays, high-school algebra, and a willingness to
work through the explanations. Calculus and probability ideas are introduced
where needed, but their full theory is outside a single repository.

**Learning outcomes:** run an experiment, distinguish approximation from error,
locate a package implementation, and change a meaningful assumption.
""",
    [
        (
            "1. A question with a known answer",
            r"""
We want the positive solution of $x^2=2$. A bracket contains a root when a
continuous function changes sign across it. Bisecting the bracket halves the
remaining uncertainty on each step. This is a better first check than trusting
an unexplained decimal printed by a solver.
""",
            """
from cml.calculus import bisection
root = bisection(lambda x: x*x - 2, 0, 2)
print("Root:", root, "absolute error:", abs(root-np.sqrt(2)))
assert abs(root-np.sqrt(2)) < 1e-9
""",
        ),
        (
            "2. Follow a computation into the package",
            """
The notebook teaches the idea; the package provides the reusable version.
Inspect its source, then compare the stopping criterion with the explanation.
No implementation is hidden behind a remote service.
""",
            """
import inspect
print(inspect.getsource(bisection))
""",
        ),
        (
            "3. Run a cross-topic experiment",
            """
A noisy position measurement can be improved by combining it with a motion
model. The tracking case joins matrix algebra, probability, simulation, and
state estimation. Here the ground truth is known because we simulate it.
""",
            """
from cml.experiments import tracking
result = tracking(seed=42)
plt.scatter(result["time"], result["observations"], s=12, alpha=.4, label="Measurements")
plt.plot(result["time"], result["truth"], label="Truth")
plt.plot(result["time"], result["estimate"], label="Kalman estimate")
plt.xlabel("Time"); plt.ylabel("Position"); plt.legend(); plt.show()
print("RMSE:", result["raw_rmse"], "→", result["filtered_rmse"])
assert result["filtered_rmse"] < result["raw_rmse"]
""",
        ),
        (
            "4. Choose a learning path",
            """
- **Numerical computing:** 01 → 02 → 03 → 05 → 16.
- **Statistics and inference:** 04 → 07 → 08 → 11 → 19.
- **Machine learning:** 01 → 04 → 09 → 10 → 14 → 18.
- **Decisions:** 05 → 06 → 07 → 13 → 17 → 20.
- **Signals and dynamics:** 02 → 03 → 12 → 15.

For a linear reading order, proceed through 01–14, then choose case studies.
The tests and execution report are part of the learning material: examine what
they check and what they cannot establish.
""",
            None,
        ),
    ],
    "A successful example validates only the conditions it exercises. Generalization, convergence, and causal conclusions require additional assumptions.",
    "1. Change the root bracket to one without a sign change. Explain the error.\n2. Change the tracking seed. Does improvement persist?\n3. Find a method whose assumptions you can deliberately violate.",
)

chapter(
    1,
    "numerical_foundations",
    "Numerical foundations",
    r"""
Computers represent a finite subset of real numbers. Rounding, cancellation,
and sensitivity of a problem can matter more than the apparent simplicity of
its formula. We distinguish **conditioning** (sensitivity of the problem) from
**stability** (how the algorithm propagates error).

You will compare equivalent formulas, derive a finite-difference check, and
measure how perturbations change a linear-system solution.
""",
    [
        (
            "1. Finite precision and accumulation",
            r"""
Machine epsilon describes the spacing near one. Adding a number much smaller
than that spacing can lose it. Kahan summation tracks a correction for rounding
at each addition; it improves many sums but is not an exact-arithmetic system.
""",
            """
import math
from cml.numerics import kahan_sum, quadratic_roots, finite_gradient
values = [1.0] + [1e-16]*10000
print("epsilon:", np.finfo(float).eps)
print("Naive:", sum(values), "compensated:", kahan_sum(values), "fsum:", math.fsum(values))
assert kahan_sum(values) == math.fsum(values)
""",
        ),
        (
            "2. Avoid subtracting nearly equal quantities",
            r"""
The usual quadratic formula subtracts similar numbers when $b^2\gg4ac$.
Compute $q=-\tfrac12(b+\operatorname{sign}(b)\sqrt{b^2-4ac})$, then obtain
the roots as $q/a$ and $c/q$. The product-of-roots identity recovers the small
root without the problematic subtraction.
""",
            """
a, b, c = 1., 1e8, 1.
naive = (-b + np.sqrt(b*b-4*a*c))/(2*a)
stable = quadratic_roots(a,b,c)
print("Naive small root:", naive, "stable roots:", stable)
assert_allclose(stable.prod(), c/a, rtol=1e-14)
""",
        ),
        (
            "3. Derive a numerical gradient check",
            r"""
Taylor expansions at $x+h$ and $x-h$ cancel even terms, giving
$f'(x)\approx[f(x+h)-f(x-h)]/(2h)$ with truncation error $O(h^2)$.
Rounding becomes important when $h$ is too small. Expect a U-shaped error curve,
not indefinite improvement as the step shrinks.
""",
            """
steps = np.logspace(-16, -1, 70)
errors = [abs((np.sin(1+h)-np.sin(1-h))/(2*h)-np.cos(1)) for h in steps]
plt.loglog(steps, errors); plt.xlabel("Difference step h"); plt.ylabel("Absolute derivative error"); plt.show()
f = lambda x: x[0]**3 + np.sin(x[1])
point = np.array([1.2, .3])
assert_allclose(finite_gradient(f, point), [3*point[0]**2, np.cos(point[1])], rtol=1e-8)
""",
        ),
        (
            "4. A small residual can coexist with a sensitive answer",
            r"""
For $Ax=b$, a rough perturbation bound involves the condition number
$\kappa(A)=\|A\|\|A^{-1}\|$. An ill-conditioned system can amplify input
perturbations even when the solver itself is accurate. This does not imply that
every perturbation reaches the worst-case bound.
""",
            """
from scipy.linalg import hilbert
A = hilbert(8)
b = A @ np.ones(8)
perturbed = b.copy(); perturbed[0] += 1e-9
x = np.linalg.solve(A, perturbed)
print("Condition number:", np.linalg.cond(A))
print("Relative input change:", np.linalg.norm(perturbed-b)/np.linalg.norm(b))
print("Relative solution change:", np.linalg.norm(x-1)/np.sqrt(8))
print("Residual norm:", np.linalg.norm(A@x-perturbed))
assert np.linalg.norm(A@x-perturbed) < 1e-12
""",
        ),
    ],
    "The examples use float64 and small dense arrays. Compensated sums and stable formulas still have extreme-range limits. Numerical gradient checks are sensitive to step choice and nondifferentiability.",
    "1. Repeat the difference experiment in float32.\n2. Compare Hilbert systems of sizes 3–12.\n3. Explain why a low residual alone does not certify an accurate solution.",
    "numerics",
)

chapter(
    2,
    "linear_algebra",
    "Linear algebra and decompositions",
    r"""
Many computational methods reduce to solving a linear system or extracting
directions from a matrix. We connect elimination, orthogonalization, spectral
decomposition, and iterative methods through verifiable identities.

Prerequisites: matrix multiplication and chapter 01. Custom elimination, QR,
and CG are teaching implementations; LU, Cholesky, eigenvalue, and SVD examples
explicitly use established library primitives.
""",
    [
        (
            "1. Elimination with partial pivoting",
            r"""
Subtract a multiple of the pivot row to zero entries below the diagonal.
Selecting the largest available pivot in a column avoids unnecessary division
by tiny values. Back substitution then solves the triangular system.
""",
            """
from cml.linalg import gaussian_elimination, modified_gram_schmidt, conjugate_gradient
A = np.array([[0.,2.,1.], [1.,-2.,-3.], [2.,3.,1.]])
b = np.array([3., -4., 7.])
pivot = np.argmax(abs(A[:,0]))
print("First pivot row:", pivot)
x = gaussian_elimination(A,b)
assert_allclose(A@x,b,atol=1e-12)
assert_allclose(x,np.linalg.solve(A,b))
print("Solution:", x)
""",
        ),
        (
            "2. Orthogonal coordinates and least squares",
            r"""
Modified Gram–Schmidt removes components along each existing basis direction.
For full-column-rank $A=QR$, least squares becomes $Rx=Q^Tb$. Householder QR
is generally more robust than this one-pass educational orthogonalization.
""",
            """
X = np.column_stack([np.ones(20), np.linspace(-1,1,20)])
y = 2 + 3*X[:,1] + rng.normal(0,.1,20)
Q,R = modified_gram_schmidt(X)
coefficients = np.linalg.solve(R,Q.T@y)
assert_allclose(Q@R,X,atol=1e-12)
assert_allclose(Q.T@Q,np.eye(2),atol=1e-12)
assert_allclose(coefficients,np.linalg.lstsq(X,y,rcond=None)[0])
print("Intercept and slope:", coefficients)
""",
        ),
        (
            "3. Factorizations and spectral structure",
            r"""
LU handles general square matrices with pivoting. Cholesky exploits symmetry
and positive definiteness. Symmetric eigendecomposition gives orthogonal
eigenvectors; SVD extends a related idea to arbitrary rectangular matrices.
Here we verify reconstruction rather than compare eigenvector signs.
""",
            """
from scipy.linalg import lu
P,L,U = lu(A)
assert_allclose(P@L@U,A)
S = A.T@A + np.eye(3)
L = np.linalg.cholesky(S)
assert_allclose(L@L.T,S)
eigenvalues,V = np.linalg.eigh(S)
assert_allclose(V@np.diag(eigenvalues)@V.T,S,atol=1e-12)
U,s,Vt = np.linalg.svd(X,full_matrices=False)
assert_allclose((U*s)@Vt,X,atol=1e-12)
print("SPD eigenvalues:", eigenvalues, "singular values:", s)
""",
        ),
        (
            "4. Solve iteratively",
            r"""
Conjugate gradient chooses directions conjugate under an SPD matrix. In exact
arithmetic it reaches the solution in at most $n$ steps; rounding changes that
ideal statement. Our implementation checks SPD using dense Cholesky, making it
a teaching solver rather than a scalable sparse implementation.
""",
            """
result = conjugate_gradient(S,b)
assert result.converged
assert_allclose(S@result.x,b,atol=1e-9)
plt.semilogy(np.maximum(result.residuals,1e-16),marker="o")
plt.xlabel("Iteration"); plt.ylabel("Residual norm"); plt.show()
""",
        ),
    ],
    "Dense elimination and factorizations cost cubic time in dimension. One-pass Gram–Schmidt can lose orthogonality for ill-conditioned inputs. CG requires SPD; preconditioning and sparse operators are not implemented.",
    "1. Make two columns nearly dependent and compare QR approaches.\n2. Compare CG for diagonal matrices with small and large condition numbers.\n3. Use truncated SVD to construct a rank-one approximation.",
    "linalg",
)

chapter(
    3,
    "calculus_and_dynamics",
    "Calculus, differential equations, and diffusion",
    r"""
Numerical calculus replaces continuous operations with finite evaluations.
The discretization introduces error that must be measured as the grid changes.
We solve roots, approximate integrals, integrate a dynamical system, and evolve
a simple diffusion equation.
""",
    [
        (
            "1. Bracket a root",
            r"""
The intermediate value theorem supplies the existence argument for bisection
on a continuous sign-changing bracket. The bracket width supplies a stopping
criterion. Newton's method may be faster but lacks this particular guarantee.
""",
            """
from cml.calculus import bisection, integrate, solve_ode, heat_1d
root = bisection(lambda x: np.cos(x)-x, 0, 1)
assert abs(np.cos(root)-root)<1e-9
print("cos(x)=x at",root)
""",
        ),
        (
            "2. Quadrature and convergence order",
            r"""
The trapezoid rule integrates a piecewise linear approximation. Simpson's rule
uses local quadratics and an even number of subintervals. For sufficiently
smooth integrands their global errors are typically $O(h^2)$ and $O(h^4)$.
""",
            """
sizes = [10,20,40,80]
for method in ["trapezoid","simpson"]:
    errors = [abs(integrate(np.sin,0,np.pi,n,method)-2) for n in sizes]
    plt.loglog(sizes,errors,"o-",label=method)
    print(method,"error ratios:",np.array(errors[:-1])/errors[1:])
plt.xlabel("Subintervals"); plt.ylabel("Absolute error"); plt.legend(); plt.show()
assert abs(integrate(lambda x: x**3,0,1,10)-.25)<1e-12
""",
        ),
        (
            "3. Euler versus Runge–Kutta",
            r"""
Euler takes a tangent step: $y_{n+1}=y_n+h f(t_n,y_n)$. RK4 combines four slope
estimates. Test against $y'=-y$, whose exact solution from $y(0)=1$ is $e^{-t}$.
Higher order does not remove stability restrictions or stiffness.
""",
            """
t = np.linspace(0,5,26)
for method in ["euler","rk4"]:
    y = solve_ode(lambda t,y: -y,[1],t,method)[:,0]
    plt.plot(t,y,"o-",label=method)
    print(method,"max error:",np.max(abs(y-np.exp(-t))))
plt.plot(t,np.exp(-t),"k--",label="exact")
plt.xlabel("Time"); plt.ylabel("State"); plt.legend(); plt.show()
assert abs(solve_ode(lambda t,y:-y,[1],np.linspace(0,1,21))[-1,0]-np.exp(-1))<1e-7
""",
        ),
        (
            "4. A partial differential equation",
            r"""
For $u_t=\alpha u_{xx}$, central spatial differences and forward Euler give
$u_j^{n+1}=u_j^n+r(u_{j+1}^n-2u_j^n+u_{j-1}^n)$, where
$r=\alpha\Delta t/\Delta x^2$. This explicit scheme requires $r\le1/2$.
Zero boundary values and a sine initial profile provide an exact solution.
""",
            """
x = np.linspace(0,1,31)
dt, steps = .0002, 200
u = heat_1d(np.sin(np.pi*x),x[1]-x[0],dt,steps)
exact = np.exp(-np.pi**2*dt*steps)*np.sin(np.pi*x)
assert_allclose(u[-1],exact,atol=2e-4)
plt.plot(x,u[0],label="initial"); plt.plot(x,u[-1],label="FTCS")
plt.plot(x,exact,"--",label="exact"); plt.xlabel("Position"); plt.ylabel("Temperature"); plt.legend(); plt.show()
try:
    heat_1d(np.sin(np.pi*x),x[1]-x[0],.01,2)
except ValueError as error:
    print("Expected stability rejection:",error)
""",
        ),
    ],
    "The ODE solvers have fixed supplied steps, no event detection or adaptive error control. The PDE solver covers only one-dimensional diffusion with zero fixed endpoints. For stiff systems, investigate implicit solvers.",
    "1. Estimate RK4 order by halving the step.\n2. Integrate an oscillatory function with too few points.\n3. Derive why the heat equation step must shrink quadratically with spatial resolution.",
    "calculus",
)

chapter(
    4,
    "statistics",
    "Statistics, estimation, and resampling",
    r"""
An estimate varies across possible datasets. We study that variation using
known sampling distributions, bootstrap resampling, and randomization tests.
The assumptions that make these procedures meaningful are as important as the
formulas.
""",
    [
        (
            "1. Distributions and sample estimates",
            r"""
A Bernoulli observation has variance $p(1-p)$; the count of successes in $n$
independent trials is binomial. Welford's update computes mean and sample
variance without subtracting two large nearly equal squared sums.
""",
            """
from scipy.stats import binom,norm
from cml.statistics import mean_variance,normal_mean_interval,bootstrap_interval,permutation_test
samples = rng.normal(3,2,200)
mean,variance = mean_variance(samples)
assert_allclose([mean,variance],[samples.mean(),samples.var(ddof=1)])
k = np.arange(21)
plt.bar(k,binom.pmf(k,20,.3)); plt.xlabel("Successes in 20 trials"); plt.ylabel("Probability"); plt.show()
print("Estimated mean and variance:",mean,variance)
""",
        ),
        (
            "2. Confidence is a repeated-sampling property",
            r"""
With known population standard deviation $\sigma$, a normal-population mean
interval is $\bar x\pm z_{1-\alpha/2}\sigma/\sqrt n$. The confidence level
describes coverage over repeated samples. It is not a posterior probability
assigned to a fixed parameter after observing a particular interval.
""",
            """
interval = normal_mean_interval(samples,sigma=2)
covered = 0
for _ in range(500):
    lo,hi = normal_mean_interval(rng.normal(3,2,50),sigma=2)
    covered += lo<=3<=hi
print("Interval:",interval,"empirical coverage:",covered/500)
assert .89 < covered/500 < .99
""",
        ),
        (
            "3. Bootstrap an estimator",
            r"""
Resampling observations with replacement approximates repeated sampling from
the empirical distribution. Percentile intervals use quantiles of the bootstrap
statistics. They can be inaccurate for small, biased, dependent, or heavy-tailed
samples; time series require a different resampling design.
""",
            """
interval,replicates = bootstrap_interval(samples,n_resamples=2000,seed=42)
plt.hist(replicates,bins=35,density=True,alpha=.7)
plt.axvline(3,color="black",label="Generating mean")
for endpoint in interval: plt.axvline(endpoint,color="orange")
plt.xlabel("Bootstrap sample mean"); plt.ylabel("Density"); plt.legend(); plt.show()
print("Percentile interval:",interval)
assert interval[0] < interval[1]
""",
        ),
        (
            "4. Permutation inference and its null",
            r"""
If group labels are exchangeable under the null, shuffle them to obtain the
null distribution of a mean difference. We use a two-sided statistic and the
$(b+1)/(B+1)$ correction so Monte Carlo p-values are never reported as zero.
A small p-value neither measures practical effect size nor establishes causality.
""",
            """
control = rng.normal(0,1,60)
treatment = rng.normal(.8,1,60)
p = permutation_test(control,treatment,n_resamples=2000,seed=42)
print("Observed mean difference:",treatment.mean()-control.mean(),"p-value:",p)
assert 0 < p <= 1
assert permutation_test(np.ones(10),np.ones(10)) == 1
""",
        ),
    ],
    "The intervals and resampling functions assume IID data unless stated otherwise. The permutation test requires exchangeability, a stronger condition than equal means under arbitrary unequal distributions. Multiple testing and causal identification need additional methodology.",
    "1. Repeat coverage with strongly skewed data and explain the changed assumptions.\n2. Bootstrap the median instead of the mean.\n3. Compare effect size and p-value as the sample size grows.",
    "statistics",
)

chapter(
    5,
    "optimization",
    "Optimization and convergence",
    r"""
Optimization is an iterative experiment: define an objective, obtain a search
direction, choose a step, and check a stopping criterion. We compare first- and
second-order methods on a known quadratic before applying constraints.
""",
    [
        (
            "1. Derive and verify a gradient",
            r"""
For $f(x)=\tfrac12x^TAx$ with symmetric $A$, the gradient is $Ax$ and the
Hessian is $A$. Positive definiteness gives a unique global minimum at zero.
This supplies a controlled experiment where the correct answer is known.
""",
            """
from cml.numerics import finite_gradient
from cml.optimization import minimize,momentum_descent
A = np.diag([1.,20.])
f = lambda x: .5*x@A@x
g = lambda x: A@x
x0 = np.array([4.,2.])
assert_allclose(finite_gradient(f,x0),g(x0),atol=1e-8)
manual_step = x0 - .01*g(x0)
print("First fixed step:",manual_step,"objective:",f(manual_step))
""",
        ),
        (
            "2. Step selection and momentum",
            r"""
Armijo backtracking shrinks the step until it produces sufficient decrease.
Heavy-ball momentum instead accumulates velocity and uses a fixed learning
rate. Momentum can accelerate progress but can also oscillate or diverge.
Its fixed iteration budget is not a convergence certificate.
""",
            """
gradient = minimize(f,g,x0)
momentum = momentum_descent(f,g,x0,learning_rate=.03,momentum=.8,steps=200)
for label,result in [("Armijo gradient",gradient),("Momentum",momentum)]:
    plt.semilogy(np.maximum(result.history,1e-18),label=label)
    print(label,result.reason,result.fun)
plt.xlabel("Iteration"); plt.ylabel("Objective"); plt.legend(); plt.show()
assert gradient.converged and gradient.fun<1e-10
""",
        ),
        (
            "3. Curvature and quasi-Newton reference",
            r"""
Newton solves $H\Delta x=-g$ for a local quadratic step. BFGS approximates
curvature from successive gradients instead of receiving an exact Hessian.
Our Newton implementation falls back to a gradient direction if its proposed
direction is not descending. BFGS below is a SciPy reference example.
""",
            """
from scipy.optimize import minimize as scipy_minimize
newton = minimize(f,g,x0,method="newton",hess=lambda x:A)
bfgs = scipy_minimize(f,x0,jac=g,method="BFGS")
assert newton.converged and bfgs.success
assert_allclose(newton.x,np.zeros(2),atol=1e-8)
assert_allclose(bfgs.x,np.zeros(2),atol=1e-6)
print("Newton updates:",newton.iterations,"BFGS updates:",bfgs.nit)
""",
        ),
        (
            "4. Feasibility changes stationarity",
            r"""
For box constraints, clip a proposed gradient step into the feasible box.
The ordinary gradient need not vanish at a boundary solution. The projected
gradient mapping $x-\Pi_C(x-\nabla f(x))$ supplies the relevant check here.
""",
            """
bounded = minimize(lambda x: np.sum((x-3)**2),lambda x: 2*(x-3),[0.,0.],bounds=[(0,1),(0,2)])
assert bounded.converged
assert_allclose(bounded.x,[1,2])
print("Constrained solution:",bounded.x,"reason:",bounded.reason)
""",
        ),
    ],
    "The custom methods target smooth, small deterministic problems. A stationary point need not be globally optimal in a nonconvex problem. Only box constraints are custom; general linear constraints use SciPy in the allocation case.",
    "1. Increase momentum learning rate until oscillations appear.\n2. Try Rosenbrock's function and compare methods.\n3. Explain why a boundary optimum can have a nonzero gradient.",
    "optimization",
)

chapter(
    6,
    "discrete_methods",
    "Graphs, dynamic programming, and combinatorial search",
    r"""
Discrete choices cannot always be improved by following a gradient. We exploit
graph structure, overlapping subproblems, and local search. Small exact solutions
provide a useful standard against which to evaluate heuristics.
""",
    [
        (
            "1. Shortest paths and a greedy invariant",
            r"""
Dijkstra repeatedly settles the smallest tentative distance. Nonnegative edge
weights ensure that a later path cannot improve an already settled node.
The heap makes selecting the next candidate efficient; unreachable nodes keep
infinite distance. Negative edges invalidate this argument.
""",
            """
from cml.discrete import dijkstra,knapsack,held_karp,two_opt,tour_length
graph = {"A":{"B":2,"C":6},"B":{"C":1,"D":5},"C":{"D":1},"D":{}}
distance,parent = dijkstra(graph,"A")
route=["D"]
while route[-1]!="A": route.append(parent[route[-1]])
print("Path:",list(reversed(route)),"cost:",distance["D"])
assert distance["D"]==4
""",
        ),
        (
            "2. Knapsack recurrence",
            r"""
Let $V(i,c)$ be the best value from the first $i$ items with capacity $c$.
Either exclude item $i$, or include it and use the residual capacity:
$V(i,c)=\max(V(i-1,c),v_i+V(i-1,c-w_i))$ when it fits.
Retaining the table lets us reconstruct which items were selected.
""",
            """
weights,values,capacity = [2,3,4,5],[3,4,5,8],8
value,selected = knapsack(weights,values,capacity)
print("Chosen items:",selected,"value:",value)
assert sum(weights[i] for i in selected)<=capacity
assert sum(values[i] for i in selected)==value==12
""",
        ),
        (
            "3. Exact tours versus local improvement",
            r"""
Held–Karp stores the best route for each visited subset and last node, reducing
factorial enumeration to $O(n^2 2^n)$. It is still exponential. Two-opt reverses
segments whenever the closed tour gets shorter; it gives a local optimum,
which need not be a global one.
""",
            """
from scipy.spatial.distance import cdist
points = rng.uniform(size=(9,2))
D = cdist(points,points)
exact,exact_route = held_karp(D)
local,local_route,history = two_opt(D)
assert local>=exact-1e-10
assert_allclose(tour_length(D,exact_route),exact)
for label,route in [("Exact",exact_route),("Two-opt",local_route)]:
    closed = route+[route[0]]
    plt.plot(points[closed,0],points[closed,1],"o-",label=label)
plt.axis("equal"); plt.xlabel("x"); plt.ylabel("y"); plt.legend(); plt.show()
print("Exact:",exact,"local:",local,"gap:",local/exact-1)
""",
        ),
        (
            "4. Assignment as a structured problem",
            r"""
Assign each worker to exactly one task with minimum total cost. This is a
specialized combinatorial problem with efficient algorithms. The SciPy
reference below avoids treating it as an unstructured permutation search.
""",
            """
from scipy.optimize import linear_sum_assignment
costs = np.array([[4,1,3],[2,0,5],[3,2,2]])
rows,cols = linear_sum_assignment(costs)
assert costs[rows,cols].sum()==5
print("Worker/task pairs:",list(zip(rows,cols)),"cost:",costs[rows,cols].sum())
""",
        ),
    ],
    "The exact TSP implementation is limited to 16 nodes to expose its exponential cost safely. Knapsack assumes positive integer weights and integer capacity. Two-opt provides no global guarantee. Assignment uses a reference library solver.",
    "1. Construct a graph where a negative edge breaks Dijkstra's reasoning.\n2. Compare two-opt against exact tours across ten seeds.\n3. Explain why knapsack's O(nC) bound is pseudo-polynomial.",
    "discrete",
)

chapter(
    7,
    "stochastic_simulation",
    "Monte Carlo and stochastic simulation",
    r"""
Simulation turns probability models into repeatable experiments. An estimate
without an uncertainty calculation can be misleading. We distinguish independent
Monte Carlo units from correlated paths and show how model structure can reduce
sampling variance.
""",
    [
        (
            "1. Estimate an integral with uncertainty",
            r"""
For $U\sim\mathrm{Uniform}(a,b)$, $\int_a^b f(x)dx=(b-a)E[f(U)]$.
The sample standard deviation divided by $\sqrt n$ estimates the standard error
for independent finite-variance evaluations. This quantifies sampling error,
not model error or numerical bias inside the integrand.
""",
            """
from cml.stochastic import monte_carlo_integral,stationary_distribution,markov_chain,brownian_paths
estimate,se = monte_carlo_integral(np.exp,0,1,n=20000,seed=42)
print("Estimate:",estimate,"SE:",se,"exact:",np.e-1)
assert abs(estimate-(np.e-1))<4*se
""",
        ),
        (
            "2. Antithetic variates and the unit of independence",
            r"""
Pair $U$ with $1-U$ and average the two evaluations. For monotone functions
their dependence often reduces variance. Each pair mean is one independent
unit: treating the two evaluations as independent would give the wrong error
estimate. A fair compute comparison uses twice as many ordinary evaluations.
""",
            """
ordinary = monte_carlo_integral(np.exp,0,1,n=20000,seed=42)
paired = monte_carlo_integral(np.exp,0,1,n=10000,seed=42,antithetic=True)
print("Equal 20,000 evaluations: ordinary SE",ordinary[1],"paired SE",paired[1])
assert paired[1]<ordinary[1]
linear,se = monte_carlo_integral(lambda x:x,0,1,n=100,antithetic=True)
assert_allclose(linear,.5); assert se<1e-15
""",
        ),
        (
            "3. Markov transitions and long-run behavior",
            r"""
A row-stochastic transition matrix describes the next state conditional on the
current state. A stationary distribution satisfies $\pi P=\pi$. Existence or
uniqueness of a stationary distribution does not alone imply every initial
distribution converges to it; periodicity matters.
""",
            """
P = np.array([[.9,.1],[.2,.8]])
pi = stationary_distribution(P)
states = markov_chain(P,0,30000,seed=42)
frequency = np.bincount(states,minlength=2)/len(states)
assert_allclose(pi@P,pi)
assert_allclose(pi,[2/3,1/3])
print("Stationary:",pi,"empirical:",frequency)
plt.plot(np.cumsum(states)/(np.arange(len(states))+1)); plt.axhline(pi[1],color="orange")
plt.xlabel("Steps"); plt.ylabel("Fraction in state 1"); plt.show()
""",
        ),
        (
            "4. Brownian motion from independent increments",
            r"""
Standard Brownian motion has increments $\Delta W\sim N(0,\Delta t)$.
Its variance grows with elapsed time. A sampled path is not a smooth curve;
connecting samples visually does not imply differentiability.
""",
            """
t = np.linspace(0,2,201)
paths = brownian_paths(t,n_paths=5000,seed=42)
plt.plot(t,paths[:8].T); plt.xlabel("Time"); plt.ylabel("W(t)"); plt.show()
print("Terminal mean/variance:",paths[:,-1].mean(),paths[:,-1].var())
assert abs(paths[:,-1].var()-2)<.15
""",
        ),
    ],
    "These are specified stochastic models, not evidence that a real system follows them. Heavy tails can invalidate standard-error reasoning. Brownian paths are sampled on a finite grid. Queue observations in chapter 19 are correlated and use replication-based uncertainty.",
    "1. Find a nonmonotone integrand where antithetic pairing is unhelpful.\n2. Simulate a periodic two-state chain.\n3. Verify Brownian variance at several times, not just the endpoint.",
    "stochastic",
)

chapter(
    8,
    "bayesian_inference",
    "Bayesian inference and sampling",
    r"""
Bayesian inference combines a likelihood and a prior into a posterior. When
normalization is difficult, sampling or approximation can still be possible.
We begin with an exact posterior so numerical methods have a benchmark.
""",
    [
        (
            "1. Conjugate updating and prediction",
            r"""
A Beta$(a,b)$ prior and $s$ successes in $n$ Bernoulli trials produce a
Beta$(a+s,b+n-s)$ posterior. The probability of a success in the next trial is
the posterior mean. A credible interval is a posterior probability statement,
unlike the repeated-sampling confidence interval from chapter 04.
""",
            """
from scipy.stats import beta as beta_distribution
from cml.bayes import beta_binomial_update,rejection_uniform,metropolis_hastings,gibbs_gaussian,autocorrelation,effective_sample_size,mean_field_gaussian,slice_sample
a,b = beta_binomial_update(18,30,2,2)
x = np.linspace(.001,.999,300)
plt.plot(x,beta_distribution.pdf(x,2,2),label="prior")
plt.plot(x,beta_distribution.pdf(x,a,b),label="posterior")
plt.xlabel("Success probability"); plt.ylabel("Density"); plt.legend(); plt.show()
print("Next-trial probability:",a/(a+b),"credible interval:",beta_distribution.ppf([.025,.975],a,b))
assert (a,b)==(20,14)
""",
        ),
        (
            "2. Rejection sampling with a justified envelope",
            r"""
For density $p(x)=2x$ on $[0,1]$, a rectangle of height 2 contains the entire
density. Draw uniformly in the rectangle and accept points below the curve.
The accepted x values follow the target distribution. A bound observed only on
a grid is not a proof of a valid global envelope.
""",
            """
samples = rejection_uniform(lambda x:2*x,[0,1],2,n_samples=5000,seed=42)
assert abs(samples.mean()-2/3)<.02
plt.hist(samples,bins=30,density=True,alpha=.5); plt.plot(x,2*x)
plt.xlabel("x"); plt.ylabel("Density"); plt.show()
""",
        ),
        (
            "3. Metropolis–Hastings in log space",
            r"""
With a symmetric random-walk proposal, accept with probability
$\min(1,p(x')/p(x))$. Comparing log probabilities avoids underflow. Rejecting a
proposal means storing the current state again: dropping repeated states would
change the sampled distribution. Burn-in does not prove convergence.
""",
            """
result = metropolis_hastings(lambda z:-.5*((z[0]-2)/1.5)**2,[0],n_samples=12000,scale=1.5,seed=42)
chain = result.samples[:,0]
print("Mean:",chain.mean(),"variance:",chain.var(),"acceptance:",result.acceptance_rate,"ESS:",effective_sample_size(chain))
assert abs(chain.mean()-2)<.2
fig,axes=plt.subplots(1,2,figsize=(11,3.5))
axes[0].plot(chain[:1000]); axes[0].set(xlabel="Iteration",ylabel="State")
axes[1].plot(autocorrelation(chain,60)); axes[1].set(xlabel="Lag",ylabel="Autocorrelation")
plt.tight_layout(); plt.show()
""",
        ),
        (
            "4. Gibbs and bounded slice sampling",
            r"""
For a multivariate Gaussian, precision-matrix entries determine each scalar
conditional distribution. Gibbs updates coordinates in turn. Slice sampling
instead draws a height below the density and samples along the resulting slice.
Our univariate slice sampler uses a fixed finite support and interval shrinkage.
""",
            """
covariance=np.array([[1.,.8],[.8,1.]])
gibbs=gibbs_gaussian([0,0],covariance,n_samples=10000,seed=42)
assert_allclose(np.cov(gibbs.T),covariance,atol=.12)
slice_draws=slice_sample(lambda z:-z*z/2,0,[-2,2],n_samples=6000,seed=42)
from scipy.stats import truncnorm
assert abs(slice_draws.var()-truncnorm.var(-2,2))<.06
print("Gibbs covariance:",np.cov(gibbs.T),"slice variance:",slice_draws.var())
""",
        ),
        (
            "5. An analytic variational approximation",
            r"""
Mean-field approximates a joint distribution with independent factors. For a
Gaussian target and reverse KL, the optimal factor variances are inverse
diagonal precision entries. Correlation is lost and marginal variance can be
underestimated. This is an exact solution to a restricted variational problem,
not a general-purpose variational inference optimizer.
""",
            """
q_mean,q_variance=mean_field_gaussian([0,0],covariance)
print("True marginal variances:",np.diag(covariance),"mean-field:",q_variance)
assert_allclose(q_variance,[.36,.36])
""",
        ),
    ],
    "The MH proposal is symmetric Gaussian only. ESS is a single-chain, truncated-autocorrelation heuristic and is not a convergence certificate. Gibbs supports Gaussian targets; slice sampling is univariate with finite support; variational inference is the analytic Gaussian mean-field case.",
    "1. Compare MH scales .05, 1.5, and 10 using both trace plots and ESS.\n2. Increase Gaussian correlation and observe Gibbs mixing.\n3. Compare posterior predictive draws with draws using only the posterior mean.",
    "bayes",
)

chapter(
    9,
    "supervised_learning",
    "Supervised learning and fair evaluation",
    r"""
Predictive performance must be evaluated on observations excluded from fitting.
We connect least squares and likelihood to learning algorithms, then compare
models on a small real dataset bundled with scikit-learn: Fisher's Iris data.
See DATA.md for provenance and limitations.
""",
    [
        (
            "1. Linear regression and regularization",
            r"""
Least squares minimizes residual sum of squares. Ridge adds
$\alpha\|w\|^2$, shrinking coefficients while leaving the intercept unpenalized.
Our implementation solves an augmented least-squares system, avoiding explicit
inversion of $X^TX$.
""",
            """
from cml.supervised import LinearRegression,LogisticRegression,Standardizer,KNNClassifier,GaussianNB,DecisionTreeClassifier,GradientBoostingRegressor,logistic_loss_gradient
X = rng.normal(size=(100,3)); y = 2+X@np.array([1.,-2.,.5])+rng.normal(0,.1,100)
model=LinearRegression(alpha=.1).fit(X,y)
from sklearn.linear_model import Ridge
reference=Ridge(alpha=.1).fit(X,y)
assert_allclose(model.predict(X),reference.predict(X),atol=1e-10)
print("Fitted coefficients:",model.weights_)
""",
        ),
        (
            "2. Stable logistic loss and its derivative",
            r"""
For logits $z=Xw$, binary cross-entropy can be written
$L=\mathrm{mean}(\log(1+e^z)-yz)$, evaluated using logaddexp. Its gradient
is $X^T(\sigma(z)-y)/n$. Averaging both the loss and its gradient keeps the
learning-rate interpretation consistent across sample sizes.
""",
            """
from cml.numerics import finite_gradient
design=np.column_stack([np.ones(20),rng.normal(size=(20,2))])
target=rng.integers(2,size=20); weights=np.array([.1,-.4,.7])
loss,gradient=logistic_loss_gradient(weights,design,target,.01)
numerical=finite_gradient(lambda w:logistic_loss_gradient(w,design,target,.01)[0],weights)
assert_allclose(gradient,numerical,atol=1e-8)
print("Loss:",loss,"gradient:",gradient)
""",
        ),
        (
            "3. Split first; fit transformations on training data",
            r"""
We compare versicolor with virginica, omitting the easily separated setosa class.
Stratification preserves class proportions in this small split. Scaling learns
only from training observations. This is a single illustrative holdout, not a
robust leaderboard or a hyperparameter-selection procedure.
""",
            """
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
iris=load_iris(); mask=iris.target>0
X,y=iris.data[mask],iris.target[mask]-1
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.3,stratify=y,random_state=42)
scaler=Standardizer().fit(X_train)
A,B=scaler.transform(X_train),scaler.transform(X_test)
models={"logistic":LogisticRegression(),"kNN":KNNClassifier(5),"Gaussian NB":GaussianNB(),"tree":DecisionTreeClassifier(3)}
scores={}
for name,model in models.items():
    model.fit(A,y_train)
    scores[name]=float(np.mean(model.predict(B)==y_test))
    assert_allclose(model.predict_proba(B).sum(axis=1),1)
print(scores)
plt.bar(scores.keys(),scores.values()); plt.ylim(0,1.05); plt.ylabel("Held-out accuracy"); plt.show()
""",
        ),
        (
            "4. Ensembles, margins, and online linear learning",
            r"""
Random forests average randomized trees; SVMs use margin-based objectives;
perceptrons update on mistakes. These are scikit-learn reference examples.
Adaline's squared-error update is closely related to the linear regression
implementation earlier, with numeric classification targets. We do not claim
to have implemented a separate custom forest or SVM optimizer.
""",
            """
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import Perceptron
for model in [RandomForestClassifier(n_estimators=50,random_state=42),SVC(),Perceptron(random_state=42)]:
    model.fit(A,y_train)
    print(type(model).__name__,"test accuracy:",model.score(B,y_test))
adaline_weights=np.zeros(A.shape[1]+1)
augmented=np.column_stack([np.ones(len(A)),A])
targets=2*y_train-1
for _ in range(500):
    adaline_weights += .01*augmented.T@(targets-augmented@adaline_weights)/len(A)
adaline_prediction=(np.column_stack([np.ones(len(B)),B])@adaline_weights>=0).astype(int)
print("Adaline walkthrough:",np.mean(adaline_prediction==y_test))
""",
        ),
        (
            "5. Boosting learns successive residual corrections",
            r"""
For squared error, the negative gradient is the residual. Start with the mean,
fit a small regression tree to the residual, and add a shrunken correction.
Our custom model uses decision stumps so the mechanism remains visible.
Training error alone cannot choose the number of boosting rounds.
""",
            """
x=np.linspace(-2,2,80)[:,None]; target=np.sin(x[:,0])
boost=GradientBoostingRegressor(80,.1).fit(x,target)
assert np.all(np.diff(boost.loss_history_)<=1e-12)
plt.plot(x,target,label="Target"); plt.plot(x,boost.predict(x),label="Boosted stumps")
plt.xlabel("x"); plt.ylabel("y"); plt.legend(); plt.show()
print("Training MSE:",boost.loss_history_[0],"→",boost.loss_history_[-1])
""",
        ),
    ],
    "Custom logistic regression is binary; kNN/NB/trees support numeric multiclass labels. Tree and stump search is exhaustive and intended for small datasets. A single split is noisy. No test-set tuning, calibration guarantee, or out-of-distribution reliability is implied.",
    "1. Move scaling before splitting and explain why it leaks information.\n2. Compare models across stratified folds using pipelines.\n3. Add label noise and examine probabilities as well as accuracy.",
    "supervised",
)

chapter(
    10,
    "unsupervised_learning",
    "Representation, clustering, and density",
    r"""
Unsupervised methods organize observations without a prediction target. Their
outputs reflect choices about geometry, scaling, and model family. We compare
linear compression, centroid clustering, soft mixtures, density connectivity,
and anomaly scores.
""",
    [
        (
            "1. PCA maximizes retained variance",
            r"""
Center the observations and take an SVD, $X_c=USV^T$. The leading right singular
vectors define a low-dimensional subspace. Its reconstruction error decreases
as components are added. Component signs are arbitrary, so compare subspaces
or reconstructions rather than demanding identical signed vectors.
""",
            """
from cml.unsupervised import PCA,KMeans,GaussianMixture1D
X=rng.normal(size=(200,3))@np.array([[3,1,0],[0,.5,0],[0,0,.1]])
pca=PCA(2).fit(X)
Z=pca.transform(X); recovered=pca.inverse_transform(Z)
from sklearn.decomposition import PCA as ReferencePCA
ref=ReferencePCA(2).fit(X)
assert_allclose(pca.components_.T@pca.components_,ref.components_.T@ref.components_,atol=1e-10)
print("Variance ratios:",pca.explained_variance_ratio_,"reconstruction MSE:",np.mean((X-recovered)**2))
plt.scatter(Z[:,0],Z[:,1],s=12); plt.xlabel("PC1"); plt.ylabel("PC2"); plt.show()
""",
        ),
        (
            "2. K-means alternates assignments and averages",
            r"""
Assign each observation to its nearest center, then recompute each center as
the assigned mean. Both steps weakly decrease within-cluster squared distance.
K-means++ seeds spread initial centers; restarts reduce sensitivity to a bad
initialization. Neither guarantees a global optimum.
""",
            """
from sklearn.datasets import make_blobs,make_moons
from sklearn.metrics import adjusted_rand_score
X,truth=make_blobs(180,centers=[[-4,0],[0,4],[4,0]],cluster_std=.5,random_state=42)
model=KMeans(3,seed=42).fit(X)
assert np.all(np.diff(model.history_)<=1e-8)
assert adjusted_rand_score(truth,model.labels_)>.95
plt.scatter(X[:,0],X[:,1],c=model.labels_,s=16,cmap="viridis")
plt.scatter(model.cluster_centers_[:,0],model.cluster_centers_[:,1],c="red",marker="x",s=100)
plt.xlabel("Feature 1"); plt.ylabel("Feature 2"); plt.show()
""",
        ),
        (
            "3. EM replaces hard assignments with responsibilities",
            r"""
For a Gaussian mixture, the E step computes posterior component probabilities;
the M step updates weights, means, and variances using those responsibilities.
The scalar teaching implementation uses log-space calculations and a variance
floor to avoid degenerate zero-variance components.
""",
            """
from scipy.stats import norm
x=np.r_[rng.normal(-3,.5,300),rng.normal(3,.7,300)]
mixture=GaussianMixture1D(2).fit(x)
assert np.all(np.diff(mixture.log_likelihood_history_)>=-1e-7)
grid=np.linspace(-5,5,300)
density=sum(w*norm.pdf(grid,m,np.sqrt(v)) for w,m,v in zip(mixture.weights_,mixture.means_,mixture.variances_))
plt.hist(x,bins=40,density=True,alpha=.4); plt.plot(grid,density)
plt.xlabel("x"); plt.ylabel("Density"); plt.show()
print("Mixture means:",mixture.means_)
""",
        ),
        (
            "4. Non-spherical groups and unusual observations",
            r"""
DBSCAN finds density-connected groups and labels sparse observations as noise.
Isolation Forest identifies observations that are easier to isolate by random
partitions. Both below are reference-library examples. An anomaly score does
not establish that a record is erroneous, malicious, or causally important.
""",
            """
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
X,y=make_moons(250,noise=.05,random_state=42)
labels=DBSCAN(eps=.2,min_samples=5).fit_predict(X)
assert adjusted_rand_score(y,labels)>.9
outliers=np.array([[4,4],[-4,-4]])
detector=IsolationForest(random_state=42).fit(X)
print("Normal average score:",detector.score_samples(X).mean(),"far-point scores:",detector.score_samples(outliers))
plt.scatter(X[:,0],X[:,1],c=labels,s=14); plt.xlabel("x"); plt.ylabel("y"); plt.show()
""",
        ),
        (
            "5. LDA uses labels to choose a projection",
            r"""
Linear discriminant analysis maximizes between-class separation relative to
within-class scatter. Unlike PCA, it is supervised and must be fitted using
training labels only when used in a predictive pipeline. This reference example
shows an alternative representation without calling it unsupervised learning.
""",
            """
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
iris=load_iris()
projection=LinearDiscriminantAnalysis(n_components=2).fit_transform(iris.data,iris.target)
assert projection.shape==(150,2)
plt.scatter(projection[:,0],projection[:,1],c=iris.target,s=14)
plt.xlabel("Discriminant 1"); plt.ylabel("Discriminant 2"); plt.show()
""",
        ),
    ],
    "Scaling changes geometry. K-means favors compact Euclidean groups and retains old centers for empty clusters. Mixture EM can find local optima; the custom implementation is one-dimensional. Density thresholds and anomaly contamination choices need domain interpretation.",
    "1. Cluster the two-moons data with k-means and compare geometry.\n2. Rescale one feature and repeat PCA.\n3. Fit too many mixture components and inspect stability across initializations.",
    "unsupervised",
)

chapter(
    11,
    "kernels_and_gaussian_processes",
    "Kernels, uncertainty, and Bayesian optimization",
    r"""
Kernels describe similarity through inner products in an implicit feature
space. Gaussian-process regression additionally specifies a distribution over
functions. We connect predictions, posterior uncertainty, and sequential
selection of where to evaluate an expensive objective.
""",
    [
        (
            "1. An RBF kernel and kernel ridge",
            r"""
The RBF kernel is $k(x,x')=\sigma_f^2\exp(-\|x-x'\|^2/(2\ell^2))$.
Kernel ridge solves $(K+\alpha I)c=y$ and predicts $K_*^Tc$.
The length scale determines how quickly similarity decays with distance.
""",
            """
from cml.kernels import rbf_kernel,KernelRidge,GaussianProcess,expected_improvement
X=np.linspace(-3,3,12)[:,None]; y=np.sin(X[:,0])
grid=np.linspace(-5,5,200)[:,None]
K=rbf_kernel(X,X,length_scale=.8)
assert np.linalg.eigvalsh(K).min()>-1e-10
ridge=KernelRidge(alpha=.05,length_scale=.8).fit(X,y)
plt.scatter(X[:,0],y,label="Data"); plt.plot(grid[:,0],ridge.predict(grid),label="Kernel ridge")
plt.xlabel("x"); plt.ylabel("y"); plt.legend(); plt.show()
""",
        ),
        (
            "2. Posterior equations through Cholesky solves",
            r"""
With $K_y=K+\sigma_n^2I$, posterior mean is $K_*^TK_y^{-1}y$ and
covariance is $K_{**}-K_*^TK_y^{-1}K_*$. These equations contain an inverse,
but the implementation uses triangular solves. Predictive observation variance
adds measurement noise; latent-function variance does not.
""",
            """
gp=GaussianProcess(length_scale=.8,noise_variance=.01).fit(X,y)
mean,cov=gp.predict(grid,return_cov=True)
std=np.sqrt(np.maximum(np.diag(cov),0))
plt.fill_between(grid[:,0],mean-1.96*std,mean+1.96*std,alpha=.2,label="95% pointwise latent interval")
plt.plot(grid[:,0],mean); plt.scatter(X[:,0],y,c="black")
plt.xlabel("x"); plt.ylabel("f(x)"); plt.legend(); plt.show()
assert np.linalg.eigvalsh(cov).min()>-1e-9
""",
        ),
        (
            "3. Check against a reference and tune a hyperparameter",
            r"""
Comparisons must use the same kernel, noise, mean function, and optimizer
settings. We first fix them to verify the algebra. Then we illustrate marginal
likelihood optimization of a length scale using a SciPy scalar optimizer.
Fitting hyperparameters does not make uncertainty automatically calibrated.
""",
            """
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF,ConstantKernel
reference=GaussianProcessRegressor(kernel=ConstantKernel(1.)*RBF(.8),alpha=.01+1e-10,optimizer=None).fit(X,y)
rm,rc=reference.predict(grid,return_cov=True)
assert_allclose(mean,rm,atol=1e-10); assert_allclose(cov,rc,atol=1e-10)
from scipy.optimize import minimize_scalar
fit=minimize_scalar(lambda log_l:-GaussianProcess(length_scale=np.exp(log_l),noise_variance=.01).fit(X,y).log_marginal_likelihood_,bounds=(-2,2),method="bounded")
assert fit.success
print("Marginal-likelihood length scale:",np.exp(fit.x))
""",
        ),
        (
            "4. A complete small Bayesian optimization loop",
            r"""
For minimization, expected improvement integrates how much a candidate might
improve on the best observed value. Repeat: fit a surrogate, score unobserved
candidates, evaluate the best acquisition, append the observation. This demo
uses a fixed kernel, a finite grid, and a deterministic objective.
""",
            """
objective=lambda x: np.sin(3*x)+.15*x*x
candidates=np.linspace(-2,2,201)[:,None]
observed=np.array([[-1.8],[0.],[1.8]])
values=objective(observed[:,0]); best=[values.min()]
for _ in range(10):
    surrogate=GaussianProcess(length_scale=.6,noise_variance=0).fit(observed,values)
    m,C=surrogate.predict(candidates,return_cov=True)
    acquisition=expected_improvement(m,np.sqrt(np.maximum(np.diag(C),0)),values.min(),xi=.01)
    used=np.any(np.isclose(candidates[:,None,0],observed[None,:,0]),axis=1)
    acquisition[used]=-np.inf
    nxt=candidates[np.argmax(acquisition)]
    observed=np.vstack([observed,nxt]); values=np.r_[values,objective(nxt[0])]
    best.append(values.min())
assert np.all(np.diff(best)<=0)
plt.plot(candidates[:,0],objective(candidates[:,0]),label="Objective")
plt.scatter(observed[:,0],values,c=np.arange(len(values)),cmap="viridis",label="Evaluations")
plt.xlabel("x"); plt.ylabel("f(x)"); plt.legend(); plt.show()
print("Initial best:",best[0],"final best:",best[-1],"grid optimum:",objective(candidates[:,0]).min())
""",
        ),
    ],
    "Exact GPs use dense cubic training and quadratic storage. The prior mean is fixed at zero. Intervals are model-conditional and pointwise, not simultaneous confidence bands. The BO example is one-dimensional and does not duplicate a full Bayesian-optimization framework.",
    "1. Change the kernel length scale and examine uncertainty between observations.\n2. Compare latent and noisy predictive covariance.\n3. Repeat BO with a poor initial design or an inappropriate kernel.",
    "kernels",
)

chapter(
    12,
    "time_series_and_signals",
    "Signals, forecasting, and filtering",
    r"""
Time ordering creates structure and dependence. Fourier analysis describes
frequency content; autoregression predicts from lags; a state-space model
combines dynamics and observations. Each perspective answers a different
question about the same sequence.
""",
    [
        (
            "1. Recover a known frequency",
            r"""
The DFT represents a finite signal as a sum of complex oscillations. A
one-sided amplitude spectrum doubles positive-frequency terms except DC and,
for even sample counts, Nyquist. Frequencies above Nyquist alias into the
observable band; non-integer periods in the window cause leakage.
""",
            """
from cml.timeseries import amplitude_spectrum,moving_average,AutoRegressor,kalman_filter
sample_rate=200
t=np.arange(400)/sample_rate
signal=2*np.sin(2*np.pi*7*t)+.5*np.sin(2*np.pi*25*t)
frequency,amplitude=amplitude_spectrum(signal,sample_rate)
assert frequency[np.argmax(amplitude)]==7
assert_allclose(amplitude[np.argmin(abs(frequency-7))],2,atol=1e-12)
plt.plot(frequency,amplitude); plt.xlim(0,40); plt.xlabel("Frequency (Hz)"); plt.ylabel("Amplitude"); plt.show()
""",
        ),
        (
            "2. Filtering trades noise reduction for distortion",
            r"""
A trailing moving average uses only current and earlier observations. It
reduces high-frequency content but introduces delay. Align its first valid
output with sample $w-1$, not with time zero. A centered filter would use future
observations and must not be silently used for an online prediction task.
""",
            """
noisy=signal+rng.normal(0,.8,len(t))
smoothed=moving_average(noisy,5)
plt.plot(t[:100],noisy[:100],alpha=.4,label="Noisy")
plt.plot(t[4:100],smoothed[:96],label="Trailing mean")
plt.xlabel("Time"); plt.ylabel("Signal"); plt.legend(); plt.show()
assert len(smoothed)==len(noisy)-4
""",
        ),
        (
            "3. Forecast chronologically",
            r"""
An AR(1) model uses $x_t=c+\phi x_{t-1}+\epsilon_t$. Fit earlier observations,
then recursively forecast later ones. Multi-step forecasts do not get to use
the true intermediate observations. Here we compare to a last-observation
baseline but avoid treating a single horizon as a reliable ranking.
""",
            """
x=np.zeros(500)
for i in range(1,len(x)): x[i]=.2+.7*x[i-1]+rng.normal(0,.3)
train,test=x[:450],x[450:]
ar=AutoRegressor(1).fit(train); prediction=ar.forecast(len(test))
print("Coefficients:",ar.coefficients_)
print("AR MSE:",np.mean((test-prediction)**2),"last-value MSE:",np.mean((test-train[-1])**2))
plt.plot(np.arange(450,500),test,label="Future observations")
plt.plot(np.arange(450,500),prediction,label="Recursive forecast")
plt.xlabel("Time index"); plt.ylabel("State"); plt.legend(); plt.show()
assert prediction.shape==test.shape
""",
        ),
        (
            "4. Combine prediction with a noisy measurement",
            r"""
Kalman filtering predicts mean/covariance through a linear transition, then
uses the innovation to update them. In a scalar static example with prior
variance 1 and observation variance 1, gain $K=1/2$: a measurement of 1 shifts
the mean from 0 to 0.5 and halves the variance.
""",
            """
mean,cov=kalman_filter([[1],[np.nan]],[[1]],[[1]],[[0]],[[1]],[0],[[1]])
assert_allclose(mean,[[.5],[.5]])
assert_allclose(cov[:,0,0],[.5,.5])
print("Filtered means:",mean.ravel(),"variances:",cov[:,0,0])
print("The missing second measurement skips the update.")
""",
        ),
    ],
    "FFT amplitudes here use a rectangular window. AR fitting does not constrain stationarity. The Kalman implementation assumes linear dynamics and Gaussian noise; it supports entirely missing observation rows, not partial missing channels. Initial state precedes the first prediction step.",
    "1. Add a non-bin-centered frequency and examine leakage.\n2. Compare multiple rolling forecast origins without shuffling time.\n3. Increase measurement noise and explain the Kalman gain change.",
    "timeseries",
)

chapter(
    13,
    "decision_making",
    "Bandits, planning, and reinforcement learning",
    r"""
Decisions influence which outcomes we observe. Bandits balance learning about
rewards against collecting them. Markov decision processes add state transitions
and delayed consequences. We compare planning from a known model with learning
from sampled transitions.
""",
    [
        (
            "1. Explore uncertain rewards",
            r"""
Epsilon-greedy occasionally explores; UCB adds an uncertainty bonus; Thompson
sampling draws plausible reward probabilities from a posterior. In a Bernoulli
bandit, Beta posteriors update by adding successes and failures. We report
pseudo-regret, $\sum_t(p_* - p_{a_t})$, rather than subtracting noisy rewards.
""",
            """
from cml.decisions import bernoulli_bandit,value_iteration,policy_iteration,q_learning
for method in ["epsilon","ucb","thompson"]:
    result=bernoulli_bandit([.25,.4,.65],steps=1500,method=method,seed=42)
    plt.plot(result["pseudo_regret"],label=method)
    assert np.all(np.diff(result["pseudo_regret"])>=0)
plt.xlabel("Decision"); plt.ylabel("Cumulative pseudo-regret"); plt.legend(); plt.show()
""",
        ),
        (
            "2. Bellman equations",
            r"""
For discounted rewards, $V^*(s)=\max_a[R(s,a)+\gamma\sum_{s'}P(s'|s,a)V^*(s')]$.
The transition array has axes (state, action, next state). In this two-state
system, action 1 from state 0 moves to a persistent reward state.
""",
            """
P=np.array([[[1,0],[0,1]],[[0,1],[0,1]]],dtype=float)
R=np.array([[0,0],[1,.5]])
vi=value_iteration(P,R,gamma=.9)
pi=policy_iteration(P,R,gamma=.9)
assert vi.converged and pi.converged
assert_allclose(vi.values,[9,10],atol=1e-8)
assert_allclose(vi.values,pi.values,atol=1e-8)
assert np.array_equal(vi.policy,[1,0])
print("Values:",vi.values,"policy:",vi.policy)
plt.semilogy(vi.residuals); plt.xlabel("Iteration"); plt.ylabel("Bellman update residual"); plt.show()
""",
        ),
        (
            "3. Q-learning from sampled transitions",
            r"""
The update moves $Q(s,a)$ toward $r+\gamma\max_{a'}Q(s',a')$. Our small
experiment samples states uniformly from a known generative model to ensure
coverage; it is not an episode-based environment. Visit-dependent step sizes
decrease over time, and epsilon exploration keeps actions available.
""",
            """
Q=q_learning(P,R,gamma=.9,steps=40000,epsilon=.3,seed=42)
print("Learned Q:",Q,"greedy policy:",Q.argmax(axis=1))
assert np.array_equal(Q.argmax(axis=1),vi.policy)
assert_allclose(Q.max(axis=1),vi.values,atol=.15)
""",
        ),
        (
            "4. A residual has an interpretation",
            r"""
For a discounted Bellman operator, contraction gives a value-error bound:
$\|V-V^*\|_\infty\le\|TV-V\|_\infty/(1-\gamma)$.
As gamma approaches one, the same residual supports a weaker error bound and
planning usually needs more iterations. Our API rejects gamma=1.
""",
            """
bellman=(R+.9*np.einsum("sak,k->sa",P,vi.values)).max(axis=1)
bound=np.max(abs(bellman-vi.values))/(1-.9)
print("A posteriori value-error bound:",bound)
assert np.max(abs(vi.values-np.array([9,10])))<=bound+1e-12
""",
        ),
    ],
    "Bandit rewards are stationary Bernoulli draws. MDPs are finite, fully observable, and discounted. Q-learning uses a supplied generative model and deterministic state-action rewards; no continuous control, deep RL, or multi-agent game solver is claimed.",
    "1. Change transition probabilities and explain the new policy.\n2. Compare bandit strategies over many seeds (chapter 20).\n3. Make gamma close to one and measure planning iteration counts.",
    "decisions",
)

chapter(
    14,
    "neural_computation",
    "Automatic differentiation and neural computation",
    r"""
Backpropagation is the chain rule applied efficiently to a computation graph.
We first build a scalar expression and trace its derivatives, then use a
vectorized neural network with explicit matrix gradients. No deep-learning
framework or GPU is required.
""",
    [
        (
            "1. A graph with shared subexpressions",
            r"""
If a value contributes to the output through multiple paths, its gradient is
the sum of all path contributions. Reverse topological traversal accumulates
these contributions once each. The scalar engine resets reachable gradients
on each backward call, making repeated differentiation reproducible.
""",
            """
from cml.neural import Value,MLPClassifier,mlp_loss_gradient
from cml.numerics import finite_gradient
x,y=Value(.7),Value(-.2)
shared=x*y
out=(shared+shared+x**2).tanh()+x.exp()+(y+2).log()
out.backward()
numeric=finite_gradient(lambda z:np.tanh(2*z[0]*z[1]+z[0]**2)+np.exp(z[0])+np.log(z[1]+2),[.7,-.2])
assert_allclose([x.grad,y.grad],numeric,atol=1e-8)
print("Output:",out.data,"autodiff:",[x.grad,y.grad],"finite differences:",numeric)
""",
        ),
        (
            "2. Matrix backpropagation",
            r"""
The network computes $H=\tanh(XW_1+b_1)$ and $z=HW_2+b_2$.
For binary cross-entropy, $\partial L/\partial z=(\sigma(z)-y)/n$.
Propagate this through the output matrix and the derivative $1-H^2$ of tanh.
Checking every parameter on a tiny example catches transposes and scaling errors.
""",
            """
X=rng.normal(size=(6,2)); y=np.array([0,1,0,1,0,1])
parameters=(rng.normal(size=(2,3)),rng.normal(size=3),rng.normal(size=3),np.array(.1))
flat=np.concatenate([p.ravel() for p in parameters])
def unpack(z): return z[:6].reshape(2,3),z[6:9],z[9:12],z[12]
numeric=finite_gradient(lambda z:mlp_loss_gradient(unpack(z),X,y)[0],flat)
loss,gradients=mlp_loss_gradient(parameters,X,y)
analytic=np.concatenate([g.ravel() for g in gradients])
assert_allclose(analytic,numeric,atol=1e-8)
print("Maximum gradient discrepancy:",np.max(abs(analytic-numeric)))
""",
        ),
        (
            "3. Learn a nonlinear decision boundary",
            r"""
Hidden nonlinear units let the model represent boundaries unavailable to a
single linear separator. Split before fitting, train on one partition, and
measure the other. The shown loss is training loss; it does not automatically
predict held-out performance.
""",
            """
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
X,y=make_moons(300,noise=.1,random_state=42)
A,B,ya,yb=train_test_split(X,y,test_size=.3,stratify=y,random_state=42)
model=MLPClassifier(hidden=16,steps=3000,seed=42).fit(A,ya)
accuracy=np.mean(model.predict(B)==yb)
print("Held-out accuracy:",accuracy)
assert accuracy>.9
plt.plot(model.loss_history_); plt.xlabel("Update"); plt.ylabel("Training binary cross-entropy"); plt.show()
""",
        ),
        (
            "4. Visualize what was learned",
            r"""
The contour is a model decision boundary, not an explanation of how the data
were generated. Behavior far from training observations is extrapolation.
""",
            """
xx,yy=np.meshgrid(np.linspace(-1.5,2.5,100),np.linspace(-1,1.6,100))
p=model.predict_proba(np.column_stack([xx.ravel(),yy.ravel()]))[:,1].reshape(xx.shape)
plt.contourf(xx,yy,p,levels=np.linspace(0,1,11),cmap="RdBu",alpha=.5)
plt.scatter(B[:,0],B[:,1],c=yb,cmap="RdBu",edgecolor="black",s=20)
plt.xlabel("Feature 1"); plt.ylabel("Feature 2"); plt.show()
""",
        ),
    ],
    "The scalar engine handles a small operation set and first derivatives only. The MLP is binary, full-batch, one-hidden-layer training with a fixed learning rate. It has no minibatches, adaptive optimizer, regularization, checkpointing, or general tensor autodiff.",
    "1. Introduce a sign error in one gradient and observe the check fail.\n2. Compare hidden widths 2, 8, and 32 using a validation split.\n3. Implement a ReLU operation and discuss its derivative at zero.",
    "neural",
)

chapter(
    15,
    "case_tracking",
    "Case study: tracking from noisy measurements",
    r"""
**Question:** can a motion model improve a noisy position sensor?

This case combines linear algebra, stochastic observations, and Kalman filtering.
We know the true trajectory because we simulate it, so both estimation error and
interval behavior can be inspected. The case is deliberately simple enough to
understand every matrix.
""",
    [
        (
            "1. Define the state and transition",
            r"""
State is position and velocity. With unit time steps, $F=[[1,1],[0,1]]$.
The observation matrix $H=[1,0]$ measures position only. Small process covariance
allows model uncertainty, while observation variance 4 describes sensor noise.
The initial state is defined before the first transition at t=1.
""",
            """
from cml.experiments import tracking
from cml.timeseries import kalman_filter
F=np.array([[1.,1.],[0.,1.]])
H=np.array([[1.,0.]])
print("One-step position/velocity:",F@np.array([0,.5]))
result=tracking(seed=42)
assert_allclose(result["truth"],.5*result["time"])
""",
        ),
        (
            "2. Verify the reusable experiment",
            """
Run the filter explicitly using the case's observations. Agreement with the
experiment function prevents a notebook-specific implementation from drifting
away from the package.
""",
            """
means,cov=kalman_filter(result["observations"][:,None],F,H,np.diag([.001,.001]),[[4]],[0,0],np.diag([4,1]))
assert_allclose(means[:,0],result["estimate"])
assert_allclose(np.sqrt(cov[:,0,0]),result["std"])
print("Raw RMSE:",result["raw_rmse"],"filtered RMSE:",result["filtered_rmse"])
assert result["filtered_rmse"]<result["raw_rmse"]
""",
        ),
        (
            "3. Visualize error and uncertainty",
            r"""
The shaded interval is a pointwise model-conditional interval for position.
A single path's coverage is descriptive, not a validation of nominal repeated
coverage. The initial transient also differs from steady operation.
""",
            """
t=result["time"]; estimate=result["estimate"]; std=result["std"]
plt.scatter(t,result["observations"],s=10,alpha=.35,label="Measurements")
plt.fill_between(t,estimate-1.96*std,estimate+1.96*std,alpha=.2)
plt.plot(t,result["truth"],label="Truth"); plt.plot(t,estimate,label="Estimate")
plt.xlabel("Time"); plt.ylabel("Position"); plt.legend(); plt.show()
coverage=np.mean(abs(estimate-result["truth"])<=1.96*std)
print("Descriptive pointwise coverage on this path:",coverage)
""",
        ),
        (
            "4. Challenge the motion assumption",
            """
A sudden change in velocity violates a constant-velocity model. Compare how
process covariance affects adaptation: trusting the model too strongly produces
lag; trusting it too little lets observation noise dominate.
""",
            """
truth=.5*t+.8*np.maximum(t-50,0)
observations=truth+np.random.default_rng(42).normal(0,2,len(t))
for process_variance in [.00001,.1]:
    m,_=kalman_filter(observations[:,None],F,H,np.eye(2)*process_variance,[[4]],[0,0],np.diag([4,1]))
    plt.plot(t,m[:,0]-truth,label=f"Q diagonal={process_variance}")
plt.xlabel("Time"); plt.ylabel("Position error"); plt.legend(); plt.show()
""",
        ),
    ],
    "This is a simulated one-dimensional tracking problem. It does not validate a real sensor. Model mismatch, correlated sensor noise, and nonlinear dynamics can invalidate the Gaussian filter assumptions.",
    "1. Insert missing observations and inspect uncertainty growth.\n2. Evaluate error over 30 seeds.\n3. Add acceleration to the state and derive a new transition matrix.",
    "experiments",
)

chapter(
    16,
    "case_parameter_estimation",
    "Case study: infer a physical parameter",
    r"""
**Question:** what decay rate generated noisy observations of a dynamical system?

We combine differential equations, optimization, statistical modeling, and
identifiability. The forward model is $y'=-ky$ with known $y(0)=1$.
The unknown parameter k is positive. Synthetic observations let us compare the
estimated value with the generating value.
""",
    [
        (
            "1. A forward model becomes an inverse problem",
            r"""
Given k, integrating the ODE predicts observations. In the inverse problem, we
choose k to make those predictions agree with data. Independent Gaussian errors
with constant known variance make least squares equivalent to maximum likelihood.
""",
            """
from cml.experiments import parameter_estimation
from cml.calculus import solve_ode
result=parameter_estimation(seed=42)
t=result["time"]; observed=result["observations"]
print("Generating rate:",result["true_rate"],"estimated:",result["estimated_rate"])
assert abs(result["estimated_rate"]-result["true_rate"])<.04
""",
        ),
        (
            "2. Independently check the ODE calculation",
            r"""
This particular system has an analytic solution, $y(t)=e^{-kt}$.
Compare the numerical forward model against it before attributing differences
from observations to noise or a wrong parameter.
""",
            """
k=result["estimated_rate"]
numerical=solve_ode(lambda t,y:-k*y,[1.],t)[:,0]
analytic=np.exp(-k*t)
assert_allclose(numerical,analytic,atol=2e-7)
assert_allclose(numerical,result["prediction"])
plt.scatter(t,observed,s=15,label="Measurements"); plt.plot(t,numerical,label="Fitted ODE")
plt.xlabel("Time"); plt.ylabel("State"); plt.legend(); plt.show()
""",
        ),
        (
            "3. Inspect the objective, not just its minimizer",
            r"""
The sum-of-squares profile shows how much worse nearby parameters fit.
A sharp optimum suggests greater local information than a flat region under
the assumed model. The approximate likelihood-ratio interval below uses a
chi-square cutoff, known noise sigma, and a finite grid; it is illustrative,
not an exact finite-sample confidence interval.
""",
            """
from scipy.stats import chi2
delta=(result["sse"]-np.sum((numerical-observed)**2))/result["noise_sigma"]**2
inside=delta<=chi2.ppf(.95,df=1)
assert inside.any()
print("Approximate grid profile interval:",result["rate_grid"][inside][[0,-1]])
plt.plot(result["rate_grid"],delta); plt.axhline(chi2.ppf(.95,1),color="orange",label="95% asymptotic cutoff")
plt.xlabel("Decay rate"); plt.ylabel("Likelihood-ratio statistic"); plt.legend(); plt.show()
""",
        ),
        (
            "4. Residuals are a model diagnostic",
            """
Systematic residual structure suggests a missing mechanism or inappropriate
noise assumptions. A good-looking fitted curve alone does not establish that
the physical model is correct or that its parameters are uniquely identifiable.
""",
            """
residual=observed-numerical
plt.scatter(t,residual); plt.axhline(0,color="black"); plt.xlabel("Time"); plt.ylabel("Residual"); plt.show()
print("Residual standard deviation:",residual.std(ddof=1))
""",
        ),
    ],
    "Only one parameter and a known initial state are fitted. The synthetic noise is IID Gaussian. Discretization error, unknown noise, competing mechanisms, and sparse observations complicate real parameter estimation.",
    "1. Fit only early observations and compare the objective profile.\n2. Treat the initial state as a second unknown.\n3. Repeat with a deliberately coarse Euler solver and measure parameter bias.",
    "experiments",
)

chapter(
    17,
    "case_resource_allocation",
    "Case study: allocate a limited resource",
    r"""
**Question:** which projects should receive a fixed resource budget?

We compare indivisible 0/1 decisions with a fractional relaxation. The case
connects dynamic programming, linear programming, feasibility, and sensitivity
analysis. An optimum is conditional on the chosen costs, values, and constraints.
""",
    [
        (
            "1. Specify variables before selecting a solver",
            r"""
Let $x_i\in\{0,1\}$ indicate selecting item i. Maximize $\sum_i v_i x_i$
subject to $\sum_i w_i x_i\le C$. The LP relaxation replaces the discrete
domain with $0\le x_i\le1$. SciPy minimizes, so we negate values.
""",
            """
from cml.experiments import resource_allocation
from cml.discrete import knapsack
from scipy.optimize import linprog
result=resource_allocation()
w,v,C=result["weights"],result["values"],result["capacity"]
print("Weights:",w,"values:",v,"budget:",C)
lp=linprog(-v,A_ub=w[None],b_ub=[C],bounds=(0,1),method="highs")
assert lp.success
assert w@lp.x<=C+1e-9
""",
        ),
        (
            "2. Compare feasible sets",
            r"""
Every integer solution is feasible for the relaxation, so the fractional
maximum is an upper bound on the integer maximum. A fractional solution may
be impossible to implement when projects are indivisible. Rounding it is not
guaranteed to preserve either feasibility or optimality.
""",
            """
integer,selected=knapsack(w,v,C)
assert_allclose(integer,result["integer_value"])
assert -lp.fun>=integer-1e-10
print("Fractional choices:",lp.x,"value:",-lp.fun)
print("Integer choices:",selected,"value:",integer,"integrality gap:",-lp.fun-integer)
""",
        ),
        (
            "3. The value of one more unit of budget",
            r"""
The integer optimum forms a stepwise frontier. A budget increase can have no
benefit until it enables a useful combination. LP shadow prices describe local
sensitivity of the relaxation and do not directly describe the discrete frontier.
""",
            """
plt.step(result["capacities"],result["frontier"],where="post")
plt.xlabel("Budget"); plt.ylabel("Best integer value"); plt.show()
assert np.all(np.diff(result["frontier"])>=0)
print("Maximization relaxation marginal (local):",-lp.ineqlin.marginals[0])
""",
        ),
        (
            "4. Verify the decision itself",
            """
Recompute resource use and objective from the selected items. This independent
check is simple but valuable: a solver status alone does not catch a mistaken
formulation, objective sign, unit conversion, or interpretation of a fractional choice.
""",
            """
selection=np.zeros(len(w)); selection[selected]=1
print("Resource used:",w@selection,"value obtained:",v@selection)
assert w@selection<=C
assert v@selection==integer
""",
        ),
    ],
    "Values and resource costs are deterministic inputs. This case does not model fairness, uncertainty, dependencies between projects, or strategic behavior. General LP uses SciPy/HiGHS; integer knapsack is custom dynamic programming.",
    "1. Add a mandatory project and reformulate the remaining capacity.\n2. Add uncertainty in item values and compare decisions across scenarios.\n3. Construct a case where rounding the LP solution fails.",
    "experiments",
)

chapter(
    18,
    "case_classifier_evaluation",
    "Case study: investigate an unreliable classifier",
    r"""
**Question:** is a poor score caused by the model family, irrelevant features,
irreducible noise, or evaluation design?

We generate a nonlinear classification problem with known structure and then
investigate it with controlled comparisons. This case combines preprocessing,
supervised learning, probability scoring, and bootstrap uncertainty.
""",
    [
        (
            "1. Make the data-generating process explicit",
            r"""
Four independent normal features are generated, but only the product of the
first two determines the class probability. Two features are irrelevant. Labels
are Bernoulli draws, so perfect accuracy is not expected even with the correct
probability model. Logistic regression on the raw features lacks the interaction.
""",
            """
from cml.experiments import classification
result=classification(seed=42)
print("Majority baseline:",result["majority_baseline"])
for name,metrics in result["metrics"].items(): print(name,metrics)
assert result["metrics"]["knn"]["accuracy"]>result["majority_baseline"]
""",
        ),
        (
            "2. Accuracy and probability quality answer different questions",
            r"""
Accuracy evaluates thresholded decisions. The Brier score averages $(p-y)^2$
and penalizes confidently wrong probability estimates. A low Brier score is
useful but does not alone establish calibration. Bootstrap intervals here are
conditional on the already fitted model and the particular train/test split.
""",
            """
names=list(result["metrics"])
accuracy=np.array([result["metrics"][n]["accuracy"] for n in names])
intervals=np.array([result["metrics"][n]["accuracy_interval"] for n in names])
plt.errorbar(names,accuracy,yerr=[accuracy-intervals[:,0],intervals[:,1]-accuracy],fmt="o",capsize=4)
plt.axhline(result["majority_baseline"],color="orange",label="Baseline")
plt.ylim(.3,1); plt.ylabel("Test accuracy and bootstrap interval"); plt.legend(); plt.show()
""",
        ),
        (
            "3. Test a structural hypothesis on training data",
            r"""
Adding the interaction $x_1x_2$ lets a linear logit represent the true model.
We evaluate that hypothesis using cross-validation confined to a training
partition. After choosing the representation, compare the fitted model on the
untouched test partition. The demonstration derives the interaction from the
known generator; discovering it after repeatedly inspecting test results would leak.
""",
            """
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import LogisticRegression
local=np.random.default_rng(12)
X=local.normal(size=(800,4)); y=(local.random(800)<1/(1+np.exp(-3*X[:,0]*X[:,1]))).astype(int)
A,B,ya,yb=train_test_split(X,y,test_size=.25,stratify=y,random_state=42)
baseline=make_pipeline(StandardScaler(),LogisticRegression())
interactions=make_pipeline(PolynomialFeatures(degree=2,interaction_only=True,include_bias=False),StandardScaler(),LogisticRegression())
cv=StratifiedKFold(5,shuffle=True,random_state=42)
for name,model in [("Raw",baseline),("Interactions",interactions)]:
    scores=cross_val_score(model,A,ya,cv=cv)
    model.fit(A,ya)
    print(name,"training CV:",scores.mean(),"test:",model.score(B,yb))
assert interactions.score(B,yb)>baseline.score(B,yb)
""",
        ),
        (
            "4. Inspect probabilities by bins",
            """
Compare average predicted probabilities with observed frequencies in coarse
bins. Each point can have substantial sampling error; empty bins are omitted.
This diagnostic does not turn an observational classifier into a causal model.
""",
            """
p=interactions.predict_proba(B)[:,1]
for lo in np.arange(0,1,.2):
    mask=(p>=lo)&(p<lo+.2)
    if mask.any(): plt.scatter(p[mask].mean(),yb[mask].mean(),s=mask.sum()*2)
plt.plot([0,1],[0,1],"k--"); plt.xlabel("Mean predicted probability"); plt.ylabel("Observed frequency"); plt.show()
""",
        ),
    ],
    "Synthetic IID data isolate mechanisms but cannot establish deployment performance. Test intervals omit training-set variability. The calibration plot is coarse. Real temporal or grouped data require splits that respect those dependencies.",
    "1. Increase irrelevant features and compare kNN degradation.\n2. Repeat the entire training process over several splits.\n3. Replace IID splitting with a temporal shift and inspect performance.",
    "experiments",
)

chapter(
    19,
    "case_queue_capacity",
    "Case study: service capacity under uncertainty",
    r"""
**Question:** how much does faster service reduce customer waiting?

We connect exponential distributions, event-driven simulation, analytical queue
theory, and replication-based uncertainty. This is a model of a single server,
not a forecast of a particular real service operation.
""",
    [
        (
            "1. Simulate arrival and departure events",
            r"""
For customer i, service starts at the later of its arrival and the previous
departure. Waiting time is start minus arrival. Exponential interarrival and
service times give an M/M/1 queue. Stability requires $\lambda<\mu$.
""",
            """
from cml.stochastic import mm1_queue
from cml.experiments import queue_capacity
simulation=mm1_queue(.8,1.2,customers=10000,warmup=1000,seed=42)
assert np.all(simulation["waiting"]>=0)
assert np.all(simulation["departure"]>=simulation["arrival"])
print("Mean wait:",simulation["waiting"].mean(),"mean sojourn:",simulation["sojourn"].mean())
""",
        ),
        (
            "2. Use theory as a simulation check",
            r"""
In steady state, mean queue waiting time is
$W_q=\lambda/[\mu(\mu-\lambda)]$, and mean total time is
$W=1/(\mu-\lambda)$. The simulation starts empty, so early customers are
unrepresentative. Warmup reduces initialization bias but is not a proof that
the remaining run is stationary.
""",
            """
arrival,service=.8,1.2
print("Theoretical Wq:",arrival/(service*(service-arrival)))
print("Theoretical W:",1/(service-arrival))
result=queue_capacity(seed=42)
assert_allclose(result["mean_wait"],result["theory_wait"],rtol=.2,atol=.08)
""",
        ),
        (
            "3. Use independent replications for uncertainty",
            r"""
Consecutive waits share queue congestion and are correlated. Treating every
customer as independent understates uncertainty. We run eight independently
seeded simulations at each service rate and estimate standard error across
replication means. With only eight replications, intervals are approximate.
""",
            """
from scipy.stats import t as student_t
half=student_t.ppf(.975,7)*result["replication_se"]
plt.errorbar(result["service_rates"],result["mean_wait"],yerr=half,fmt="o",capsize=4,label="Simulation replications")
plt.plot(result["service_rates"],result["theory_wait"],label="Steady-state theory")
plt.xlabel("Service rate"); plt.ylabel("Mean queue waiting time"); plt.legend(); plt.show()
print("Means:",result["mean_wait"],"replication SE:",result["replication_se"])
""",
        ),
        (
            "4. Translate waiting into a decision",
            """
If service capacity costs money, minimizing waiting alone is incomplete.
Choose explicit relative units for capacity cost and waiting cost, then inspect
how that choice changes the best tested rate. These illustrative costs are
assumptions, not empirical business values.
""",
            """
capacity_cost=2*result["service_rates"]
waiting_cost=result["mean_wait"]
total=capacity_cost+waiting_cost
best=np.argmin(total)
print("Illustrative costs:",total,"best tested rate:",result["service_rates"][best])
assert np.isfinite(total).all()
""",
        ),
    ],
    "Single server, FCFS, infinite waiting room, Poisson arrivals, exponential service, and stationary rates are assumed. Near saturation, warmup and run length need much more care. Eight replications illustrate uncertainty, not a universal precision standard.",
    "1. Increase arrival rate toward service rate and inspect variability.\n2. Compare multiple warmup lengths.\n3. Change service-time distribution and explain why M/M/1 theory no longer applies.",
    "experiments",
)

chapter(
    20,
    "case_bandit_decisions",
    "Case study: learning which action to choose",
    r"""
**Question:** how do exploration strategies behave across repeated experiments?

This case joins Bayesian updating, sequential decision-making, simulation, and
careful comparison. A single lucky reward trace is not enough to rank methods.
We compare distributions of cumulative pseudo-regret over twenty runs.
""",
    [
        (
            "1. Establish the benchmark",
            r"""
The simulated arm probabilities are known to the evaluator but hidden from the
learner. Choosing the best arm every time gives zero pseudo-regret. Uniform
random choice has expected per-step regret $p_* - \mathrm{mean}(p)$.
""",
            """
from cml.experiments import bandit_comparison
result=bandit_comparison(seed=42)
p=np.array(result["probabilities"])
uniform_regret=result["steps"]*(p.max()-p.mean())
print("Uniform random expected cumulative pseudo-regret:",uniform_regret)
""",
        ),
        (
            "2. Compare learning trajectories",
            """
Average each strategy's trajectory over the repeated runs. The same seed labels
do not imply identical random rewards across strategies: their actions and RNG
consumption differ. The comparison here is descriptive across simulated runs,
not a paired-randomness significance test.
""",
            """
for name,metrics in result["results"].items():
    plt.plot(metrics["mean_curve"],label=name)
    assert metrics["final_mean"]<uniform_regret
plt.xlabel("Decision"); plt.ylabel("Mean cumulative pseudo-regret"); plt.legend(); plt.show()
""",
        ),
        (
            "3. Look at the distribution of outcomes",
            """
Means can hide unstable behavior. Plot each run's final regret and report
its spread. A ranking depends on horizon, reward gaps, exploration settings,
and the assumed stationary Bernoulli environment.
""",
            """
names=list(result["results"])
for i,name in enumerate(names):
    final=result["results"][name]["final_regret"]
    plt.scatter(np.full(len(final),i),final,alpha=.6)
    print(name,"mean:",final.mean(),"10/50/90%:",np.quantile(final,[.1,.5,.9]))
plt.xticks(range(len(names)),names); plt.ylabel("Final pseudo-regret per run"); plt.show()
""",
        ),
        (
            "4. Separate learned beliefs from rewards",
            r"""
For Thompson sampling with Beta(1,1) priors, observing s successes and f
failures gives Beta$(1+s,1+f)$. The distribution expresses uncertainty in an
arm's success probability. It is different from the Bernoulli distribution
of the next realized reward.
""",
            """
from scipy.stats import beta
x=np.linspace(.001,.999,300)
for successes,failures in [(3,2),(30,20)]:
    plt.plot(x,beta.pdf(x,1+successes,1+failures),label=f"{successes+failures} observations")
plt.xlabel("Arm success probability"); plt.ylabel("Posterior density"); plt.legend(); plt.show()
""",
        ),
    ],
    "The environment is stationary, rewards are Bernoulli, and actions have no delayed state effects. This experiment is not sufficient to select a policy for nonstationary, constrained, or safety-critical deployment. Twenty repeats provide an illustrative distribution.",
    "1. Reduce the gap between the best two arms.\n2. Change the horizon and compare rankings.\n3. Make rewards nonstationary and investigate why accumulated counts become problematic.",
    "experiments",
)


if __name__ == "__main__":
    import json

    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "notebook_catalog.json").write_text(
        json.dumps(CATALOG, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Generated {len(CATALOG)} notebooks in {NOTEBOOKS}")
