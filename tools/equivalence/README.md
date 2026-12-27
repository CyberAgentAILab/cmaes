# Equivalence check

This check detects bitwise differences in the observed optimization trajectories of the base
branch and a pull request. Both implementations run independently under the same environment,
with the same benchmark configuration and random seed.

While the generated reports are publicly accessible, the equivalence check should only be triggered by the development team. Contributors do not need to run this check for their PRs.

## Usage

After **Run tests and linters** and **Run examples** (if triggered) pass for the PR commit,
review the changes and add an `equivalence:<algorithm>` label on the PR page.
Only users trusted to run this check should have permission to add these labels.

| Label | Algorithm |
|---|---|
| `equivalence:CMA` | CMA |
| `equivalence:CMAwM` | CMAwM |
| `equivalence:CatCMAwM` | CatCMAwM |

The report is available in the workflow summary. A successful run means the comparison
completed; check the report for equivalence. Creating or updating a PR does not trigger
this check, even if the label is already present. To test a new commit, review it, wait for
its tests to pass, then remove and re-add the label.

To add a new algorithm, add its benchmark module and the corresponding repository label.

## Scenarios

All scenarios use seed 0, an initial step size of 2, the identity matrix as the initial
covariance matrix, and the default population size. Each run terminates when `should_stop()`
returns `True` or reaches the iteration limit. CMA and CMAwM use five dimensions, a population
size of 8, and a limit of 500 iterations.

### CMA

The initial mean is `(3, 3, 3, 3, 3)` in every scenario.

| Scenario | Objective | Bounds | `n_max_resampling` |
|---|---|---|---|
| Sphere | Sphere | Unbounded | Default |
| Bounded Sphere | Sphere | [-5, 5] in each dimension | 1 |
| Ellipsoid | Ellipsoid | Unbounded | Default |
| Bounded Ellipsoid | Ellipsoid | [-5, 5] in each dimension | 1 |

### CMAwM

The first two coordinates are unbounded continuous variables and the last three are discrete
variables with unit steps. The initial mean is `(3, 3, 0.5, 0.5, 0.5)` for binary variables
and `(5, 5, 5, 5, 5)` for integer variables.

| Scenario | Continuous variables | Discrete variables |
|---|---|---|
| SphereOneMax | Sphere | {0, 1} |
| SphereInt | Sphere over all five coordinates | Integers in [-10, 10] |
| EllipsoidOneMax | Ellipsoid | {0, 1} |
| EllipsoidInt | Ellipsoid over all five coordinates | Integers in [-10, 10] |

### CatCMAwM

There are two continuous, two integer, and two categorical variables, with five categories
per categorical variable. All scenarios use an initial Gaussian mean of `(3, 3, 2, 2)`, a
uniform initial categorical distribution, a population size of 9, and a limit of 1000 iterations.

| Scenario | Continuous bounds | Integer variables | Categorical Number |
|---|---|---|---|
| SphereIntCOM | Unbounded | Integers in [-3, 3] | 5 |
| Bounded SphereIntCOM | [-5, 5] | Integers in [-3, 3] | 5 |
| EllipsoidIntCLO | Unbounded | Integers in [-3, 3] | 5 |
| Bounded EllipsoidIntCLO | [-5, 5] | Integers in [-3, 3] | 5 |

Sphere and Ellipsoid are applied to the combined continuous and integer coordinates.

## Report

The following arrays are compared:

| Algorithm | Observed arrays |
|---|---|
| CMA | `x`, `mean`, `eigenvalues` |
| CMAwM | `x_for_eval`, `x_for_tell`, `mean`, `eigenvalues` |
| CatCMAwM | `x`, `z`, `c`, `v_raw`, `mean`, `eigenvalues`, `q_1`, `q_2` |

The eigenvalues are sorted in ascending order and computed from `sigma**2 * C` for CMA
and `sigma**2 * A @ C @ A.T` for CMAwM and CatCMAwM. For CatCMAwM, `v_raw` contains the
Gaussian samples before clipping and discretization, and `q_1` and `q_2` are the categorical
probability vectors.

The table contains one row per scenario, one column per observed array, and the stopping
iterations of the base and PR. A check mark means all values in the common iterations are
bitwise identical. A cross followed by an iteration number in parentheses denotes the first
bitwise mismatch. The overall result also accounts for termination.

### Error charts and data

One chart is displayed for each scenario and observed array, with one line per coordinate
(or sorted eigenvalue index). For candidate arrays, each line shows the maximum absolute
error across the population for that coordinate at each iteration. For CatCMAwM, categorical
candidates are recorded as one-hot arrays. Each categorical variable has one line showing
0 if all candidates match bitwise and 1 otherwise.

The workflow uploads the following files as a single artifact:

- `base.npz`, `pr.npz`: all recorded values before error calculation, including individual
  candidates, with their original dtype.
- `environment.txt`: commit hashes and execution environment.

Treat PR-generated artifacts as untrusted data. Load NPZ files with `allow_pickle=False`.
