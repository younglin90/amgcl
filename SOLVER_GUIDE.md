# Choosing a solver

[한국어](SOLVER_GUIDE.ko.md)

This guide helps to pick the settings for a given kind of problem, including the
options that were added in this fork. Find your case in the first table, copy
the setting, and check the [cautions](#cautions) that apply to it.

The recommendations come from tests on generated matrices, mostly with up to 2
million unknowns, on a 4-core machine with AVX-512. Treat them as a starting point, and
[compare two or three settings on your own matrix](#trying-the-settings-on-your-matrix).

## Find your case

| Problem | Solver | Coarsening | Relaxation | Details |
|---|---|---|---|---|
| Diffusion, pressure Poisson equation | CG | smoothed aggregation | SPAI0 | [1](#1-diffusion-and-pressure-poisson-equation) |
| Same, stretched cells or jumps in the coefficients | CG | `line_aggregation`, or `classical` | `line`, SPAI0, Chebyshev | [2](#2-stretched-cells-and-jumps-in-the-coefficients) |
| Linear elasticity | CG | smoothed aggregation with rigid body modes | ILU0 | [3](#3-linear-elasticity) |
| Convection-diffusion, transport, momentum | BiCGStab | `lair` | SPAI0 | [4](#4-convection-and-diffusion) |
| Several right-hand sides with the same matrix | as for one, or `multi_bicgstab` | as for one | as for one | [5](#5-several-right-hand-sides) |
| Time steps, nonlinear iterations | any | any | any | [6](#6-sequences-of-systems) |
| Velocity and pressure in one matrix | BiCGStab or FGMRES | Schur pressure correction, or `pressure_transform` | ILU0 | [7](#7-coupled-systems) |
| Multiphase flow in porous media | BiCGStab | `cpr_drs`, or `cptr` | ILU0 | [7](#7-coupled-systems) |
| Several MPI processes | as above | as above | as above | [8](#8-mpi) |
| GPU | as above | as above | SPAI0, multicolor DILU | [9](#9-gpu) |

If you do not know what the matrix is: a symmetric positive definite one goes to
case 1, and anything else to case 4.

## The program

All of the examples below replace the marked part of this program. It takes a
matrix in the CSR format.

```cpp
#include <iostream>
#include <tuple>
#include <vector>

#include <amgcl/backend/builtin_sell.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/cg.hpp>

// The solver works in double precision. The preconditioner stores its matrices
// with 16 bits per value, which takes less memory and time.
typedef amgcl::backend::builtin_sell<double>     SBackend;
typedef amgcl::backend::builtin_sell_bf16<float> PBackend;

// --- Replace from here ---
typedef amgcl::make_solver<
    amgcl::amg<
        PBackend,
        amgcl::coarsening::smoothed_aggregation,
        amgcl::relaxation::spai0
        >,
    amgcl::solver::cg<SBackend>
    > Solver;

void setup(Solver::params &prm) {
    prm.precond.coarsening.aggr.parallel = true;
}
// --- to here ---

// The vector x holds the initial approximation, and then the solution.
bool solve_system(
        ptrdiff_t n,
        const std::vector<ptrdiff_t> &ptr,
        const std::vector<ptrdiff_t> &col,
        const std::vector<double>    &val,
        const std::vector<double>    &rhs,
        std::vector<double>          &x)
{
    auto A = std::tie(n, ptr, col, val);

    Solver::params prm;
    prm.solver.tol     = 1e-8;
    prm.solver.maxiter = 200;
    setup(prm);

    Solver solve(A, prm);

    // The preconditioner only has a rounded matrix, so pass the exact one.
    SBackend::matrix As(A);

    size_t iters;
    double error;
    std::tie(iters, error) = solve(As, rhs, x);

    std::cout << iters << " iterations, residual " << error << std::endl;
    return error <= prm.solver.tol;
}
```

Compile with `-O3 -fopenmp`. ILU0 also gains from `-march=native`.

### Runtime parameters

The same settings may be chosen at run time. Use this in place of the marked
part. The rest of the program does not change, except for the type of `prm`:

```cpp
#include <boost/property_tree/ptree.hpp>
#include <amgcl/preconditioner/runtime.hpp>
#include <amgcl/coarsening/runtime.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/solver/runtime.hpp>

typedef amgcl::make_solver<
    amgcl::runtime::preconditioner<PBackend>,
    amgcl::runtime::solver::wrapper<SBackend>
    > Solver;

boost::property_tree::ptree prm;
prm.put("solver.tol", 1e-8);
prm.put("solver.maxiter", 200);
prm.put("solver.type", "cg");
prm.put("precond.coarsening.type", "smoothed_aggregation");
prm.put("precond.coarsening.aggr.parallel", true);
prm.put("precond.relax.type", "spai0");

Solver solve(A, prm);
```

Each case below lists its parameters in the `name=value` form, one `prm.put()`
for each. A misspelled name gives a warning in the standard error stream, and the
solver goes on without it.

### Trying the settings on your matrix

The `solver_sell` example takes a matrix and a right-hand side in the
MatrixMarket format, and the parameters in the same form. It prints the
iterations and the time of the setup and of the solution:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAMGCL_BUILD_EXAMPLES=ON
cmake --build build --target solver_sell
./build/examples/solver_sell -A A.mtx -f b.mtx -p solver.type=cg precond.relax.type=spai0
```

It uses double precision for the preconditioner too, so the program above is
faster.

## Settings

### 1. Diffusion and pressure Poisson equation

The program above, as it is.

```
solver.type=cg
precond.coarsening.type=smoothed_aggregation
precond.coarsening.aggr.parallel=true
precond.relax.type=spai0
```

The parallel aggregation makes the setup shorter on uniform and unstructured
grids. Turn it off when the cells are strongly stretched.

For a pure Neumann problem, where the pressure is defined up to a constant, make
sure that the sum of the right-hand side is zero.

### 2. Stretched cells and jumps in the coefficients

Case 1 needs more iterations here, but it is still a good choice when there is only
stretching or only jumps. Change it for these matrices:

| Matrix | Change |
|---|---|
| Strongly stretched cells, finite volumes | `line_aggregation` with the `line` relaxation, below. It took 16 to 43% less time than the best of the other settings on five grids, and the same time on the sixth one |
| Same with MPI | Same settings, with `builtin_sell<float>` as well. With four processes it took 8 to 58% less time than the best of the other settings on five grids, and the same time on the sixth one. Give the strength of the connections to the partitioner as the weights of the edges, so that the lines are not cut. When many of them are cut there is no gain |
| Stretched cells together with jumps | `line_aggregation`, or `classical` coarsening, below. Prefer `classical` when the matrix is scaled by its diagonal |
| Hexahedral finite elements on flat cells | Chebyshev relaxation: `degree=2`, `optimal=true`, `l1=true`, and `precond.coarsening.aggr.eps_signed=0.32` |

The variables are joined into lines in the direction of the strongest connections,
and each of the lines is solved directly. Note the backend of the preconditioner:
it is not `builtin_sell_bf16`.

```cpp
#include <amgcl/coarsening/line_aggregation.hpp>
#include <amgcl/relaxation/line.hpp>

typedef amgcl::make_solver<
    amgcl::amg<
        amgcl::backend::builtin_sell<float>,
        amgcl::coarsening::line_aggregation,
        amgcl::relaxation::line
        >,
    amgcl::solver::cg<SBackend>
    > Solver;

void setup(Solver::params &prm) {}
```

```
solver.type=cg
precond.coarsening.type=line_aggregation
precond.relax.type=line
```

Without stretched cells the result is the same as in case 1.

The classical coarsening:

```cpp
#include <amgcl/coarsening/classical.hpp>

typedef amgcl::make_solver<
    amgcl::amg<
        PBackend,
        amgcl::coarsening::classical,
        amgcl::relaxation::spai0
        >,
    amgcl::solver::cg<SBackend>
    > Solver;

void setup(Solver::params &prm) {
    prm.precond.coarsening.max_elements = 2;
}
```

```
solver.type=cg
precond.coarsening.type=classical
precond.coarsening.max_elements=2
precond.relax.type=spai0
```

The Chebyshev relaxation for the finite elements:

```cpp
#include <amgcl/relaxation/chebyshev.hpp>

typedef amgcl::make_solver<
    amgcl::amg<
        PBackend,
        amgcl::coarsening::smoothed_aggregation,
        amgcl::relaxation::chebyshev
        >,
    amgcl::solver::cg<SBackend>
    > Solver;

void setup(Solver::params &prm) {
    prm.precond.coarsening.aggr.eps_signed = 0.32f;
    prm.precond.relax.degree  = 2;
    prm.precond.relax.optimal = true;
    prm.precond.relax.l1      = true;
}
```

```
solver.type=cg
precond.coarsening.type=smoothed_aggregation
precond.coarsening.aggr.eps_signed=0.32
precond.relax.type=chebyshev
precond.relax.degree=2
precond.relax.optimal=true
precond.relax.l1=true
```

Do not use ILU0 with `builtin_sell_bf16` on strongly stretched grids, see the
[cautions](#cautions).

### 3. Linear elasticity

Smoothed aggregation needs the rigid body modes, which are found from the
coordinates of the nodes. The unknowns are ordered by nodes: x, y, z of the first
node, then of the second one, and so on. `coords` has the coordinates in the same
order.

```cpp
#include <amgcl/coarsening/rigid_body_modes.hpp>
#include <amgcl/relaxation/ilu0.hpp>

typedef amgcl::make_solver<
    amgcl::amg<
        amgcl::backend::builtin<float>,
        amgcl::coarsening::smoothed_aggregation,
        amgcl::relaxation::ilu0
        >,
    amgcl::solver::cg<SBackend>
    > Solver;

std::vector<double> coords; // x, y, z for each of the nodes

void setup(Solver::params &prm) {
    auto &c = prm.precond.coarsening;
    c.aggr.eps_strong = 0;
    c.aggr.block_size = 3;
    c.nullspace.cols  = amgcl::coarsening::rigid_body_modes(3, coords, c.nullspace.B);
}
```

With the runtime interface pass the modes `B` found by the same function:

```cpp
std::vector<double> B;
int modes = amgcl::coarsening::rigid_body_modes(3, coords, B);

prm.put("solver.type", "cg");
prm.put("precond.relax.type", "ilu0");
prm.put("precond.coarsening.aggr.eps_strong", 0);
prm.put("precond.coarsening.aggr.block_size", 3);
prm.put("precond.coarsening.nullspace.cols", modes);
prm.put("precond.coarsening.nullspace.rows", n);
prm.put("precond.coarsening.nullspace.B", &B[0]);
```

Without the coordinates use Chebyshev relaxation:
`precond.relax.type=chebyshev`, `degree=4`, `kind=4`, `optimal=true`, `l1=true`.

SPAI0, the default of the runtime interface, also converges here, but takes about
four times as many iterations as ILU0. Keep its default `precond.relax.l1_limit=1.9`:
without the limit the preconditioner may not be positive definite, as CG needs. The
same holds for `damped_jacobi` with its default damping of 0.72. Set
`precond.relax.damping=0.5` for it.

### 4. Convection and diffusion

The choice depends on the cell Peclet number Pe = |u| h / D, where u is the
velocity, h is the size of the cell, and D is the diffusion coefficient.

| Pe and the grid | Setting |
|---|---|
| Up to about 1 | Case 1 with `bicgstab` in place of `cg` |
| About 2 and more | `lair`, below |
| Up to about 10, strongly stretched cells | ILU0 with `line_aggregation` in place of `smoothed_aggregation`, or `lair`. Try both: in the tests with Pe of 10 the lines took 19% less time in one case, and the same time in the other |
| Finite elements with SUPG | ILU0 with `precond.coarsening.aggr.eps_strong=0`. `lair` needs `one_point=true` here |
| Several strongly coupled unknowns per cell | ILU0 with block values. With strongly stretched cells use `line_aggregation` in place of `smoothed_aggregation`, which took 14 to 19% less time |

**`lair` with SPAI0.** In the tests with uniform and tetrahedral grids and Pe of 10
and more it took 26 to 52% less time than smoothed aggregation with ILU0.

`rebuild()` keeps the restriction, which depends on the velocity. It is enough
while the velocity changes little. Make a new setup when the number of iterations
grows, or let `adaptive_solver` from [case 6](#6-sequences-of-systems) decide.

```cpp
#include <amgcl/coarsening/lair.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/bicgstab.hpp>

typedef amgcl::make_solver<
    amgcl::amg<
        PBackend,
        amgcl::coarsening::lair,
        amgcl::relaxation::spai0
        >,
    amgcl::solver::bicgstab<SBackend>
    > Solver;

void setup(Solver::params &prm) {
    prm.precond.coarsening.drop_r    = 0.05f;
    prm.precond.coarsening.drop_a    = 0.01f;
    prm.precond.coarsening.one_point = true;
    prm.precond.coarse_enough        = 500;
}
```

```
solver.type=bicgstab
precond.coarsening.type=lair
precond.coarsening.drop_r=0.05
precond.coarsening.drop_a=0.01
precond.coarsening.one_point=true
precond.coarse_enough=500
precond.relax.type=spai0
```

**Smoothed aggregation with ILU0.** Note the backend of the preconditioner: it is
not `builtin_sell_bf16`.

```cpp
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/bicgstab.hpp>

typedef amgcl::make_solver<
    amgcl::amg<
        amgcl::backend::builtin_sell<float>,
        amgcl::coarsening::smoothed_aggregation,
        amgcl::relaxation::ilu0
        >,
    amgcl::solver::bicgstab<SBackend>
    > Solver;

void setup(Solver::params &prm) {
    prm.precond.npre = 0;
    // prm.precond.coarsening.aggr.eps_strong = 0; // finite elements with SUPG
}
```

```
solver.type=bicgstab
precond.coarsening.type=smoothed_aggregation
precond.relax.type=ilu0
precond.npre=0
```

**Block values.** This is for the systems with several unknowns per cell and full
blocks, such as the pressure and three velocity components of an artificial
compressibility solver. The unknowns are ordered by cells. With a small time step
(CFL of 10 or less) a single-level ILU0 or SPAI0 is enough.

```cpp
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/make_block_solver.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/bicgstab.hpp>

typedef amgcl::static_matrix<double, 4, 4> block;
typedef amgcl::static_matrix<float,  4, 4> block_float;

typedef amgcl::backend::builtin_sell<block>       SBackend;
typedef amgcl::backend::builtin_sell<block_float> PBackend;

typedef amgcl::make_block_solver<
    amgcl::amg<
        PBackend,
        amgcl::coarsening::smoothed_aggregation,
        amgcl::relaxation::ilu0
        >,
    amgcl::solver::bicgstab<SBackend>
    > Solver;

prm.precond.npre = 0;

Solver solve(A, prm);
amgcl::backend::builtin<block>::matrix Ab(amgcl::adapter::block_matrix<block>(A));
SBackend::matrix As(Ab);
std::tie(iters, error) = solve(As, rhs, x);
```

### 5. Several right-hand sides

The equations for the velocity components in a segregated solver have the same
matrix. Set up the preconditioner once, and use it for all of them. With the `lair`
setting from [case 4](#4-convection-and-diffusion) or with case 1 this is enough:
separate solutions were as fast as the simultaneous ones, or faster.

Solve the systems at once when you use ILU0. This takes about 2 times less time
than separate solutions with ILU0 for three or four right-hand sides, and 3 times
less for eight.

```cpp
#include <amgcl/backend/builtin_multi.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/multi_bicgstab.hpp>

const int K = 3; // Number of the right-hand sides

typedef amgcl::backend::builtin_multi<double, K, int> SBackend;
typedef amgcl::backend::builtin_multi<float,  K, int> PBackend;

typedef amgcl::make_solver<
    amgcl::amg<
        PBackend,
        amgcl::coarsening::smoothed_aggregation,
        amgcl::relaxation::ilu0
        >,
    amgcl::solver::multi_bicgstab<SBackend>
    > Solver;

Solver solve(A);
SBackend::matrix As(A);

// f[i](k) is the element i of the right-hand side k.
std::vector<amgcl::static_matrix<double, 1, K>> f(n), x(n);

std::tie(iters, error) = solve(As, f, x); // error is the largest one
```

Use `multi_cg` for symmetric matrices. See
[docs/components/multi_rhs.rst](docs/components/multi_rhs.rst).

### 6. Sequences of systems

For time steps and nonlinear iterations there are three independent savings. They
work with any of the solvers here.

**A better initial approximation** from the previous solutions. This pays off when
the solution is smooth in time.

**Rebuild instead of a new setup**, when the values of the matrix change and the
positions of the nonzeros do not. The transfer operators are reused.

```cpp
#include <amgcl/initial_guess.hpp>

prm.precond.allow_rebuild = true;
Solver solve(A, prm);

amgcl::initial_guess<SBackend> guess(n);
std::shared_ptr<SBackend::matrix> As;

for(int step = 0; step < nsteps; ++step) {
    // Update the values of A and f here.
    amgcl::backend::update_matrix<SBackend>(As, A);
    if (step > 0) solve.precond().rebuild(A);

    guess(*As, f, x);                           // sets x
    std::tie(iters, error) = solve(*As, f, x);
    guess.update(x);                            // remembers x
}
```

`update_matrix` changes the values of a `builtin_sell` matrix in place instead of
making a new copy. The CUDA and HIP backends do that with
`bprm.reuse_pattern = true`. The other backends make a copy.

Do not rebuild when the matrix has not changed. After a large change, such as in
the first steps, a new setup gives fewer iterations.

**An automatic choice** between keeping, rebuilding, and setting up again, from the
measured times. The initial approximation is included. Try this first for time
stepping:

```cpp
#include <amgcl/adaptive_solver.hpp>

amgcl::adaptive_solver<Solver>::params prm;
prm.solver.precond.allow_rebuild = true;
prm.solver.precond.coarse_enough = 1000;
prm.guess.M = 4;                                // number of the previous solutions to use
prm.guess.symmetric = true;                     // only for symmetric positive definite matrices
amgcl::adaptive_solver<Solver> solve(prm);

for(int step = 0; step < nsteps; ++step) {
    // Update the values of A and f here.
    std::tie(iters, error) = solve(A, f, x);    // the initial x is only used in the first step
}
```

Use `coarse_enough=1000` instead of the default 3000 when the hierarchy is rebuilt
often: the direct factorization of the coarsest matrix gets shorter. The time per step
was up to two times shorter with less than 400 thousand rows, and the same in larger
problems.

After many rebuilds the old transfer operators may be too bad for the solver to
converge. This happened with `lair` and strong convection. `adaptive_solver` then
makes a new setup and continues the solution.

**Newton iterations.** The tolerance of the linear systems follows the convergence
of the nonlinear residual. This takes fewer linear iterations, and the number of the
Newton iterations stays about the same:

```cpp
#include <amgcl/forcing_term.hpp>

amgcl::forcing_term eta;                        // a new one in each time step
for(int k = 0; k < 50; ++k) {
    // Find the residual F and the Jacobian J here.
    if (norm(F) <= target) break;

    solve.tolerance(eta(norm(F), target));      // solve is an amgcl::adaptive_solver
    std::fill(dx.begin(), dx.end(), 0.0);
    solve(J, F, dx);
    // Update the solution here.
}
```

Leave `guess.M` at zero here: the corrections are not similar to each other.

`amgcl::online_solver` goes further and chooses between several complete
configurations. It pays off when the best one changes during the run, and costs
10 to 20% when one configuration is always the best. See
[examples/online_solver.cpp](examples/online_solver.cpp).

### 7. Coupled systems

| System | Preconditioner |
|---|---|
| Compressible flow, or any flow with a small or moderate time step | `schur_pressure_correction` with the parameters below. The default values take 3 to 6 times longer |
| Stationary incompressible flow, or a very large time step. The pressure block may be empty | `pressure_transform` |
| Multiphase flow in porous media | `cpr_drs` |
| Same, with strong heat conduction | `cptr`. Do not use it when the temperature is mostly advected: it diverges |
| Zeros on the diagonal and the pressure unknowns are not known, or nothing else converges | `multilevel_ilu` |

All of them except for `multilevel_ilu` have versions for MPI.

**Schur pressure correction.** `pmask` is not zero for the pressure unknowns, in any
order. All of the other unknowns go to the velocity block.

```cpp
#include <amgcl/preconditioner/schur_pressure_correction.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/solver/preonly.hpp>

typedef amgcl::backend::builtin<double> Backend;

typedef amgcl::make_solver<
    amgcl::preconditioner::schur_pressure_correction<
        amgcl::make_solver< // velocity
            amgcl::relaxation::as_preconditioner<Backend, amgcl::relaxation::ilu0>,
            amgcl::solver::preonly<Backend>
            >,
        amgcl::make_solver< // pressure
            amgcl::amg<
                Backend,
                amgcl::coarsening::smoothed_aggregation,
                amgcl::relaxation::spai0
                >,
            amgcl::solver::preonly<Backend>
            >
        >,
    amgcl::solver::bicgstab<Backend>
    > Solver;

std::vector<char> pmask;

void setup(Solver::params &prm) {
    prm.precond.pmask        = pmask;
    prm.precond.type         = 2;
    prm.precond.adjust_p     = 2;
    prm.precond.approx_schur = true;
    prm.precond.simplec_dia  = false;
}
```

```
precond.type=2
precond.adjust_p=2
precond.approx_schur=true
precond.simplec_dia=false
precond.usolver.solver.type=preonly
precond.usolver.precond.class=relaxation
precond.usolver.precond.type=ilu0
precond.psolver.solver.type=preonly
solver.type=bicgstab
```

[examples/schur_pressure_correction.cpp](examples/schur_pressure_correction.cpp)
takes these parameters with your matrix. The option `-m '%0:4'` marks each fourth
unknown, starting from the first one, as the pressure.

With a single precision backend, `amgcl::backend::builtin<float>`, in both of the
nested solvers the solution takes about 10% less time. The outer solver keeps
`builtin<double>`, and has to get the original matrix: `solve(A, rhs, x)`.
Otherwise it uses the rounded matrix of the preconditioner.

**One AMG for the velocity and the pressure.** `kind` tells the velocity
components and the pressure apart, so that these are not mixed on the coarse
levels.

```cpp
#include <amgcl/preconditioner/pressure_transform.hpp>
#include <amgcl/coarsening/unknown_based.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/fgmres.hpp>

typedef amgcl::backend::builtin<double> Backend;

typedef amgcl::make_solver<
    amgcl::preconditioner::pressure_transform<
        amgcl::amg<
            Backend,
            amgcl::coarsening::unknown_based<
                amgcl::coarsening::smoothed_aggregation
                >::type,
            amgcl::relaxation::ilu0
            >
        >,
    amgcl::solver::fgmres<Backend>
    > Solver;

std::vector<char> pmask; // not zero for the pressure
std::vector<int>  kind;  // 0, 1, 2 for the velocity components, 3 for the pressure

void setup(Solver::params &prm) {
    prm.precond.pmask = pmask;
    prm.precond.precond.coarsening.kind = kind;
}
```

Use SPAI0 instead of ILU0 for the Taylor-Hood elements, where ILU0 fails. For the
finite volumes it is the other way around.

**Porous media.** The unknowns are ordered by cells, with the pressure first. For
`cptr` the temperature goes second.

```cpp
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/preconditioner/cpr_drs.hpp>
#include <amgcl/preconditioner/cptr.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/bicgstab.hpp>

typedef amgcl::static_matrix<double, 3, 3> block; // p, T, s
typedef amgcl::static_matrix<double, 3, 1> block_rhs;

typedef amgcl::backend::builtin<block>  Backend;
typedef amgcl::backend::builtin<double> PressureBackend;
typedef amgcl::backend::builtin<amgcl::static_matrix<double, 2, 2>> ThermalBackend;

typedef amgcl::relaxation::as_preconditioner<Backend, amgcl::relaxation::ilu0> Global;

typedef amgcl::make_solver<
    amgcl::preconditioner::cpr_drs<
        amgcl::amg<
            PressureBackend,
            amgcl::coarsening::smoothed_aggregation,
            amgcl::relaxation::spai0
            >,
        Global
        >,
    amgcl::solver::bicgstab<Backend>
    > CPR;

// With strong heat conduction:
typedef amgcl::make_solver<
    amgcl::preconditioner::cptr<
        amgcl::amg<
            ThermalBackend,
            amgcl::coarsening::smoothed_aggregation,
            amgcl::relaxation::ilu0
            >,
        Global
        >,
    amgcl::solver::bicgstab<Backend>
    > CPTR;

CPR solve(amgcl::adapter::block_matrix<block>(A));

auto f = reinterpret_cast<const block_rhs*>(rhs.data());
auto y = reinterpret_cast<block_rhs*>(x.data());

std::tie(iters, error) = solve(
    amgcl::make_iterator_range(f, f + n / 3),
    amgcl::make_iterator_range(y, y + n / 3));
```

**The last resort.** The multilevel ILU does not need to know anything about the
unknowns. It is mostly serial, and takes 6 to 15 times longer than ILU0 for
ordinary finite volume matrices, so try the others first. A direct solver may be
faster for small and two-dimensional problems.

```cpp
#include <amgcl/preconditioner/multilevel_ilu.hpp>
#include <amgcl/solver/fgmres.hpp>

typedef amgcl::backend::builtin<double> Backend;

typedef amgcl::make_solver<
    amgcl::preconditioner::multilevel_ilu<Backend>,
    amgcl::solver::fgmres<Backend>
    > Solver;

void setup(Solver::params &prm) {
    prm.solver.M = 60;
    // prm.precond.fill = 10; // when the convergence is slow, 5 by default
}
```

### 8. MPI

The parameters are the same, with the classes from `amgcl/mpi`. See
[the tutorial](docs/tutorial/poisson3DbMPI.rst) for a complete program, or try the
parameters with `examples/mpi/mpi_solver.cpp`.

| Case | Change |
|---|---|
| ILU0 for convection, two or more processes | `precond.coarsening.aggr.mis2=true` |
| `lair` for strong convection | none |
| Many processes, or one setup for many solutions | `precond.relax.type=fsai` instead of ILU0: the iterations hardly depend on the number of processes |
| Global reductions take a large part of the time on many processes | `solver.type=sketched_gmres`, `solver.s_step=5`: one reduction per five iterations. The gain was only seen in a simulation of 64 processes |
| Diffusion | none. `aggr.parallel` is not available |
| `mpi::schur_pressure_correction` | none, the parameters of [case 7](#7-coupled-systems) hold. `pmask` describes the local unknowns |
| `mpi::pressure_transform` with `mpi::coarsening::unknown_based` | `precond.precond.coarsening.aggr.mis2=true`, `precond.precond.repart.min_per_proc=2000`. `pmask` and `kind` describe the local unknowns |
| `mpi::cptr` | none. All of the unknowns of a cell should be in the same process |

Check how the processes are bound to the cores when those also use OpenMP threads.
Open MPI may bind each process to a single core by default, and all threads of the
process then share that core. With one process and four threads on four cores the total
time was 3.1 s with the default binding, and 0.86 s when started as below (96^3,
convection).

```
OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=close mpirun --map-by slot:PE=4 --bind-to core -np 2 ./solver
```

`PE` is the number of cores per process, the same as `OMP_NUM_THREADS`.

### 9. GPU

> These options were only checked on a simulated GPU. Their speed on a real one
> is not known. [examples/gpu_options.md](examples/gpu_options.md) has the
> commands to measure it, and [GPU_EXPERIMENT.md](GPU_EXPERIMENT.md) the details.

| To avoid | Use |
|---|---|
| Waiting for the device after each kernel | macros `AMGCL_GPU_ASYNC_OPS`, `AMGCL_GPU_FUSED_OPS`, `AMGCL_GPU_CACHE_DESCRIPTORS` |
| Large matrices in the preconditioner | backend `device_sell<cuda<float>, device_bfloat16>` |
| Sequential triangular solves of ILU0 | `relaxation::multicolor_dilu`, a compile-time choice. Needs about twice the iterations of ILU0 with strong convection |
| Transfers for the coarsest level | backend `cuda<double, solver::device_dense<double>>`. May add iterations |
| Repeated analysis in `rebuild()` with ILU0 | `precond.relax.reuse_analysis=true`, CUDA 12.1 or later |
| Transfers and allocations in `rebuild()` when only the values change | `bprm.reuse_pattern = true` in the parameters of the backend |

The preconditioners of the coupled systems ([case 7](#7-coupled-systems)) also
work with these backends. The splitting of the matrix stays on the host.

## Cautions

| When | What happens | What to do |
|---|---|---|
| ILU0 or `line` relaxation with `builtin_sell_bf16`, strongly stretched cells | Many more iterations, or no convergence | Use `builtin_sell<float>` or `builtin<float>` for the preconditioner |
| `precond.cycle.type=krylov` with `bicgstabl` | The solver reports convergence, and the solution is wrong | Use `fgmres`, or `cg` with `solver.flexible=true` for symmetric matrices. With `solver.verify=true` the solver returns the true residual and tries to continue. This takes longer, and may stop before the tolerance is reached, so check the returned value |
| `precond.cycle.type=krylov` with `cg` | More iterations than necessary | Set `solver.flexible=true` |
| Not symmetric relaxation with `cg`, such as `npre=0` with Gauss-Seidel | Slow convergence, or none | Set `solver.flexible=true` |
| The values of the matrix are changed in place | The relaxation has its own copy, and keeps using the old values | Call `solve.precond().rebuild(A)` |
| `rebuild()` with the `builtin_sell` backends or MPI | An exception: `allow_rebuild is not set` | Set `precond.allow_rebuild=true` before the setup |
| `solve(f, x)` with `builtin_sell_bf16` | Does not compile, as the preconditioner has a rounded matrix | Pass the matrix: `solve(As, f, x)` |
| `damped_jacobi` with its default damping, or SPAI0 with `precond.relax.l1_limit=0`, for elasticity with `cg` | Hundreds of iterations, or no convergence | Use ILU0 or Chebyshev as in [case 3](#3-linear-elasticity). Otherwise set `precond.relax.damping=0.5` for `damped_jacobi`, and keep the default limit for SPAI0 |
| SPAI0 with `precond.relax.l1_limit=0` for hexahedral finite elements on flat cells | No convergence | Keep the default limit, or use Chebyshev as in [case 2](#2-stretched-cells-and-jumps-in-the-coefficients) |
| Unstructured grid with cells numbered in no particular order | Matrix products and ILU0 are slower than they could be | Renumber the cells once per grid, with `amgcl::adapter::reorder` or in the mesh generator. In the tests with tetrahedra it took about 20% less time |
| `lair` for diffusion | Slow, or no convergence | Use smoothed aggregation |
| `lair` with `one_point=false` for finite elements with SUPG | Slow, or no convergence | Set `one_point=true`, or use ILU0 as in [case 4](#4-convection-and-diffusion) |
| The preconditioner is kept for many time steps without `rebuild()` | No convergence when the coefficients change a lot | Call `rebuild()`, or use `adaptive_solver` |
| `rebuild()` with `lair` when the velocity has changed a lot | The iterations grow quickly, as the restriction is the old one | Make a new setup, or use `adaptive_solver` |
| More sweeps on the coarse levels (`npre=1,2`) with SPAI0 and convection | BiCGStab may diverge | Keep one sweep |
| `aggr.mis2=true` for diffusion | More iterations | Keep it off |
| `aggr.parallel=true` on strongly stretched grids | More iterations | Keep it off, or use `line_aggregation` |
| `line_aggregation` for stretched cells with SPAI0 | Many more iterations | Use `line` or ILU0 relaxation |
| ILU0 with MPI | The iterations grow with the number of processes | See [case 8](#8-mpi) |
| GPU options | Not timed on a real GPU | Measure first, see [case 9](#9-gpu) |

On 5- and 7-point grids ILU0 computes the residual together with the first
triangular solution, which is faster. This works with the `builtin` backend and
two or more threads, and not with `builtin_sell` or MPI. The vectorized
triangular solution works with all of them.

### When it does not converge

1. Check the sizes: `std::cout << solve.precond()` prints the levels. One level
   with many unknowns, or a very slow decrease, means that the coarsening does
   not suit the matrix.
2. Replace SPAI0 with ILU0, and `builtin_sell_bf16` with `builtin_sell<float>`.
3. Replace the backend of the preconditioner with `builtin<double>`.
4. Replace BiCGStab with `sketched_gmres`, `solver.M=100`. On a GPU use `fgmres`, `solver.M=60`.
5. Set `solver.verify=true` to see the true residual.
6. Try `multilevel_ilu` from [case 7](#7-coupled-systems), or a direct solver.

## Added options

All of these keep the previous results when they are off. The defaults are those
of `amgcl::amg` with the builtin backend.

### Automatic

| What | Notes |
|---|---|
| `precond.coarsening.aggr.symmetrize`, `true` | Aggregates for nonsymmetric matrices. Much faster with convection. Set to `false` for the old behaviour. May be slower for SUPG elements with SPAI0 |
| Setup with less memory | [examples/setup_memory.md](examples/setup_memory.md) |
| SELL matrices stored by diagonals | [examples/sell_diagonals.md](examples/sell_diagonals.md) |
| Vectorized ILU triangular solution | Two or more threads |
| Block orthogonalization in the distributed GMRES, FGMRES, LGMRES | For OpenMP set `solver.cgs2=true` |

### Backends

| Backend | Purpose | Helps | Does not help |
|---|---|---|---|
| `builtin_sell<T>` | Vectorized matrix products | SPAI0, Jacobi, Chebyshev | Few iterations per setup, as the matrices are copied |
| `builtin_sell_bf16<float>` | Same with 16-bit values, for the preconditioner only | SPAI0, with smoothed aggregation and `lair` | ILU0 and `line` on stretched grids |
| `builtin_multi<T, K>` | `K` right-hand sides at once | ILU0 | SPAI0 with less than eight right-hand sides |

### Coarsening, `precond.coarsening`

| Option | Default | Purpose | Helps | Does not help |
|---|---|---|---|---|
| `aggr.eps_signed` | 0 (off), try 0.32 | Strong connections by sign, as in the classical AMG | Hexahedral elements on flat cells | Tetrahedra |
| `aggr.mis2` | false | Larger aggregates | ILU0 for convection with MPI | Diffusion, elasticity |
| `aggr.parallel` | false | Parallel aggregation. No MPI | Setup for diffusion | Strongly stretched cells, small matrices |
| `distributed_lumping` | false | Keeps the sign of the diagonal in smoothed aggregation | A safeguard, rarely changes anything | |
| `type=line_aggregation` | | Smoothed aggregation with coarsening along the lines of strong connections | Strongly stretched cells, with `line` or ILU0 relaxation | Uniform grids, where nothing changes. Convection with MPI |
| `type=classical` | | Classical AMG with distance-two interpolation. Scalar values, no MPI | Stretching together with jumps | Plain diffusion |
| `aggressive_levels` | 0 | Smaller hierarchy with `classical` | Memory, some of the stretched grids | |
| `type=lair` | | Reduction-based AMG for convection | Pe of about 2 and more, see [case 4](#4-convection-and-diffusion) | Diffusion |
| `one_point` | false | Cheaper interpolation with `lair` | Convection, also with SUPG | Diffusion |
| `drop_r`, `drop_a` | 0, use 0.05 and 0.01 | Removes small elements with `lair` | Convection | Larger values |
| `dominance` | 0, try 0.1 | Better restriction with `lair` | Tetrahedra with strong convection | Structured grids |
| `type=quality_aggregation` | | Aggregation for the K-cycle | Large grids with strong convection | Diffusion |

### Cycle, `precond`

| Option | Default | Purpose | Helps | Does not help |
|---|---|---|---|---|
| `cycle.type` | standard | `krylov` (K-cycle) or `kappa` | Iterations grow slower with the grid | Small problems. See the cautions for the solvers |
| `npre`, `npost` | 1 | `npre=0` saves a sweep. May be lists: `1,2,4` for the first, second, and the other levels | `npre=0` with ILU0 and BiCGStab. Lists: stretched cells with SPAI0 in double precision | Lists: convection, or `builtin_sell_bf16` |
| `coarse_enough` | 3000 unknowns, try 500 | Size of the level that is solved directly | Setup of `lair`, 3 to 30% shorter | |

### Relaxation, `precond.relax`

| Option | Default | Purpose | Helps | Does not help |
|---|---|---|---|---|
| `l1_limit` | 1.9, and 0 (off) for block values | Keeps SPAI0 convergent for any symmetric positive definite matrix. Changes only the rows that need it. Set to 0 for the old behaviour | Hexahedral elements on flat cells, elasticity | Finite volumes: same iterations. Block values: more iterations |
| `optimal`, `l1` | false | Better Chebyshev polynomials. Use both with `degree=2` | Stretched cells, jumps, elasticity (`degree=4`, `kind=4`) | Convection |
| `type=line` | | Solves the problem along the lines of strong connections | Strongly stretched cells, with `line_aggregation` | Convection, where ILU0 is faster |
| `block_rows` | 0 (off), try 1024 | Chebyshev in a single pass over the matrix | Large 2D problems, one thread | Matrices that fit into the cache |
| `type=fsai` | | Approximate inverse, only uses matrix products | Many processes, one setup for many solutions | A single solution: the setup is longer |
| `solve.balanced` | false | Fewer barriers in the ILU triangular solution | One setup for many solutions | A single solution |
| `type=fc_jacobi` | | Relaxation for `lair`. Set `precond.npre=0` | Not faster than SPAI0 in the tests | Other coarsenings |

### Preconditioners for coupled systems

| Class | Purpose | See |
|---|---|---|
| `preconditioner::pressure_transform`, `coarsening::unknown_based` | One AMG for the velocity and the pressure | [Case 7](#7-coupled-systems) |
| `preconditioner::cptr` | CPR with two or more elliptic unknowns | [Case 7](#7-coupled-systems) |
| `preconditioner::multilevel_ilu` | Matrices with zeros on the diagonal | [Case 7](#7-coupled-systems) |
| `rebuild()` in `cpr`, `cpr_drs`, `cptr`, and `schur_pressure_correction` | New values in the same pattern. Set `allow_rebuild=true` for the nested AMG with MPI | [Case 6](#6-sequences-of-systems) |
| `pressure_residual=true` in `cpr` and `cpr_drs` | Replaces the product with the system matrix by one with the pressure equations only. 4 to 16% less time per iteration with 3 or 4 unknowns in a cell, and more memory. Not available with MPI | [Case 7](#7-coupled-systems) |

### Solvers

| Option | Default | Purpose | Helps | Does not help |
|---|---|---|---|---|
| `solver.verify` | false | Returns the true residual, and continues if it is too large. Runtime interface, or `solver::verified_solver<Solver>` | Any doubt in the result | |
| `solver.type=sketched_gmres` | | About the same iterations as FGMRES with less orthogonalization and memory, and one global reduction per iteration | Wherever `fgmres` or `gmres` was used, OpenMP and MPI | GPU backends (throws). When BiCGStab converges well, the time is about the same and it needs less memory |
| `solver.flexible` | false | CG with a changing or a not symmetric preconditioner | K-cycle, one-sided sweeps | Symmetric preconditioners |
| `solver.energy_norm` | false | CG stops by an estimate of the error in the energy norm | Finite elements | |
| `amgcl::initial_guess` | | Initial approximation from the previous solutions | Smooth time steps | Random changes |
| `amgcl::adaptive_solver` | | Chooses when to set up again | Slowly changing matrices | Large changes at each step |
| `amgcl::online_solver` | | Chooses between the configurations | Changing problems | One known best setting |

The options for real symmetric pressure systems (`solver/pressure.hpp`,
`solver/pressure_tuner.hpp`) are described in
[examples/pressure_auto.md](examples/pressure_auto.md) and
[examples/pressure_tuner.md](examples/pressure_tuner.md), and the ones for the
communication with MPI in [examples/mpi_transport.md](examples/mpi_transport.md)
and [examples/mpi_pipeline.md](examples/mpi_pipeline.md). For the measurements see
[examples/optimization_benchmarks.md](examples/optimization_benchmarks.md) and
[examples/optimization_progress.md](examples/optimization_progress.md).
