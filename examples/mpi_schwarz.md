# One-layer Schwarz for scalar MPI systems

Include `amgcl/mpi/schwarz.hpp`. The optional preconditioner accepts a
row-distributed square real builtin CSR matrix with matching row and column
ownership and an explicit diagonal. Use valid global column numbers and
combine duplicate columns before setup. A shared distributed matrix must
still have host assembly data. Construction moves that matrix to the backend.

    using B = amgcl::backend::builtin<double>;
    using S = amgcl::mpi::schwarz<B>;
    S::params p;
    p.strength = 0.5;
    p.restricted = true;
    S P(comm, std::tie(local_rows, ptr, col, val), p);
    auto result = bicgstab(P.system_matrix(), P, rhs, x);

The default strength of zero selects all nonzero off-rank couplings one
edge away from owned rows. A positive fraction up to one admits a ghost
column j if an owned row i has |a_ij| at least that fraction of the maximum
absolute off-diagonal entry in row i. This test considers local and remote
entries. It is directed, so the send and receive sets may differ. Setting
overlap=false uses only owned rows and gives a block ILU(0) control.

Setup exchanges the selected full rows once, removes entries outside the
extended principal submatrix and builds a local ILU(0) in global index
order. The selection changes the preconditioner only. Each application
imports the selected RHS values. Restricted additive Schwarz (default)
keeps only the owned part of the local answer. Setting restricted=false
also sends ghost corrections back to their owners, summing all contributions
without multiplicity weighting. The latter adds a reverse exchange.

Use GMRES or BiCGStab. Restriction generally breaks symmetry even with SPD
operators. The additive mode also has no guarantee of SPD ILU factors.
The local parameters configure the existing ILU(0) factorization and
triangular solver. Its direct apply path does not scale by relaxation
damping. Each subdomain needs a valid local factorization. All ranks must
enter setup and apply in the same order. Reuse P across solves with the
same matrix but do not issue concurrent applications on one communicator.
This implementation uses host buffers and ordinary MPI counts.

## Verification

    mpicxx -std=c++17 -O1 -fopenmp -I. tests/test_mpi_schwarz.cpp -o schwarz_test
    OMP_NUM_THREADS=1 mpiexec -n 4 ./schwarz_test

The test compares all six overlap and restriction combinations against
independent Thomas solves on a nonsymmetric tridiagonal system. The chosen
weak left edge and strong right edge test nonreciprocal communication.
It checks in-place application, empty ranks, imported row counts and the
true residual of a BiCGStab solve. Output columns are ranks, overlap mode
(0 local, 1 full, 2 selective), restricted flag, iterations, relative
residual and elapsed setup plus solve seconds excluding the operator check.
The small correctness test does not establish large-grid performance.
