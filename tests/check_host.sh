#!/usr/bin/env bash
# Run from the source root. Set MPICXX to include MPI headers in the check.
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
flags=(-I. -std=c++17 -fopenmp -DAMGCL_NO_BOOST)
check_header() {
    printf '#include <amgcl/%s.hpp>\n' "$2" |
        "$1" "${flags[@]}" -x c++ -fsyntax-only -
}
for header in solver/{verified,cfd_session,pressure,bicgstab} backend/{host_operator,builtin,fused} \
        preconditioner/{cpr,pressure_commutator} io/mm online_solver initial_guess \
        adaptive_solver amg relaxation/ilu0; do
    check_header "${CXX:-g++}" "$header"
done
if [[ -n "${MPICXX:-}" ]]; then
    for header in mpi/{read_partitioned,hierarchical_inner_product,solver/pipelined_cg,partition/merge,distributed_matrix,amg,inner_product}; do
        check_header "$MPICXX" "$header"
    done
fi
"${CXX:-g++}" "${flags[@]}" -O1 -fsanitize="${SANITIZERS:-address,undefined}" \
    -fno-sanitize-recover=all tests/test_host_paths.cpp -o "$work/check"
for threads in 1 4 8; do OMP_NUM_THREADS=$threads "$work/check"; done
