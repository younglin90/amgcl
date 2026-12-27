// Unsteady convection-diffusion problem where the solver configuration is
// chosen from the measured solution times.
#include <cmath>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include <boost/program_options.hpp>
#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/preconditioner/runtime.hpp>
#include <amgcl/solver/runtime.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/online_solver.hpp>
#include <amgcl/profiler.hpp>

#include "convection_diffusion.hpp"

namespace amgcl { profiler<> prof; }

typedef amgcl::backend::builtin<double> Backend;

typedef amgcl::make_solver<
    amgcl::runtime::preconditioner<Backend>,
    amgcl::runtime::solver::wrapper<Backend>
    > Solver;

// Parameters given as "name=value" strings.
Solver::params config(const std::vector<std::string> &options, double tol) {
    boost::property_tree::ptree p;
    p.put("solver.type", "bicgstab");
    p.put("solver.tol", tol);
    for(const auto &o : options) amgcl::put(p, o);
    return p;
}

int main(int argc, char *argv[]) {
    namespace po = boost::program_options;
    po::options_description desc("Options");
    desc.add_options()
        ("help,h", "Show this help.")
        ("size,n",  po::value<int>()->default_value(64),    "Grid size.")
        ("steps,s", po::value<int>()->default_value(50),    "Number of time steps.")
        ("from",    po::value<double>()->default_value(1),    "Cell Peclet number at the beginning.")
        ("to",      po::value<double>()->default_value(1000), "Cell Peclet number at the end.")
        ("dt",      po::value<double>()->default_value(100),  "Time step.")
        ("tol",     po::value<double>()->default_value(1e-8), "Relative tolerance.")
        ("prm,p",   po::value<std::vector<std::string>>()->multitoken(),
         "Parameters of the choice, for example explore=0.05.")
        ;

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);

    if (vm.count("help")) {
        std::cout << desc << std::endl;
        return 0;
    }

    const int    m     = vm["size"].as<int>();
    const int    steps = vm["steps"].as<int>();
    const double dt    = vm["dt"].as<double>();
    const double tol   = vm["tol"].as<double>();

    // The first configuration should be the most reliable one.
    std::vector<Solver::params> configs = {
        config({"precond.class=amg", "precond.coarsening.type=smoothed_aggregation",
                "precond.coarsening.aggr.symmetrize=true", "precond.relax.type=ilu0"}, tol),
        config({"precond.class=amg", "precond.coarsening.type=smoothed_aggregation",
                "precond.coarsening.aggr.symmetrize=true", "precond.coarsening.aggr.mis2=true",
                "precond.relax.type=ilu0"}, tol),
        config({"precond.class=amg", "precond.coarsening.type=smoothed_aggregation",
                "precond.coarsening.aggr.symmetrize=true", "precond.relax.type=spai0"}, tol),
        config({"precond.class=relaxation", "precond.type=ilu0"}, tol)
    };

    boost::property_tree::ptree prm;
    if (vm.count("prm"))
        for(const std::string &v : vm["prm"].as<std::vector<std::string>>())
            amgcl::put(prm, v);

    amgcl::online_solver<Solver> solve(configs, prm);

    std::vector<ptrdiff_t> ptr, col;
    std::vector<double>    val, u, rhs;

    for(int step = 0; step < steps; ++step) {
        // (I / dt + A(t)) u = u_old / dt + 1
        const double s = steps > 1 ? double(step) / (steps - 1) : 0;
        const double peclet = vm["from"].as<double>() * std::pow(vm["to"].as<double>() / vm["from"].as<double>(), s);
        const ptrdiff_t n = convection_diffusion(m, peclet, true, ptr, col, val);

        u.resize(n, 0.0);
        rhs.resize(n);
        for(ptrdiff_t i = 0; i < n; ++i) {
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j)
                if (col[j] == i) val[j] += 1 / dt;
            rhs[i] = u[i] / dt + 1;
        }

        solve.setup(std::tie(n, ptr, col, val));

        size_t iters;
        double error;
        std::tie(iters, error) = solve(rhs, u);

        const auto &r = solve.last();
        std::cout << "step " << step << ": Pe " << peclet
            << ", configuration " << r.config << ", " << iters << " iterations, setup "
            << r.setup << " s, solve " << r.solve << " s";
        if (r.failures) std::cout << " (" << r.first << " has failed: " << r.error << ")";
        std::cout << std::endl;
    }
}
