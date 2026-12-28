#include <amgcl/solver/pressure_tuner.hpp>
#include <cmath>
#include <iostream>

#include <amgcl/io/mm.hpp>
int main(int argc, char **argv) {
    const bool reuse = argc == 3 && std::string(argv[2]) == "--reuse";
    const bool solvers = argc == 3 && std::string(argv[2]) == "--coarse-solvers";
    const bool unique = argc == 3 && std::string(argv[2]) == "--unique-solvers";
    const bool thresholds = solvers || (argc == 3 && std::string(argv[2]) == "--thresholds");
    const bool skip = unique || (argc == 3 && std::string(argv[2]) == "--unique-thresholds");
    const bool cycles = argc == 3 && std::string(argv[2]) == "--cycles";
    const bool shared = argc == 3 && std::string(argv[2]) == "--shared-cycles";
    const bool corrections = argc == 3 && std::string(argv[2]) == "--corrections";
    const bool combined = argc == 3 && std::string(argv[2]) == "--shared-corrections";
    const bool drop = argc == 3 && std::string(argv[2]) == "--drop-1pct";
    if(argc != 2 && !drop && !corrections && !combined && !reuse && !cycles && !shared && !thresholds && !skip) return 2;
    using tune = amgcl::solver::pressure_tuner;
    using M = tune::matrix;
    amgcl::io::mm_reader mm(argv[1]);
    if(!mm.rows() || mm.rows()!=mm.cols()) return 2;
    const ptrdiff_t N=mm.rows();
    std::vector<ptrdiff_t> p,c;
    std::vector<double> v,x(N),r(N),b(N);
    mm(p,c,v);
    for(ptrdiff_t i=0;i<N;i++) x[i]=1+std::sin(.013*i);
    M A(N,N,p,c,v);
    amgcl::backend::spmv(1.,A,x,0.,b);

    tune::options o;
    o.rhs_count=10;
    o.reuse_smoothing_trials=reuse;
    o.maxiter=600;
    o.restart=50;
    o.candidates={
        {amgcl::cycle_kind::standard,1,500,true,0,true,false},
        {amgcl::cycle_kind::standard,1,500,true,0,true,true}
    };
    if (thresholds || skip) {
        o.deduplicate_thresholds=skip;
        o.candidates[1]=o.candidates[0];
        o.candidates[1].coarse_enough=512;
        if (solvers || unique) {
            auto smoother=o.candidates[1];
            smoother.direct=false;
            o.candidates.push_back(smoother);
        }
    }
    if (cycles || shared) {
        o.reuse_cycle_trials=shared;
        o.candidates.resize(1);
        for (auto kind : {amgcl::cycle_kind::kappa, amgcl::cycle_kind::krylov}) {
            auto next=o.candidates.front();
            next.cycle=kind;
            o.candidates.push_back(next);
        }
    }
    if (corrections || combined) {
        o.reuse_cycle_trials=combined;
        o.deduplicate_corrections=combined;
        auto k=o.candidates.front();
        k.cycle=amgcl::cycle_kind::krylov;
        o.candidates.clear();
        for (double tol : {0.0,0.25,0.75}) {
            k.correction_tolerance=tol;
            o.candidates.push_back(k);
        }
    }
    if (drop) {
        o.candidates.resize(1);
        o.candidates[0].drop=0.01f;
    }
    const auto start=tune::clock::now();
    tune T(A,b,o);

    for (const auto &t : T.trials) {
        std::cout << t.config.cycle << " " << t.config.sweeps << " " << t.config.direct
                  << " " << t.config.extra_coarse << " " << t.config.drop << " " << t.stats.levels
                  << " " << t.stats.transfer_nnz << " " << t.stats.dropped
                  << " " << t.complexity << " " << t.iterations << " " << t.residual
                  << " " << t.setup << " " << t.solve << " " << t.rejection << std::endl;
    }
    if (thresholds || skip)
        std::cout<<"bounds "<<T.trials[0].stats.last_rows<<" "<<T.trials[0].stats.min_fine_rows
                 <<" duplicate "<<T.trials[1].duplicate<<std::endl;
    if ((solvers || unique) && T.trials[2].duplicate) return 8;
    if ((shared || combined) && (!T.trials[1].reused || !T.trials[2].reused)) return 7;
    if (reuse && !T.trials[1].reused) return 6;
    std::fill(b.begin(),b.end(),1.);
    unsigned used=0;
    const double rel = T.solve_with_iterations(b,x,used);
    amgcl::backend::residual(b,A,x,r);
    const double true_rel = std::sqrt(amgcl::backend::inner_product(r,r) / N);
    std::cout << "best " << T.best << " calibration " << T.calibration
              << " second rhs " << true_rel << " total "
              << std::chrono::duration<double>(tune::clock::now()-start).count() << std::endl;
    if (combined || corrections)
        std::cout<<"iterations "<<used<<" duplicates "<<T.trials[1].duplicate<<" "
                 <<T.trials[2].duplicate<<std::endl;
    if (!(rel <= o.tolerance && true_rel <= o.tolerance)) return 5;

}
