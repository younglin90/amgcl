#ifndef AMGCL_SETUP_SCHEDULE_HPP
#define AMGCL_SETUP_SCHEDULE_HPP

/*
The MIT License

Copyright (c) 2012-2022 Denis Demidov <dennis.demidov@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

/**
 * \file   amgcl/setup_schedule.hpp
 * \brief  Decides when to set up a preconditioner again in a sequence of solutions.
 */

#ifndef AMGCL_NO_BOOST
#  include <boost/property_tree/ptree.hpp>
#endif

#include <algorithm>
#include <cstddef>
#include <ostream>
#include <string>

#include <amgcl/util.hpp>

namespace amgcl {

/// What to do with the preconditioner before a solution.
namespace setup_action {
enum type {
    reuse,      ///< Use the preconditioner as it is.
    rebuild,    ///< Update the preconditioner, but keep the parts that are expensive to find.
    setup       ///< Complete setup.
};

inline std::ostream& operator<<(std::ostream &os, type a) {
    switch (a) {
        case reuse:
            return os << "reuse";
        case rebuild:
            return os << "rebuild";
        case setup:
            return os << "setup";
        default:
            return os << "???";
    }
}
} // namespace setup_action

/// Decides when to set up a preconditioner again in a sequence of solutions.
/**
 * The preconditioner gets worse when the matrix changes, and so the solutions
 * get more expensive. With the cost T of the setup and the costs t_1, t_2, ...
 * of the solutions since, the average cost of a solution is
 *
 *     c_m = (T + t_1 + ... + t_m) / m.
 *
 * If the costs do not decrease, then c_m decreases as long as t_m < c_{m-1},
 * and increases afterwards. So the preconditioner is renewed as soon as the
 * last solution was more expensive than the average before it. There are no
 * thresholds that depend on the problem or on the machine.
 *
 * It takes one solution too many to see that. The number of the solutions that
 * would have been the best is remembered and used for the next preconditioners,
 * and is checked again after 1, 2, 4, ... max_trust of those.
 *
 * There are two ways to renew the preconditioner. A rebuild is cheaper than a
 * setup, but the result may be worse. The rebuild is preferred as long as the
 * solutions after it are not more expensive than the average since the last
 * setup, the cost of that setup included. When the rebuild did not help, it is
 * left out for the next 1, 2, 4, ... max_trust renewals. There are at most
 * max_trust rebuilds in a row.
 *
 * The class does not know what is being solved, it only needs the costs:
 * \code
 * amgcl::setup_schedule plan;
 * for(;;) {
 *     auto action = plan.next();
 *     if (action != amgcl::setup_action::reuse) {
 *         // set up or rebuild the preconditioner
 *         plan.renewed(action, cost_of_setup);
 *     }
 *     // solve
 *     plan.solved(cost_of_solution);
 * }
 * \endcode
 * The decisions only depend on the costs, so the processes that share those
 * make the same decisions.
 */
class setup_schedule {
    public:
        struct params {
            /// Use the rebuild between the complete setups.
            bool rebuild;

            /// Renew the preconditioner after this number of solutions at the latest.
            /** The default value of zero means no limit. */
            size_t max_reuse;

            /// Limit for the number of the renewals that rely on the earlier observations.
            size_t max_trust;

            params() : rebuild(true), max_reuse(0), max_trust(16) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, rebuild),
                  AMGCL_PARAMS_IMPORT_VALUE(p, max_reuse),
                  AMGCL_PARAMS_IMPORT_VALUE(p, max_trust)
            {
                check_params(p, {"rebuild", "max_reuse", "max_trust"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, rebuild);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, max_reuse);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, max_trust);
            }
#endif
        } prm;

        explicit setup_schedule(const params &prm = params()) : prm(prm) { reset(); }

        /// Forget everything. The next action is a complete setup.
        void reset() {
            action = setup_action::setup;
            kind   = setup_action::setup;
            cycle  = series = average();
            before = 0;
            rebuilds = cycle_limit = 0;
            plan[0] = plan[1] = trust();
            skip = trust();
        }

        /// What to do before the next solution.
        setup_action::type next() const { return action; }

        /// The preconditioner was set up (or rebuilt) at the given cost.
        void renewed(setup_action::type what, double cost) {
            if (what == setup_action::reuse) return;

            kind   = what;
            before = series.count ? series.mean() : 0;
            cycle  = average();
            cycle.total = cost;

            if (what == setup_action::setup) {
                series   = average();
                rebuilds = 0;
            } else {
                ++rebuilds;
            }
            series.total += cost;

            trust &p = own_plan();
            cycle_limit = 0;
            if (p.value && p.left) {
                --p.left;
                cycle_limit = p.value;
            }

            action = setup_action::reuse;
        }

        /// The system was solved with the current preconditioner at the given cost.
        void solved(double cost) {
            const bool first = cycle.count == 0;
            const double last_cycle  = first ? 0 : cycle.mean();
            const double last_series = series.count ? series.mean() : 0;

            cycle.add(cost);
            series.add(cost);

            if (!first && cost > last_cycle) {
                own_plan().observed(cycle.count - 1, prm.max_trust);
                renew();
            } else if (kind == setup_action::rebuild && cost > last_series) {
                // The solution alone is more expensive than the average with
                // the setup and the rebuilds.
                renew();
            } else if (
                    (cycle_limit   && cycle.count >= cycle_limit) ||
                    (prm.max_reuse && cycle.count >= prm.max_reuse)
                    )
            {
                renew();
            }
        }

        /// The solution has failed at the given cost and has to be repeated.
        /** The next action is a complete setup. */
        void failed(double cost) {
            series.total += cost;
            if (cycle.count) own_plan().observed(cycle.count, prm.max_trust);
            action = setup_action::setup;
        }

        /// Number of the solutions with the current preconditioner.
        size_t age() const { return cycle.count; }

    private:
        struct average {
            double total;
            size_t count;

            average() : total(0), count(0) {}
            double mean() const { return total / count; }
            void add(double v) { total += v; ++count; }
        };

        // An observation, and how many times it is going to be used before it
        // is checked again.
        struct trust {
            size_t value, period, left;

            trust() : value(0), period(0), left(0) {}

            void observed(size_t v, size_t max_period) {
                period = v == value ? std::min(std::max<size_t>(1, 2 * period), max_period) : std::min<size_t>(1, max_period);
                value  = v;
                left   = period;
            }
        };

        setup_action::type action, kind;
        average cycle;      // since the last renewal
        average series;     // since the last complete setup
        double  before;     // average of the series before the last rebuild
        size_t  rebuilds;   // since the last complete setup
        size_t  cycle_limit;
        trust   plan[2];    // number of the solutions after a rebuild and after a setup
        trust   skip;       // the rebuild did not help

        trust& own_plan() { return plan[kind == setup_action::setup]; }

        // Choose the way to renew the preconditioner.
        void renew() {
            action = prm.rebuild ? setup_action::rebuild : setup_action::setup;

            if (kind == setup_action::rebuild) {
                // Is the last rebuild better than what was there before it?
                if (cycle.mean() > before) {
                    action = setup_action::setup;
                    if (rebuilds == 1) skip.observed(1, prm.max_trust);
                } else {
                    skip = trust();
                    if (rebuilds >= prm.max_trust) action = setup_action::setup;
                }
            } else if (skip.left) {
                --skip.left;
                action = setup_action::setup;
            }
        }
};

} // namespace amgcl

#endif
