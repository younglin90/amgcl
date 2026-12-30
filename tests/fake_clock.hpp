#ifndef TESTS_FAKE_CLOCK_HPP
#define TESTS_FAKE_CLOCK_HPP

#include <chrono>

// The time only goes when it is told to, so that the tests of the decisions
// made from the measured times do not depend on the load of the machine.
struct fake_clock {
    typedef std::chrono::microseconds            duration;
    typedef duration::rep                        rep;
    typedef duration::period                     period;
    typedef std::chrono::time_point<fake_clock>  time_point;

    static const bool is_steady = true;

    static time_point now() { return time_point(elapsed()); }

    static void advance(duration t) { elapsed() += t; }

    // An action always takes some time, even when it is not delayed.
    static void work(int milliseconds) {
        advance(std::chrono::milliseconds(milliseconds) + duration(10));
    }

    private:
        static duration &elapsed() { static duration t(0); return t; }
};

#endif
