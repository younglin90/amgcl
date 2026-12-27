import unittest
from pressure_regression import compare, parse, main
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch


class RegressionTests(unittest.TestCase):
    rss = "AMGCL_RSS_KIB 100000\n"
    line = "/tmp/path with space.mtx 1 11 7e-9 0.3 0.1 0.02 200"

    @patch.dict(os.environ)
    @patch("pressure_regression.os.sched_getaffinity", return_value={0, 1, 2, 3})
    def test_thread_count(self, _):
        def sample(*args):
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "2")
            return dict(seconds=1., iterations=2, rss_kib=100)
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "run.json"
            argv = ["regression", "old", "new", "grid", str(report), "--ranks", "2", "--threads"]
            with patch("sys.argv", argv + ["2"]), patch("pressure_regression.run", sample):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(), 0)
            self.assertEqual(json.loads(report.read_text())["omp_threads"], 2)
            for count in ("0", "3"):
                with patch("sys.argv", argv + [count]), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        main()
                self.assertEqual(error.exception.code, 2)

    def test_mpi_max_rss(self):
        s = parse(self.line, self.rss + "AMGCL_RSS_KIB 234567", 2)
        self.assertEqual(s["rss_kib"], 234567)
        self.assertEqual(s["iterations"], 11)
        self.assertEqual(s["seconds"], .3)

    def test_invalid_outputs(self):
        for old, new in (("7e-9", "nan"), ("7e-9", "1.1e-8"), ("7e-9", "-1"),
                         (" 11 ", " 301 "), ("0.3", "inf"), ("0.3", "0")):
            with self.assertRaises(ValueError):
                parse(self.line.replace(old, new), self.rss, 1)
        with self.assertRaises(ValueError):
            parse(self.line, self.rss, 2)
        with self.assertRaises(ValueError):
            parse("0 1 1e-9 .1 .1", self.rss, 0)

    def test_cpu_median(self):
        result = parse("0 10 1e-9 1 1\n1 9 1e-9 20 20\n2 10 1e-9 2 2", self.rss, 0)
        self.assertEqual(result["seconds"], 2)

    def pairs(self, times, **changes):
        base = dict(seconds=1, iterations=50, rss_kib=100000)
        return [(dict(base), dict(base, seconds=t, **changes)) for t in times]

    def test_consistent_regression(self):
        s = compare(self.pairs([1.3]*6, iterations=54, rss_kib=130000))
        self.assertEqual(set(s["failures"]), {"seconds", "rss_kib", "iterations"})

    def test_steal_guard(self):
        pairs = self.pairs([1.] * 6, peak_steal=.05)
        for a, b in pairs:
            a['peak_steal'] = 0
        self.assertEqual(compare(pairs, .05)['timing'], 'within_budget')
        pairs[2][1]['peak_steal'] = .051
        pairs[3][0]['peak_steal'] = None
        report = compare(pairs, .05)
        self.assertEqual(report['timing'], 'inconclusive')
        self.assertEqual((report['missing_steal'], report['high_steal']), (1, 1))
        self.assertEqual(compare(pairs)['timing'], 'within_budget')
        for a, b in pairs:
            b['seconds'] = 1.5
        self.assertEqual(compare(pairs, .05)['failures'], ['seconds'])

    @patch.dict(os.environ)
    @patch("pressure_regression.os.sched_getaffinity", return_value={1, 3, 5, 8, 9})
    def test_strict_local_placement(self, _):
        def sample(binary, matrix, ranks, groups):
            self.assertEqual(groups, [[1, 3], [5, 8]])
            return dict(seconds=1., iterations=2, rss_kib=100, peak_steal=.1)
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "run.json"
            argv = ["regression", "old", "new", "grid", str(report), "--ranks", "2",
                    "--threads", "2", "--max-steal", ".05"]
            for extra, code in (([], 0), (["--require-conclusive"], 1)):
                with patch("sys.argv", argv + extra), patch("pressure_regression.run", sample):
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(main(), code)
                result = json.loads(report.read_text())
                self.assertEqual(result["summary"]["high_steal"], 12)
                self.assertEqual(len(result["pairs"]), 6)
            for invalid in ("-0.1", "nan", "1.5"):
                with patch("sys.argv", argv[:-1]+[invalid]), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        main()

    @patch.dict(os.environ)
    def test_driver_failures(self):
        # Exercise the real Linux supervisor, parser, exit status and report
        # writer with synthetic CPU output. No wall-clock sleeps are needed.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, new, report = root / "old", root / "new", root / "run.json"

            def driver(path, it=10, residual="1e-9", seconds=1):
                path.write_text("#!/bin/sh\n" + "".join(
                    f"echo {i} {it} {residual} {seconds} 0.1\n" for i in range(3)))
                path.chmod(0o700)

            driver(old)
            argv = ["regression", str(old), str(new), "grid", str(report)]
            with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                driver(new, it=20, seconds=1.5)
                self.assertEqual(main(), 1)
                data = json.loads(report.read_text())
                self.assertEqual(len(data["pairs"]), 6)
                self.assertIn("iterations", data["summary"]["failures"])
                self.assertIn("seconds", data["summary"]["failures"])
                driver(new, residual="1.1e-8")
                with self.assertRaisesRegex(ValueError, "invalid solve"):
                    main()
                data = json.loads(report.read_text())
                self.assertIn("invalid solve", data["error"])
                self.assertNotIn("summary", data)
                self.assertEqual(data["pairs"], [])

    def test_noise(self):
        self.assertEqual(compare(self.pairs([1]*5+[10]))["timing"], "within_budget")
        for times in ([.5, 2]*3, [1]*2 + [1.3]*4):
            s = compare(self.pairs(times, rss_kib=150000))
            self.assertEqual(s["timing"], "inconclusive")
            self.assertEqual(s["failures"], ["rss_kib"])
        with self.assertRaises(ValueError):
            compare(self.pairs([1]*2))


if __name__ == "__main__":
    unittest.main()
