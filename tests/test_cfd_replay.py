"""Run with python tests/test_cfd_replay.py /path/to/cfd_matrix_sequence."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from pressure_fvm import write

EXE = str(Path(sys.argv[1]).resolve()) if __name__ == "__main__" and len(sys.argv) == 2 else None


@unittest.skipUnless(EXE, "requires cfd_matrix_sequence executable")
class Replay(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)
        write(self.path / "A", (9, 9, 9), (1, 1, 1))
        a = (self.path / "A").read_text().splitlines()
        for name, factor in [("B", 1.0005), ("C", 1.002)]:
            a[2] = "1 1 " + str(9 * factor)
            (self.path / name).write_text("\n".join(a) + "\n")
        header = "%%MatrixMarket matrix array real general\n729 1\n"
        (self.path / "b").write_text(header + "1\n" * 729)
        (self.path / "z").write_text(header + "0\n" * 729)
        (self.path / "bad").write_text(header + "1\n" * 728)

    def invoke(self, mode, policy, *args, code=0):
        p = subprocess.run([EXE, mode, "--replay", policy, *args], cwd=self.path,
                           env=dict(os.environ, OMP_NUM_THREADS="1"), text=True,
                           capture_output=True, timeout=30)
        self.assertEqual(p.returncode, code, p.stderr)
        return list(csv.DictReader(p.stdout.splitlines()))

    def test_policies(self):
        for policy, actions in [("combined", ["lagged", "partial"]),
                                ("lag", ["lagged", "rebuilt"]),
                                ("partial", ["partial", "partial"]),
                                ("history", ["rebuilt", "rebuilt"])]:
            rows = self.invoke("spd", policy, "A", "b", "B", "b", "C", "b", "C", "z")
            self.assertEqual(len(rows), 16)
            for run in range(4):
                part = rows[4*run:4*run+4]
                active = run in (1, 2)
                expected = actions if active else ["rebuilt", "rebuilt"]
                self.assertEqual([r["action"] for r in part], ["setup", *expected, "reused"])
                for row in part:
                    self.assertEqual(row["policy"], policy if active else "default")
                    self.assertLessEqual(float(row["true_residual"]), 1e-8)
                    self.assertGreaterEqual(float(row["total_s"]), 0)
                self.assertEqual(float(part[-1]["true_residual"]), 0)
                self.assertEqual(int(part[-1]["iterations"]), 0)

    def test_general(self):
        for name, coeff in [("G", -1), ("H", 0)]:
            (self.path / name).write_text(
                "%%MatrixMarket matrix coordinate real general\n2 2 3\n"
                f"1 1 4\n2 2 3\n1 2 {coeff}\n")
        (self.path / "rhs").write_text("%%MatrixMarket matrix array real general\n2 1\n1\n2\n")
        rows = self.invoke("general", "history", "G", "rhs", "H", "rhs")
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(float(r["true_residual"]) <= 1e-8 for r in rows))

    def test_invalid(self):
        self.invoke("spd", "combined", "A", "b", "A", "bad", code=1)
        self.invoke("spd", "history", "A", "b", "A", "A", code=1)
        self.invoke("spd", "lag", "A", "b", "A", code=2)
        self.invoke("spd", "unknown", "A", "b", "A", "b", code=2)


if __name__ == "__main__":
    if not EXE:
        sys.exit(__doc__)
    unittest.main(argv=[sys.argv[0]])
