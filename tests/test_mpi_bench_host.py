import unittest
from tempfile import NamedTemporaryFile
from mpi_bench_host import ticks, steal


class HostControl(unittest.TestCase):
    def test_accounting(self):
        with NamedTemporaryFile(mode="w") as f:
            f.write("cpu0 2 3 0 70 4 1 0 20 2 1\ncpu3 0 0 0 100 0 0 0 0\n")
            f.flush()
            self.assertEqual(ticks([0], f.name), {0: (100, 20)})
        self.assertEqual(steal({0: (100, 20)}, {0: (300, 70)}), {0: 0.25})

    def test_incomplete(self):
        self.assertEqual(steal({0: (1, 0)}, {}), {})
        self.assertEqual(steal({0: (3, 1)}, {0: (2, 0)}), {})


if __name__ == '__main__':
    unittest.main()
