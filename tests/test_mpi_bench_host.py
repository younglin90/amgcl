import unittest
from tempfile import NamedTemporaryFile
import os
from unittest.mock import patch
from subprocess import CompletedProcess
from mpi_bench_host import main, ticks, steal


class HostControl(unittest.TestCase):
    def test_accounting(self):
        with NamedTemporaryFile(mode="w") as f:
            f.write("cpu0 2 3 0 70 4 1 0 20 2 1\ncpu3 0 0 0 100 0 0 0 0\n")
            f.flush()
            self.assertEqual(ticks([0], f.name), {0: (100, 20)})
        self.assertEqual(steal({0: (100, 20)}, {0: (300, 70)}), {0: 0.25})

    @patch('mpi_bench_host.os.sched_getaffinity', return_value={0})
    @patch('sys.argv', ['bench', '-n', '1', 'driver'])
    @patch('builtins.print')
    def test_isolated_launch(self, *_):
        paths = []

        def launch(args, env, **kwargs):
            self.assertTrue(os.path.isdir(env['TMPDIR']))
            paths.append(env['TMPDIR'])
            return CompletedProcess(args, 0, stdout='')

        with patch('mpi_bench_host.subprocess.run', side_effect=launch):
            for _ in range(2):
                with self.assertRaises(SystemExit) as result:
                    main()
                self.assertEqual(result.exception.code, 0)
                self.assertFalse(os.path.exists(paths[-1]))
        self.assertNotEqual(*paths)

    def test_incomplete(self):
        self.assertEqual(steal({0: (1, 0)}, {}), {})
        self.assertEqual(steal({0: (3, 1)}, {0: (2, 0)}), {})


if __name__ == '__main__':
    unittest.main()
