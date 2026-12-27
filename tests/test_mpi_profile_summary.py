import unittest
from mpi_profile_summary import summarize


def sample(rank, wall, wait):
    return dict(rank=rank, level=0, phase='pre', global_rows=10, global_nnz=20,
                wall_s=wall, wait_s=wait, collective_s=0)


class ProfileTests(unittest.TestCase):
    def test_weighted(self):
        row = sample(0, 99, 99)
        row['phase'] = 'setup'
        s = summarize([sample(0, 1, 1), sample(1, 3, 0), row], 2)[0]
        self.assertEqual(s['wait_fraction'], .25)
        self.assertEqual(s['max_seconds'], 3)

    def test_reject(self):
        a = sample(0, 1, 0)
        for data in ([a], [a, a], [a, sample(1, 1, 2)], [a, sample(1, float('nan'), 0)],
                     [a, dict(sample(1, 1, 0), global_rows=11)]):
            with self.assertRaises(ValueError):
                summarize(data, 2)


if __name__ == '__main__':
    unittest.main()
