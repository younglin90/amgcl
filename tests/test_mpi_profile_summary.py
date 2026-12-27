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

    def test_phase_breakdown(self):
        a = dict(sample(0, 1, .5), start_s=.25)
        b = dict(sample(1, 3, 0), start_s=0, collective_s=1)
        rows = [a, b, dict(a, phase='post', wall_s=4),
                dict(a, phase='setup', wall_s=100),
                dict(a, phase='direct', wall_s=0, wait_s=0, start_s=0)]
        self.assertNotIn('phases', summarize(rows, 2)[0])
        result = summarize(rows, 2, True)[0]
        phases = result['phases']
        self.assertNotIn('setup', phases)
        self.assertEqual(phases['pre']['level_fraction'], .5)
        self.assertEqual(phases['pre']['max_rank'], 1)
        self.assertEqual(phases['pre']['wait_fraction'], .125)
        self.assertEqual(phases['pre']['start_fraction'], .0625)
        self.assertEqual(phases['pre']['collective_fraction'], .25)
        self.assertEqual(phases['post']['reporting_ranks'], 1)
        self.assertIsNone(phases['direct']['wait_fraction'])
        self.assertEqual(result['max_seconds'], 5)
        for invalid in (-1, .6, float('nan')):
            with self.assertRaises(ValueError):
                summarize([dict(a, start_s=invalid), b], 2, True)

    def test_reject(self):
        a = sample(0, 1, 0)
        for data in ([a], [a, a], [a, sample(1, 1, 2)], [a, sample(1, float('nan'), 0)],
                     [a, dict(sample(1, 1, 0), global_rows=11)]):
            with self.assertRaises(ValueError):
                summarize(data, 2)


if __name__ == '__main__':
    unittest.main()
