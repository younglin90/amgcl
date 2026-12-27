import unittest

from mpi_multihost import placement, pressure, transport, hierarchy, compare, sample


class MultiHostTests(unittest.TestCase):
    def test_rank_placement(self):
        a = dict(rank=0, host='one', boot='a', cpus=[0])
        b = dict(rank=1, host='two', boot='b', cpus=[0])
        self.assertEqual(placement([b, a], 2, 2, False), [a, b])
        for records in ([a], [a, a], [a, dict(b, host='one')],
                        [a, dict(b, boot='a')], [a, dict(a, rank=1, cpus=[1])]):
            with self.assertRaises(ValueError):
                placement(records, 2, 2, False)
        with self.assertRaises(ValueError):
            placement([a, b, dict(a, rank=2)], 3, 2, False)

    def test_pressure(self):
        line = '/path with space.mtx 1 21 1e-9 0.4 0.2 0.1 125'
        path = '/path with space.mtx'
        self.assertEqual(pressure(line, path)['iterations'], 21)
        for old, new in [('1e-9', 'nan'), ('1e-9', '2e-8'), ('0.4', 'inf'),
                         ('0.2', '0.5'), ('21 ', '301 '), ('space', 'other')]:
            with self.assertRaises(ValueError):
                pressure(line.replace(old, new), path)

    def test_transport(self):
        grid = [4, 3, 2]
        line = '24 16 64 9 1e-10 1e-8 0.15 0.3'
        self.assertEqual(transport(line, 16, grid)['seconds'], .3)
        for old, new in [('64', '32'), ('24', '48'), ('16', '8'),
                         ('1e-10', '-1'), ('1e-8', '1e-6'), ('0.3', 'nan')]:
            with self.assertRaises(ValueError):
                transport(line.replace(old, new), 16, grid)

    def test_hierarchy(self):
        lines = ['shared_domains 2'] + [f'16 {t} {o} 7 1e-9 100'
                                       for t in [0, 2000] for o in [0, 1]] * 3
        self.assertEqual(hierarchy('\n'.join(lines), 16, 2)['0/1'][0]['seconds'], .1)
        for bad in [lines[1:], lines[:-1], ['shared_domains 1'] + lines[1:], lines + lines[1:]]:
            with self.assertRaises(ValueError):
                hierarchy('\n'.join(bad), 16, 2)

    def test_regression(self):
        ref = [sample(5, 1e-9, t) for t in [1, 1, 100]]
        cand = [sample(6, 2e-9, 1.1)] * 3
        check = compare(ref, cand, 0)
        self.assertTrue(check['slower'] and check['more_iterations'])
        self.assertEqual(check['max_residual'], [1e-9, 2e-9])
        self.assertFalse(compare(ref, cand, .15)['slower'])


if __name__ == '__main__':
    unittest.main()
