import unittest

from mpi_multihost import (placement, pressure, transport, hierarchy, compare, sample,
                           shared_halo, shared_transport)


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

    def test_shared_transport(self):
        line = '\n48 4 64 9 1e-10 1e-8 0.15 0.3'

        def parse(header, hosts='aabb', smoke=False):
            mapping = [dict(host=h) for h in hosts]
            return shared_transport(header + line, mapping, [4, 3, 4], smoke)

        self.assertEqual(parse('shared 48 fallback 24')['shared'], 48)
        self.assertEqual(parse('shared 72 fallback 0', 'aaaa', True)['fallback'], 0)
        with self.assertRaisesRegex(ValueError, 'both routes'):
            parse('shared 0 fallback 72', 'abab')
        for header in ['shared 24 fallback 48', 'shared 72 fallback 0', 'shared -1 fallback 73']:
            with self.assertRaises(ValueError):
                parse(header)

    def test_shared_halo(self):
        # Interleaved hosts. Rank 2 is send-only.
        mapping = [dict(rank=i, host='ab'[i % 2]) for i in range(4)]
        # 0 receives 2+3+4, 1 receives 2+4+5, 3 receives 4+5+1.
        # 0<-2, 1<-3 and 3<-1 stay on-host.
        lines = [f'bytes/value={w} limit={limit} shared={local} fallback={30-local}'
                 for w in (4, 8) for limit, local in ((0, 13), (1, 0), (2, 13), (-1, 0))]
        rows = shared_halo('\n'.join(lines), mapping[::-1], False)
        self.assertEqual(rows['4/2'], dict(shared=13, fallback=17))
        for bad in [lines[1:], lines + lines[:1], lines[:-1] + ['invalid'],
                    [line.replace('shared=13 fallback=17', 'shared=0 fallback=30') for line in lines]]:
            with self.assertRaises(ValueError):
                shared_halo('\n'.join(bad), mapping, False)
        single = [dict(row, host='one') for row in mapping]
        with self.assertRaisesRegex(ValueError, 'inter-host'):
            shared_halo('\n'.join(lines), single, False)

    def test_regression(self):
        ref = [sample(5, 1e-9, t) for t in [1, 1, 100]]
        cand = [sample(6, 2e-9, 1.1)] * 3
        check = compare(ref, cand, 0)
        self.assertTrue(check['slower'] and check['more_iterations'])
        self.assertEqual(check['max_residual'], [1e-9, 2e-9])
        self.assertFalse(compare(ref, cand, .15)['slower'])


if __name__ == '__main__':
    unittest.main()
