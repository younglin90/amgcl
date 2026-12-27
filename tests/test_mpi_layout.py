from mpi_layout import choose, sample, topology
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class Layout(unittest.TestCase):
    def test_siblings_last(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(topology([3,1],root)[0],[1,3])
            for i,core in enumerate([1,1,0,0]):
                cpu = root / f'cpu{i}'
                p = cpu / 'topology'
                p.mkdir(parents=True)
                (cpu/'node0').mkdir()
                (p/'core_id').write_text(str(core))
                (p/'physical_package_id').write_text('0')
            self.assertEqual(topology(range(4),root)[0],[2,0,3,1])

    def test_stable(self):
        self.assertEqual(choose({1:[3,4],2:[2,2],4:[1,5]},1),2)
        self.assertEqual(choose({1:[3,4],2:[2,4]},1),1)
        self.assertEqual(choose({1:[],2:[2,4]},1),2)
        with self.assertRaises(ValueError):
            choose({1:[3]},1)

    def test_residual(self):
        with self.assertRaises(ValueError):
            sample(dict(code=0,output=['a 1 30 nan 1 0 0 0']))


if __name__ == '__main__':
    unittest.main()
