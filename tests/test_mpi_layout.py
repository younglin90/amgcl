from mpi_layout import bounded_trials, local_layouts, trials, choose, sample, topology, estimate, reliable, main
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from subprocess import CompletedProcess
import json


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

    def test_numa(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(ValueError):
                topology([0], root, physical=True)
            for i in range(8):
                cpu = root / f'cpu{i}'
                p = cpu / 'topology'
                p.mkdir(parents=True)
                (p/'core_id').write_text(str(i % 4))
                (p/'physical_package_id').write_text('0')
            self.assertEqual(topology(range(8),root)[1], 'package/core')
            with self.assertRaises(ValueError):
                topology(range(8),root,physical=True)
            for i in range(8):
                (root / f'cpu{i}' / f'node{i % 2}').mkdir()
            cores = topology(range(8),root,physical=True)
            self.assertEqual(local_layouts(cores,4), ([0,2,1,3], [2,4]))
            self.assertEqual(local_layouts(cores,3), ([0,2,1], [3]))
            with self.assertRaises(ValueError):
                local_layouts(cores,5)
            (root / 'cpu4' / 'node1').mkdir()
            with self.assertRaises(ValueError):
                topology(range(8),root,physical=True)

    def test_stable(self):
        self.assertEqual(choose({1:[3,4],2:[2,2],4:[1,5]},1),2)
        self.assertEqual(choose({1:[3,4],2:[2,4]},1),1)
        self.assertEqual(choose({1:[],2:[2,4]},1),2)
        with self.assertRaises(ValueError):
            choose({1:[3]},1)

    def test_prune(self):
        def run(ref, prune=True):
            times = {r: [] for r in (1,2,4,8)}
            launches = []
            for r in trials(list(times), 2, times, {8}, prune):
                t = {1:[9,8],2:ref,4:[8,12],8:[5,6]}[r][len(times[r])]
                launches.append(r)
                if t is not None:
                    times[r].append(t)
            return launches, choose({r:t for r,t in times.items() if r!=8},2)
        self.assertEqual(run([10,10]), ([1,2,4,8,4,2],2))
        self.assertEqual(run([10,None]), ([1,2,4,8,4,2,1],1))
        for ref in ([10,10], [10,None], [None,10], [10,15]):
            self.assertEqual(run(ref)[1],run(ref,False)[1])

    def test_bounded(self):
        def run(ref, future, noisy=()):
            times={1:[],2:[],4:[]}
            observed=[]
            for r in bounded_trials(list(times),2,times,noisy,future,lambda: len(observed)*10):
                t={1:[4,3],2:ref,4:[9,8]}[r][observed.count(r)]
                observed.append(r)
                if t is not None:
                    times[r].append(t)
            return observed
        self.assertEqual(run([10,10],2),[2,2])
        self.assertEqual(run([10,10],4),[2,2,1,4])
        self.assertEqual(run([10,10],6),[2,2,1,4,1])
        self.assertEqual(run([10,None],1),[2,2,1,4,4,1])
        self.assertEqual(run([10,10],100,{2}),[2,2])

    @patch('mpi_layout.os.sched_getaffinity', return_value={0,1})
    @patch('sys.argv',['layout','solver','matrix','--workers','2','--future-solves','10'])
    @patch('builtins.print')
    def test_horizon_choice(self, output, *_):
        def result(t):
            return CompletedProcess([],0,stdout=json.dumps(
                dict(code=0,output=[f'a 1 30 1e-9 {t} 0 0 0'])))
        for cost, expected in [(6,2),(6.1,1)]:
            with patch('mpi_layout.subprocess.run',side_effect=list(map(result,[1,1,.4,.4]))), \
                    patch('mpi_layout.time.monotonic',side_effect=[0,1,2,cost]):
                main()
            self.assertEqual(json.loads(output.call_args[0][0])['ranks'],expected)

    def test_amortization(self):
        t = {1: [4, 6], 2: [3, 4]}
        self.assertEqual(estimate(t, 1, 2, 10), 7)
        self.assertIsNone(estimate(t, 1, 1, 10))
        self.assertIsNone(estimate({1: [], 2: [1, 2]}, 1, 2, 10))

    def test_counters(self):
        x = dict(steal={'0': 0.05, '1': 0})
        self.assertTrue(reliable(x, [0,1], 0.05))
        self.assertFalse(reliable(x, [0,1], 0.04))
        self.assertFalse(reliable(x, [0,2], 0.05))
        self.assertTrue(reliable({}, [0,2], None))

    @patch('mpi_layout.os.sched_getaffinity', return_value={0,1})
    @patch('sys.argv', ['layout','solver','matrix','--workers','2','--max-steal','0.05'])
    @patch('builtins.print')
    def test_noisy(self, output, *_):
        def result(t, peak):
            data = dict(code=0, output=[f'a 1 30 1e-9 {t} 0 0 0'],
                        steal={'0': peak, '1': 0})
            return CompletedProcess([], 0, stdout=json.dumps(data))
        clean, fast, noisy = result(2,0), result(1,0), result(1,.1)
        with patch('mpi_layout.subprocess.run', side_effect=[clean,fast,noisy,clean]):
            main()
        report = json.loads(output.call_args[0][0])
        self.assertEqual(report['ranks'], 1)
        self.assertEqual(report['noisy_ranks'], [2])
        self.assertIn('--pin-threads', report['command'])
        with patch('mpi_layout.subprocess.run', side_effect=[noisy,fast,fast,clean]), \
                patch('sys.stderr'), self.assertRaises(SystemExit) as err:
            main()
        self.assertEqual(err.exception.code, 2)

    def test_residual(self):
        with self.assertRaises(ValueError):
            sample(dict(code=0,output=['a 1 30 nan 1 0 0 0']))


if __name__ == '__main__':
    unittest.main()
