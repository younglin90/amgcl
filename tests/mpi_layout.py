"""Tune a single-host mpi_pressure_modes launch for one matrix."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


def topology(allowed, root=Path('/sys/devices/system/cpu')):
    cores = {}
    for i in sorted(allowed):
        cpu = root / f'cpu{i}'
        try:
            key = tuple(int((cpu / 'topology' / field).read_text())
                        for field in ('physical_package_id', 'core_id'))
            node = min((int(d.name[4:]) for d in cpu.glob('node[0-9]*')), default=-1)
        except (ValueError, OSError):
            return sorted(allowed), 'affinity only'
        cores.setdefault((node, *key), []).append(i)
    return [i for j in range(max(map(len, cores.values())))
            for _, group in sorted(cores.items()) for i in group[j:j+1]], 'NUMA/package/core'


def sample(row):
    if row['code'] or len(row['output']) != 1:
        raise ValueError('failed solve')
    fields = row['output'][0].rsplit(None, 7)
    if len(fields) != 8 or not (0 < int(fields[2]) <= 300 and
            0 <= float(fields[3]) <= 1e-8 and 0 < float(fields[4]) < float('inf')):
        raise ValueError('bad pressure result')
    return float(fields[4])


def choose(groups, baseline):
    # Require a consistent gain on both passes. Allow fallback if baseline fails.
    med = {k: statistics.median(v) for k, v in groups.items() if len(v) == 2}
    if not med:
        raise ValueError('no layout passed both trials')
    if baseline not in med:
        return min(med, key=med.get)
    eligible = [k for k in med if all(t < 0.9*b for t, b in zip(groups[k], groups[baseline]))]
    return min(eligible, key=med.get) if eligible else baseline


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('binary')
    ap.add_argument('matrix')
    ap.add_argument('--workers', required=True, type=int)
    ap.add_argument('--baseline', type=int, default=1, help='reference ranks')
    args = ap.parse_args()
    ids, source = topology(os.sched_getaffinity(0))
    n = args.workers
    if not (0 < n <= len(ids) and 0 < args.baseline <= n and n % args.baseline == 0):
        ap.error('select available workers and a baseline rank count dividing workers')
    layouts = [r for r in range(1, n+1) if n % r == 0]
    times = {r: [] for r in layouts}
    commands = {}
    for ranks in layouts + layouts[::-1]:
        cmd = [sys.executable, str(Path(__file__).with_name('mpi_bench_host.py')),
               '-n', str(ranks), '--threads', str(n//ranks),
               '--cpus', ','.join(map(str, ids[:n])), args.binary, args.matrix, '1']
        commands[ranks] = cmd
        env = dict(os.environ, OMP_PROC_BIND='close', OMP_PLACES='threads')
        launch = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE)
        record = json.loads(launch.stdout)
        print(json.dumps(record), flush=True)
        try:
            times[ranks].append(sample(record))
        except ValueError:
            continue
    best = choose(times, args.baseline)
    print(json.dumps(dict(topology=source, ranks=best, threads=n//best,
                          seconds=times, command=commands[best],
                          environment={'OMP_PROC_BIND':'close','OMP_PLACES':'threads'})))


if __name__ == '__main__':
    main()
