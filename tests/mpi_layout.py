"""Tune a single-host mpi_pressure_modes launch for one matrix."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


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


def trials(layouts, baseline, times, noisy, prune):
    """Resume after each measured launch. Never prune a possible fallback."""
    yield from layouts
    deferred = []
    for ranks in reversed(layouts):
        if prune and ranks != baseline:
            if ranks in noisy or not times[ranks]:
                continue
            if times[baseline] and times[ranks][0] >= 0.9 * times[baseline][0]:
                # If the reference later fails, even slow layouts may win.
                deferred.append(ranks)
                continue
        yield ranks
    if len(times[baseline]) != 2 and baseline not in noisy:
        yield from deferred


def estimate(times, baseline, best, cost):
    # Calibration is extra work. Count only future solves and exclude
    # launcher savings when projecting the break-even point.
    if best == baseline or len(times[baseline]) != 2:
        return None
    saving = statistics.median(times[baseline]) - statistics.median(times[best])
    return math.ceil(cost / saving) if saving > 0 else None


def reliable(record, cpus, limit):
    if limit is None:
        return True
    counters = record.get('steal', {})
    return all(0 <= counters.get(str(i), float('inf')) <= limit for i in cpus)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('binary')
    ap.add_argument('matrix')
    ap.add_argument('--workers', required=True, type=int)
    ap.add_argument('--baseline', type=int, default=1, help='reference ranks')
    ap.add_argument('--prune', action='store_true',
                    help='skip second trials that cannot pass the two-pass gain test')
    ap.add_argument('--max-steal', type=float,
                    help='exclude layouts with missing or excessive per-CPU steal')
    args = ap.parse_args()
    if args.max_steal is not None and not 0 <= args.max_steal <= 1:
        ap.error('--max-steal must be between zero and one')
    start = time.monotonic()
    ids, source = topology(os.sched_getaffinity(0))
    n = args.workers
    if not (0 < n <= len(ids) and 0 < args.baseline <= n and n % args.baseline == 0):
        ap.error('select available workers and a baseline rank count dividing workers')
    layouts = [r for r in range(1, n+1) if n % r == 0]
    times = {r: [] for r in layouts}
    commands = {}
    noisy = set()
    for ranks in trials(layouts, args.baseline, times, noisy, args.prune):
        cmd = [sys.executable, str(Path(__file__).with_name('mpi_bench_host.py')),
               '-n', str(ranks), '--threads', str(n//ranks),
               '--pin-threads', '--cpus', ','.join(map(str, ids[:n])), args.binary, args.matrix, '1']
        commands[ranks] = cmd
        launch = subprocess.run(cmd, text=True, stdout=subprocess.PIPE)
        record = json.loads(launch.stdout)
        print(json.dumps(record), flush=True)
        if not reliable(record, ids[:n], args.max_steal):
            noisy.add(ranks)
        try:
            times[ranks].append(sample(record))
        except ValueError:
            continue
    if args.baseline in noisy:
        ap.error('inconclusive timing for the baseline layout')
    best = choose({r: t for r,t in times.items() if r not in noisy}, args.baseline)
    cost = time.monotonic() - start
    print(json.dumps(dict(topology=source, ranks=best, threads=n//best,
                          seconds=times, command=commands[best],
                          environment={'OMP_PROC_BIND':'close'},
                          noisy_ranks=sorted(noisy), calibration_seconds=cost,
                          break_even_solves=estimate(times, args.baseline, best, cost))))


if __name__ == '__main__':
    main()
