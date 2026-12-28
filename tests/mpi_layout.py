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


def topology(allowed, root=Path('/sys/devices/system/cpu'), *, physical=False):
    cores = {}
    nodes = {}
    for i in sorted(allowed):
        cpu = root / f'cpu{i}'
        try:
            key = tuple(int((cpu / 'topology' / field).read_text())
                        for field in ('physical_package_id', 'core_id'))
            if min(key) < 0:
                raise ValueError('unknown package or core')
            links = [int(d.name[4:]) for d in cpu.glob('node[0-9]*')]
            node = links[0] if len(links) == 1 else -1
            if key in nodes and nodes[key] != node:
                raise ValueError('inconsistent sibling topology')
            nodes[key] = node
        except (ValueError, OSError):
            if physical:
                raise ValueError('missing or inconsistent CPU topology')
            return sorted(allowed), 'affinity only'
        cores.setdefault((node, *key), []).append(i)
    if not cores:
        raise ValueError('no CPUs available')
    complete = -1 not in nodes.values()
    if physical:
        if not complete:
            raise ValueError('missing or ambiguous NUMA node')
        return [(ids[0], key[0]) for key, ids in sorted(cores.items())]
    return [i for j in range(max(map(len, cores.values())))
            for _, group in sorted(cores.items()) for i in group[j:j+1]], (
                'NUMA/package/core' if complete else 'package/core')


def local_layouts(cores, workers):
    # Fix the CPU set across trials. A rank must fit inside a node.
    selected = cores[:workers]
    if len(selected) < workers or workers < 1:
        raise ValueError('not enough distinct physical cores')
    nodes = [node for cpu, node in selected]
    layouts = []
    for ranks in range(1, workers + 1):
        if workers % ranks:
            continue
        width = workers // ranks
        if all(len(set(nodes[i:i+width])) == 1 for i in range(0, workers, width)):
            layouts.append(ranks)
    return [cpu for cpu, node in selected], layouts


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


def bounded_trials(layouts, baseline, times, noisy, future, elapsed):
    """Bound the extra search by the remaining reference runtime."""
    yield baseline
    yield baseline
    if baseline in noisy:
        return
    alternatives = [r for r in layouts if r != baseline]
    if len(times[baseline]) != 2:
        # No usable reference. Preserve a two-pass fallback search.
        yield from alternatives
        yield from reversed(alternatives)
        return
    ref = times[baseline]
    bound = statistics.median(ref)
    for ranks in alternatives:
        if elapsed() / future >= bound:
            return
        yield ranks
    for ranks in reversed(alternatives):
        if ranks in noisy or not times[ranks]:
            continue
        first = times[ranks][0]
        # Even a zero-time second trial cannot beat this lower bound.
        if first < 0.9 * ref[0] and elapsed() / future < bound - 0.5 * first:
            yield ranks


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
    ap.add_argument('--numa-local', action='store_true',
                    help='use one CPU per core and keep each rank inside one NUMA node')
    ap.add_argument('--prune', action='store_true',
                    help='skip second trials that cannot pass the two-pass gain test')
    ap.add_argument('--future-solves', type=int,
                    help='time the baseline twice first and limit calibration to the projected solve budget')
    ap.add_argument('--max-steal', type=float,
                    help='exclude layouts with missing or excessive per-CPU steal')
    args = ap.parse_args()
    if args.future_solves is not None and args.future_solves < 1:
        ap.error('--future-solves must be positive')
    if args.max_steal is not None and not 0 <= args.max_steal <= 1:
        ap.error('--max-steal must be between zero and one')
    start = time.monotonic()
    n = args.workers
    allowed = os.sched_getaffinity(0)
    if not (0 < n <= len(allowed) and 0 < args.baseline <= n and n % args.baseline == 0):
        ap.error('select available workers and a baseline rank count dividing workers')
    if args.numa_local:
        try:
            ids, layouts = local_layouts(topology(allowed, physical=True), n)
        except ValueError as e:
            ap.error(str(e))
        if args.baseline not in layouts:
            ap.error('baseline cannot be placed within NUMA nodes on selected cores')
        source = 'NUMA-local, one CPU per core'
    else:
        ids, source = topology(allowed)
        layouts = [r for r in range(1, n+1) if n % r == 0]
    times = {r: [] for r in layouts}
    commands = {}
    noisy = set()
    plan = (trials(layouts, args.baseline, times, noisy, args.prune)
            if args.future_solves is None else
            bounded_trials(layouts, args.baseline, times, noisy, args.future_solves,
                           lambda: time.monotonic() - start))
    for ranks in plan:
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
    projected = estimate(times, args.baseline, best, cost)
    if args.future_solves is not None and projected is not None and projected > args.future_solves:
        best = args.baseline
    print(json.dumps(dict(topology=source, ranks=best, threads=n//best,
                          seconds=times, command=commands[best],
                          environment={'OMP_PROC_BIND':'close'},
                          noisy_ranks=sorted(noisy), calibration_seconds=cost,
                          break_even_solves=estimate(times, args.baseline, best, cost))))


if __name__ == '__main__':
    main()
