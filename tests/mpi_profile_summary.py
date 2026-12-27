"""Summarize one run of per-rank level profiles without mixing setup and solve."""
import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path


def phase_metrics(group, level_seconds):
    # Compute shares from rank-seconds. A maximum over phases would mix
    # unrelated critical ranks, and summing maxima overstates elapsed time.
    wall, wait, collective, start = map(sum, zip(*group.values()))
    slowest = max(sorted(group), key=lambda rank: group[rank][0])
    return dict(reporting_ranks=len(group), max_rank=slowest,
                mean_seconds=wall/len(group), max_seconds=group[slowest][0],
                level_fraction=wall/level_seconds,
                wait_fraction=wait/wall if wall else None,
                collective_fraction=collective/wall if wall else None,
                start_fraction=start/wall if wall else None)


def summarize(rows, ranks, detail=False):
    phases = {'pre', 'residual', 'restriction', 'prolongation', 'post', 'direct'}
    levels = defaultdict(dict)
    breakdown = defaultdict(lambda: defaultdict(dict))
    seen = set()
    shape = {}
    for row in rows:
        level, rank = int(row['level']), int(row['rank'])
        phase = row['phase']
        key = level, rank, phase
        if not 0 <= rank < ranks or level < 0 or key in seen:
            raise ValueError('invalid rank, level or duplicate phase')
        seen.add(key)
        if phase not in phases:
            continue
        size = int(row['global_rows']), int(row['global_nnz'])
        if shape.setdefault(level, size) != size:
            raise ValueError('inconsistent hierarchy')
        values = [float(row[k]) for k in ('wall_s', 'wait_s', 'collective_s')]
        if not all(math.isfinite(x) and x >= 0 for x in values):
            raise ValueError('invalid phase timing')
        if values[1] + values[2] > values[0] * 1.0001:
            raise ValueError('MPI time exceeds phase time')
        if detail:
            start = float(row['start_s'])
            if not math.isfinite(start) or start < 0 or sum(values[1:]) + start > values[0] * 1.0001:
                raise ValueError('invalid MPI start time')
            breakdown[level][phase][rank] = (*values, start)
        sample = levels[level].setdefault(rank, [0., 0., 0.])
        for i, v in enumerate(values):
            sample[i] += v
    if ranks < 1 or len(levels[0]) != ranks:
        raise ValueError('missing finest-level rank')
    result = []
    for level, group in sorted(levels.items()):
        wall, wait, collective = map(sum, zip(*group.values()))
        if not wall or wait + collective > wall * 1.0001:
            raise ValueError('inconsistent timing totals')
        result.append(dict(level=level, reporting_ranks=len(group),
                           global_rows=shape[level][0], global_nnz=shape[level][1],
                           mean_seconds=wall/len(group),
                           max_seconds=max(item[0] for item in group.values()),
                           wait_fraction=wait/wall, collective_fraction=collective/wall))
        if detail:
            result[-1]['phases'] = {
                name: phase_metrics(samples, wall)
                for name, samples in sorted(breakdown[level].items())
            }
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', help='AMGCL_PROFILE_PREFIX used at launch')
    parser.add_argument('ranks', type=int)
    parser.add_argument('--run', type=int, default=0)
    parser.add_argument('--phases', action='store_true',
                        help='include rank-weighted solve phase shares and slowest ranks')
    args = parser.parse_args()
    rows = []
    for rank in range(args.ranks):
        with Path(f'{args.prefix}-{args.run}-{rank}.csv').open(newline='') as stream:
            chunk = list(csv.DictReader(stream))
        if any(int(row['rank']) != rank for row in chunk):
            parser.error('rank does not match filename')
        rows.extend(chunk)
    print(json.dumps(summarize(rows, args.ranks, args.phases), indent=2, allow_nan=False))
