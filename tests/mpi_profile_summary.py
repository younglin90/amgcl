"""Summarize one run of per-rank level profiles without mixing setup and solve."""
import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path


def summarize(rows, ranks):
    phases = {'pre', 'residual', 'restriction', 'prolongation', 'post', 'direct'}
    levels = defaultdict(dict)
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
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', help='AMGCL_PROFILE_PREFIX used at launch')
    parser.add_argument('ranks', type=int)
    parser.add_argument('--run', type=int, default=0)
    args = parser.parse_args()
    rows = []
    for rank in range(args.ranks):
        with Path(f'{args.prefix}-{args.run}-{rank}.csv').open(newline='') as stream:
            chunk = list(csv.DictReader(stream))
        if any(int(row['rank']) != rank for row in chunk):
            parser.error('rank does not match filename')
        rows.extend(chunk)
    print(json.dumps(summarize(rows, args.ranks), indent=2, allow_nan=False))
