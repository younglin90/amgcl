"""Compare two MPI builds on Linux hosts with a shared working directory."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shlex
import socket
from statistics import median
import subprocess
import sys
import tempfile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rank_exec(folder, *cmd):
    # Record the placement of this very launch, then replace the wrapper in-place.
    env = os.environ
    rank = next(int(env[key]) for key in
                ('OMPI_COMM_WORLD_RANK', 'PMI_RANK', 'PMIX_RANK', 'SLURM_PROCID')
                if key in env)
    boot = Path('/proc/sys/kernel/random/boot_id').read_bytes().strip()
    require(boot, 'missing Linux boot ID')
    record = dict(rank=rank, host=socket.gethostname(), cpus=sorted(os.sched_getaffinity(0)),
                  boot=hashlib.sha256(boot).hexdigest())
    with (Path(folder) / str(rank)).open('x') as stream:
        json.dump(record, stream)
    if cmd:
        os.execv(cmd[0], cmd)


def placement(records, ranks, minimum, smoke):
    records = sorted(records, key=lambda r: r['rank'])
    require([r['rank'] for r in records] == list(range(ranks)), 'incomplete rank mapping')
    hosts = Counter(r['host'] for r in records)
    boots = {r['boot'] for r in records}
    pairs = {(r['host'], r['boot']) for r in records}
    require(len(boots) == len(hosts) == len(pairs), 'hostname and kernel identities disagree')
    require(len(hosts) >= minimum, f'only {len(hosts)} host(s), need {minimum}')
    if not smoke:
        assigned = set()
        for row in records:
            cores = {(row['host'], cpu) for cpu in row['cpus']}
            require(cores and not assigned.intersection(cores), 'missing or overlapping CPU binding')
            assigned.update(cores)
    return records


def sample(it, residual, seconds, setup=0):
    it, residual, seconds, setup = int(it), float(residual), float(seconds), float(setup)
    require(it > 0 and 0 <= residual <= 1e-8, 'convergence check failed')
    require(0 < seconds < math.inf and 0 <= setup <= seconds, 'invalid timing')
    return dict(iterations=it, residual=residual, seconds=seconds, setup=setup)


def transport(output, ranks, grid):
    n, np, bits, it, rel, err, setup, total = output.strip().split()
    require((int(n), int(np), int(bits)) == (math.prod(grid), ranks, 64), 'transport mismatch')
    require(0 <= float(err) < 1e-6, 'solution error')
    return dict(sample(it, rel, total, setup), solution_error=float(err))


def shared_transport(output, mapping, grid, smoke):
    header, result = output.strip().splitlines()
    match = re.fullmatch(r'shared (\d+) fallback (\d+)', header)
    require(match, 'missing transport route counts')
    local, remote = map(int, match.groups())
    ranks = len(mapping)
    # With at least one plane per rank, z neighbors span the entire halo
    # on each side of the contiguous partition, including x and y edges.
    if grid[2] >= ranks:
        both = 2 * grid[0] * grid[1]
        within = sum(a['host'] == b['host'] for a, b in zip(mapping, mapping[1:]))
        require((local, remote) == (both * within, both * (ranks - 1 - within)),
                'wrong transport route counts')
    if not smoke:
        require(local and remote, 'transport needs both routes, check rank order and grid size')
    return dict(transport(result, ranks, grid), shared=local, fallback=remote)


def pressure(output, matrix):
    name, mode, it, rel, total, setup, prep, cut = output.strip().rsplit(None, 7)
    require(name == str(matrix) and mode == '1' and int(it) <= 300, 'pressure mismatch')
    require(0 <= float(prep) <= float(setup) and int(cut) >= 0, 'invalid partition')
    return dict(sample(it, rel, total, setup), partition=float(prep), cut=int(cut))


def hierarchy(output, ranks, hosts):
    lines = output.strip().splitlines()
    require(lines and lines[0].split() == ['shared_domains', str(hosts)],
            'MPI shared domains differ from detected hosts')
    groups = {f'{target}/{overlap}': [] for target in (0, 2000) for overlap in (0, 1)}
    for line in lines[1:]:
        np, target, overlap, it, rel, ms = line.split()
        key = target + '/' + overlap
        require(int(np) == ranks and key in groups, 'unexpected CG case')
        groups[key].append(sample(it, rel, float(ms) / 1000))
    require(all(len(rows) == 3 for rows in groups.values()), 'incomplete CG test')
    return groups


def shared_halo(output, mapping, smoke):
    # Independently reconstruct the asymmetric fixture in test_mpi_shared_halo.
    # MPI splits each host in world-rank order, even for interleaved hosts.
    positions, seen = {}, Counter()
    for row in sorted(mapping, key=lambda row: row['rank']):
        host = row['host']
        positions[row['rank']] = (host, seen[host])
        seen[host] += 1
    expected = {limit: 0 for limit in (0, 1, 2, -1)}
    total = 0
    for dest, (host, i) in positions.items():
        if dest % 3 == 2:
            continue  # send-only rank
        for src, (peer, j) in positions.items():
            if src == dest:
                continue
            count = 1 + (src + dest) % 5
            total += count
            if host == peer:
                expected[0] += count
                if i // 2 == j // 2:
                    expected[2] += count
    if not smoke:
        require(0 < expected[0] < total, 'need both intra-host and inter-host traffic')
    rows = {}
    for line in output.strip().splitlines():
        match = re.fullmatch(r'bytes/value=(\d+) limit=(-?\d+) shared=(\d+) fallback=(\d+)', line)
        require(match, 'malformed shared halo result')
        width, limit, local, fallback = map(int, match.groups())
        key = f'{width}/{limit}'
        require(width in (4, 8) and limit in expected and key not in rows, 'unexpected halo case')
        require(local == expected[limit] and local + fallback == total, 'wrong halo route counts')
        rows[key] = dict(shared=local, fallback=fallback)
    require(len(rows) == 2 * len(expected), 'incomplete shared halo test')
    return rows


def compare(ref, cand, tolerance):
    a, b = (median(x['seconds'] for x in group) for group in (ref, cand))
    it = [max(x['iterations'] for x in group) for group in (ref, cand)]
    residual = [max(x['residual'] for x in group) for group in (ref, cand)]
    return dict(median_seconds=[a, b], max_iterations=it, max_residual=residual,
                speedup=a/b, slower=b > a*(1+tolerance), more_iterations=it[1] > it[0])


def run(args, report, ranks):
    item = report['runs'][str(ranks)] = dict(samples={}, comparisons={})
    minimum = 1 if args.smoke else args.min_hosts

    def launch(*cmd):
        with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
            command = [*shlex.split(args.launcher), '-n', str(ranks), *shlex.split(args.prefix),
                       sys.executable, str(Path(__file__).resolve()), '_rank', directory,
                       *map(str, cmd)]
            p = subprocess.run(command, text=True, capture_output=True, timeout=args.timeout,
                               env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                                        OMP_WAIT_POLICY='PASSIVE'))
            require(p.returncode == 0, f'{cmd} exited {p.returncode}: {p.stdout[-500:]} {p.stderr[-800:]}')
            records = [json.loads(f.read_text()) for f in Path(directory).iterdir()]
            if 'mapping' not in item:
                item['observed_hosts'] = dict(Counter(r['host'] for r in records))
            mapping = placement(records, ranks, minimum, args.smoke)
            require(mapping == item.setdefault('mapping', mapping), 'rank placement changed')
            return p.stdout

    launch()
    hosts = len({row['host'] for row in item['mapping']})
    item['hosts'] = hosts
    item['hierarchy'] = hierarchy(launch(args.candidate / 'test_mpi_pipeline', 48, hosts),
                                  ranks, hosts)
    if args.shared_halo:
        item['shared_halo'] = shared_halo(launch(args.candidate / 'test_mpi_shared_halo'),
                                          item['mapping'], args.smoke)
    cases = [('transport', ['mpi_transport', *args.grid, 64],
              lambda out: transport(out, ranks, args.grid))]
    if args.shared_halo:
        cases.append(('shared_transport', ['mpi_transport_shared', *args.grid, 64],
                      lambda out: shared_transport(out, item['mapping'], args.grid, args.smoke)))
    for matrix in args.matrix:
        cases.append((str(matrix), ['mpi_pressure_modes', matrix, 1],
                      lambda out, path=matrix: pressure(out, path)))
    for name, cmd, parse in cases:
        data = item['samples'][name] = [[], []]
        for i in range(args.repeat):
            for side in ((1, 0) if i % 2 else (0, 1)):
                build = (args.reference, args.candidate)[side]
                if name == 'shared_transport' and side == 0:
                    output = launch(build / 'mpi_transport', *cmd[1:])
                    data[side].append(transport(output, ranks, args.grid))
                else:
                    data[side].append(parse(launch(build / cmd[0], *cmd[1:])))
        if not args.smoke:
            item['comparisons'][name] = compare(*data, args.tolerance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--matrix', required=True, type=Path, action='append')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--launcher', default='mpiexec')
    parser.add_argument('--prefix', default='', help='optional command before rank process')
    parser.add_argument('--ranks', type=int, nargs='+', default=[16, 32, 64])
    parser.add_argument('--min-hosts', type=int, default=2)
    parser.add_argument('--grid', type=int, nargs=3, default=[100, 100, 100])
    parser.add_argument('--repeat', type=int, default=4)
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('--tolerance', type=float, default=0, help='allowed fractional slowdown')
    parser.add_argument('--shared-halo', action='store_true',
                        help='verify candidate shared and fallback routes against rank placement')
    parser.add_argument('--smoke', action='store_true', help='functional check only')
    args = parser.parse_args()
    args.reference, args.candidate = args.reference.resolve(), args.candidate.resolve()
    args.matrix = [path.resolve() for path in args.matrix]
    args.output = args.output.absolute()
    if (args.min_hosts < 2 or min(args.ranks) < 1 or len(set(args.ranks)) != len(args.ranks)
            or len(set(args.matrix)) != len(args.matrix) or not 0 <= args.tolerance < math.inf
            or args.repeat < 1 or args.timeout < 1
            or not args.smoke and (args.repeat % 2 or args.reference == args.candidate)):
        parser.error('use unique inputs, positive counts, >=2 hosts, distinct builds and even repeats')
    if args.output.exists() or args.output.is_symlink():
        parser.error('choose an unused output path')
    report = dict(arguments=vars(args), status='incomplete', runs={}, multihost_verified=False)
    try:
        for ranks in args.ranks:
            run(args, report, ranks)
        regressions = any(c['slower'] or c['more_iterations'] for run_data in report['runs'].values()
                          for c in run_data['comparisons'].values())
        report['status'] = 'smoke' if args.smoke else ('regression' if regressions else 'passed')
        report['multihost_verified'] = not args.smoke
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        report['error'] = str(error)
        print(error, file=sys.stderr)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, default=str, allow_nan=False)
        stream.write('\n')
    return int(report['status'] not in ('passed', 'smoke'))


if __name__ == '__main__':
    if sys.argv[1:2] == ['_rank']:
        rank_exec(*sys.argv[2:])
    else:
        sys.exit(main())
