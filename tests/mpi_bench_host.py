"""Single-host Open MPI runner. Record affinity and guest steal with each trial."""
import argparse
import json
import os
import pathlib
import tempfile
import subprocess
import time


def ticks(cpus, stat='/proc/stat'):
    result = {}
    for line in pathlib.Path(stat).read_text().splitlines():
        name, *values = line.split()
        if name.startswith('cpu') and name[3:].isdigit() and int(name[3:]) in cpus:
            v = list(map(int, values[:8]))
            if len(v) == 8:
                result[int(name[3:])] = (sum(v), v[7])
    return result


def steal(before, after):
    out = {}
    for cpu, (total, stolen) in before.items():
        if cpu not in after:
            continue
        dt = after[cpu][0] - total
        ds = after[cpu][1] - stolen
        if dt > 0 and 0 <= ds <= dt:
            out[cpu] = ds / dt
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-n', type=int, required=True)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--pin-threads', action='store_true',
                    help='set explicit OpenMP places within each rank')
    ap.add_argument('--cpus', help='ordered comma-separated list from the current affinity')
    ap.add_argument('command', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    allowed = os.sched_getaffinity(0)
    cpus = list(map(int, a.cpus.split(','))) if a.cpus else sorted(allowed)
    count = a.n * a.threads
    if (not a.command or min(a.n, a.threads) < 1 or len(cpus) < count
            or len(set(cpus)) != len(cpus) or not set(cpus) <= allowed):
        ap.error('require a command and distinct available CPUs for all workers')
    cpus = cpus[:count]
    groups = [','.join(map(str, cpus[i:i+a.threads])) for i in range(0, count, a.threads)]
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OMP_DYNAMIC='FALSE',
               OMP_WAIT_POLICY='PASSIVE', OPENBLAS_NUM_THREADS='1',
               AMGCL_CPU_GROUPS=' '.join(groups))
    wrapper = ('read -ra groups <<< "$AMGCL_CPU_GROUPS"; '
               'exec taskset -c "${groups[$OMPI_COMM_WORLD_LOCAL_RANK]}" "$@"')
    if a.pin_threads:
        env['AMGCL_RANK_PLACES'] = ' '.join(
            ','.join('{' + cpu + '}' for cpu in group.split(',')) for group in groups)
        env['OMP_PROC_BIND'] = 'close'
        wrapper = ('read -ra places <<< "$AMGCL_RANK_PLACES"; '
                   'export OMP_PLACES="${places[$OMPI_COMM_WORLD_LOCAL_RANK]}"; ' + wrapper)
    before = ticks(cpus)
    # Concurrent launchers in separate PID namespaces may share /tmp
    # and the same PRRTE session name. Isolate their runtime files.
    with tempfile.TemporaryDirectory(prefix='amgcl-mpi-') as runtime:
        env['TMPDIR'] = runtime
        start = time.monotonic()
        job = subprocess.run(['mpiexec', '--bind-to', 'none', '--host', 'localhost:' + str(a.n),
                              '-n', str(a.n), 'bash', '-c', wrapper, 'rank', *a.command],
                             env=env, stdout=subprocess.PIPE, text=True)
        dt = time.monotonic() - start
    print(json.dumps(dict(command=a.command, groups=groups, seconds=dt,
                          output=job.stdout.splitlines(), code=job.returncode,
                          steal=steal(before, ticks(cpus)))), flush=True)
    raise SystemExit(job.returncode)


if __name__ == '__main__':
    main()
