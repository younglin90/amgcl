"""Same-host Linux regression checks for pressure_single and mpi_pressure_modes."""
import argparse
import json
import math
import os
import platform
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from mpi_bench_host import ticks, steal

# A fresh supervisor per rank avoids cumulative high-water marks across launches.
MEASURE = """
import os, resource, subprocess, sys
if sys.argv[1]:
    rank = int(os.environ['OMPI_COMM_WORLD_LOCAL_RANK']) if sys.argv[2] == 'mpi' else 0
    cpus = set(map(int, sys.argv[1].split()[rank].split(',')))
    for var in ('OMP_PLACES', 'GOMP_CPU_AFFINITY', 'KMP_AFFINITY'):
        os.environ.pop(var, None)
    os.environ['OMP_PROC_BIND'] = 'FALSE'
    os.sched_setaffinity(0, cpus)
    if os.sched_getaffinity(0) != cpus:
        raise RuntimeError('could not bind benchmark worker')
p = subprocess.run(sys.argv[3:])
print('AMGCL_RSS_KIB', resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, file=sys.stderr)
sys.exit(p.returncode)
"""
median = statistics.median


def parse(stdout, stderr, ranks):
    rss = [int(s.split()[1]) for s in stderr.splitlines() if s.startswith("AMGCL_RSS_KIB ")]
    if len(rss) != max(1, ranks) or min(rss) <= 0:
        raise ValueError("missing or invalid per-process RSS")
    samples = []
    for i, line in enumerate(stdout.strip().splitlines()):
        row = line.rsplit(None, 7) if ranks else line.split()
        if ranks:
            if len(row) != 8 or row[1] != "1":
                raise ValueError("expected MPI adaptive pressure output")
            it, residual, seconds = row[2:5]
        else:
            if len(row) != 5 or int(row[0]) != i:
                raise ValueError("expected pressure_single output")
            it, residual, seconds = row[1:4]
        it, residual, seconds = int(it), float(residual), float(seconds)
        if not (0 < it <= 300 and 0 <= residual <= 1e-8):
            raise ValueError(f"invalid solve: iterations={it}, true residual={residual}")
        if not (math.isfinite(seconds) and seconds > 0):
            raise ValueError("invalid elapsed time")
        samples.append(dict(iterations=it, residual=residual, seconds=seconds))
    if len(samples) != (1 if ranks else 3):
        raise ValueError("incomplete solve output")
    return dict(samples=samples, rss_kib=max(rss),
                seconds=median(s["seconds"] for s in samples),
                iterations=max(s["iterations"] for s in samples))


def compare(pairs, max_steal=None):
    if len(pairs) < 6:
        raise ValueError("at least six pairs required")
    before, after = zip(*pairs)
    summary = {}
    failures = []
    for key in ("iterations", "seconds", "rss_kib"):
        a, b = (median(x[key] for x in group) for group in (before, after))
        summary[key] = {"base": a, "candidate": b}
        if key == "iterations" and b - a > max(2, .05 * a):
            failures.append(key)
        if key == "rss_kib" and b - a > max(4096, .15 * a):
            failures.append(key)
    ratios = [b["seconds"] / a["seconds"] for a, b in pairs]
    ratio = median(ratios)
    spread = median(abs(x - ratio) for x in ratios) / ratio
    slow = sum(x > 1.20 for x in ratios)
    if spread > .15 or min(summary["seconds"].values()) < .05:
        timing = "inconclusive"
    elif ratio > 1.20 and slow >= math.ceil(.8 * len(pairs)):
        timing = "regression"
        failures.append("seconds")
    elif ratio > 1.20 or summary["seconds"]["candidate"] > 1.20 * summary["seconds"]["base"]:
        timing = "inconclusive"
    else:
        timing = "within_budget"
    if max_steal is not None:
        # Keep every pair. A missing counter or noisy launch cannot certify
        # a pass. Never erase a detected failure in another metric.
        peaks = [trial.get("peak_steal") for pair in pairs for trial in pair]
        missing = sum(x is None for x in peaks)
        noisy = sum(x is not None and x > max_steal for x in peaks)
        summary.update(missing_steal=missing, high_steal=noisy)
        if (missing or noisy) and timing == "within_budget":
            timing = "inconclusive"
    summary.update(timing=timing, median_ratio=ratio, relative_mad=spread,
                   slow_pairs=slow, failures=failures)
    return summary


def run(binary, matrix, ranks, groups=None):
    cpus = [cpu for group in groups or [] for cpu in group]
    binding = " ".join(",".join(map(str, group)) for group in groups or [])
    cmd = [sys.executable, "-c", MEASURE, binding, "mpi" if ranks else "cpu",
           str(binary.resolve()), str(matrix.resolve())]
    if ranks:
        host = ["--host", "localhost:" + str(ranks)] if groups else []
        cmd = ["mpiexec", "--bind-to", "none", *host, "-n", str(ranks)] + cmd + ["1"]
    before = ticks(cpus) if groups else {}
    with tempfile.TemporaryDirectory(prefix="amgcl-pressure-") as runtime:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180,
                           env=dict(os.environ, TMPDIR=runtime))
    counters = steal(before, ticks(cpus)) if groups else {}
    if p.returncode:
        raise RuntimeError(f"{binary} failed ({p.returncode}): {p.stdout[-500:]} {p.stderr[-500:]}")
    result = parse(p.stdout, p.stderr, ranks)
    if groups:
        result.update(steal=counters,
                      peak_steal=max(counters.values()) if len(counters) == len(cpus) else None)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("matrix", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--ranks", type=int, default=0, help="0 for pressure_single")
    cli.add_argument("--threads", type=int, default=1, help="OpenMP threads per process")
    cli.add_argument("--blocks", type=int, default=3, help="number of ABBA blocks")
    cli.add_argument("--max-steal", type=float,
                     help="pin local workers and limit per-CPU guest steal fraction per launch")
    cli.add_argument("--require-conclusive", action="store_true",
                     help="return nonzero for inconclusive timings")
    args = cli.parse_args()
    if args.max_steal is not None and not 0 <= args.max_steal <= 1:
        cli.error("--max-steal must be between zero and one")
    if args.ranks < 0 or args.blocks < 3 or not sys.platform.startswith("linux"):
        cli.error("requires Linux, nonnegative ranks and at least three blocks")
    if args.threads < 1 or args.threads * max(1, args.ranks) > len(os.sched_getaffinity(0)):
        cli.error("require positive threads and one available CPU per worker")
    os.environ.update(OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE",
                      OPENBLAS_NUM_THREADS="1", UCX_VFS_ENABLE="n")
    report = dict(matrix=str(args.matrix), ranks=args.ranks, host=platform.platform(),
                  affinity=sorted(os.sched_getaffinity(0)), omp_threads=args.threads,
                  base=os.getenv("BASE_SHA"), candidate=os.getenv("GITHUB_SHA"),
                  warmup=[], pairs=[])
    groups = None
    if args.max_steal is not None:
        cpus = report["affinity"][:args.threads * max(1, args.ranks)]
        groups = [cpus[i:i+args.threads] for i in range(0, len(cpus), args.threads)]
        report.update(cpu_groups=groups, max_steal=args.max_steal)
    report["require_conclusive"] = args.require_conclusive
    try:
        for exe in (args.base, args.candidate):
            report["warmup"].append(run(exe, args.matrix, args.ranks, groups))
        for _ in range(args.blocks):
            for order in ((0, 1), (1, 0)):
                pair = [None, None]
                for i in order:
                    pair[i] = run((args.base, args.candidate)[i], args.matrix, args.ranks, groups)
                report["pairs"].append(pair)
        summary = report["summary"] = compare(report["pairs"], args.max_steal)
        print(json.dumps(summary, sort_keys=True))
        if summary["timing"] == "inconclusive":
            print("::warning::Timing inconclusive. Inspect raw paired samples.")
        return int(bool(summary["failures"]) or
                   (args.require_conclusive and summary["timing"] == "inconclusive"))
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as e:
        report["error"] = str(e)
        raise
    finally:
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    sys.exit(main())
