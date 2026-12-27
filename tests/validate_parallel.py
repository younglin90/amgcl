"""Compare cfd_series builds or sweep test_mpi_pipeline configurations."""
import argparse
from collections import defaultdict
import json
import math
import os
import statistics
import subprocess

def run(cmd, threads):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_WAIT_POLICY="PASSIVE")
    rows = subprocess.check_output(cmd, env=env, text=True, timeout=600)
    return [line.split() for line in rows.splitlines() if line.strip()]

def single(args):
    if args.repeat<2 or os.path.samefile(args.before,args.after):
        raise ValueError("use independent binaries and at least two pairs")
    results=defaultdict(list)
    for i in range(args.repeat):
        pair=[args.before,args.after]
        if i%2:
            pair.reverse()
        for exe in pair:
            rows=run([exe,args.matrix],1)
            if [r[0] for r in rows]!=list("012"):
                raise ValueError(rows)
            for row in rows:
                if len(row)!=5:
                    raise ValueError(row)
                _,steps,rel,wall,cpu=row
                if not (0<=float(rel)<=1e-8 and 0<float(wall)<math.inf and
                        0<=float(cpu)<math.inf and 0<=int(steps)<=300):
                    raise ValueError(row)
                results[exe].append((int(steps),float(rel),float(wall),float(cpu)))
    summary={}
    for exe,rows in results.items():
        steps,errors,wall,cpu=zip(*rows)
        summary[exe]=dict(iterations=sorted(set(steps)),max_residual=max(errors),
                          median_seconds=statistics.median(wall),
                          mean_seconds=statistics.mean(wall),
                          median_cpu_seconds=statistics.median(cpu),samples=rows)
    print(json.dumps(summary,indent=2))
    if summary[args.after]['median_seconds']>args.limit*summary[args.before]['median_seconds']:
        raise SystemExit("one-thread median slowdown exceeds configured limit")

def series(args):
    results = defaultdict(list)
    for i in range(args.repeat):
        for exe in ([args.before, args.after][::1 if i % 2 == 0 else -1]):
            rows = run([exe, args.matrix], args.threads)
            if [r[0] for r in rows] != list("0123") or any(
                    len(r)!=4 or not 0 <= float(r[2]) <= 1e-8 or
                    not 0 < float(r[3]) < math.inf for r in rows):
                raise ValueError(rows)
            results[exe].append(rows)
    summary = {}
    for exe, data in results.items():
        summary[exe] = dict(
            iterations=[[int(r[1]) for r in trial] for trial in data],
            max_relative=max(float(r[2]) for trial in data for r in trial),
            seconds=statistics.median(sum(float(r[3]) for r in trial) for trial in data),
            distinct_seconds=statistics.median(sum(float(trial[i][3]) for i in (0,2,3))
                                               for trial in data))
    print(json.dumps(summary, indent=2))
    if summary[args.after]['seconds'] > args.limit * summary[args.before]['seconds']:
        raise SystemExit("series slowdown exceeds configured limit")

def mpi(args):
    timings = defaultdict(list)
    for n in map(int,args.ranks.split(',')):
        side = round(args.side*math.sqrt(n)) if args.weak else args.side
        for threads in map(int,args.threads.split(',')):
            rows = run([args.launcher,'-n',str(n),args.exe,str(side),str(args.min_domains)],threads)
            domains=next((int(r[1]) for r in rows if r[0]=='shared_domains'),None)
            if args.min_domains>1 and (domains is None or domains<args.min_domains):
                raise ValueError('requested shared-memory domains unavailable')
            for row in rows:
                if len(row)!=6 or row[0]!=str(n):
                    continue
                _,target,pipe,it,rel,ms = row
                if not 0 <= float(rel) <= 1e-8 or not 0 < float(ms) < math.inf:
                    raise ValueError(row)
                timings[n,threads,side,int(target),int(pipe),domains].append(float(ms))
            for target in [0,2000]:
                for pipe in [0,1]:
                    if len(timings[n,threads,side,target,pipe,domains])!=3:
                        raise ValueError("missing timing samples")
    scores = sorted((statistics.median(v), k) for k,v in timings.items())
    print(json.dumps([dict(ms=t,ranks=n,threads=h,side=s,merge=m,pipeline=p,shared_domains=d)
                      for t,(n,h,s,m,p,d) in scores], indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    one = sub.add_parser('single')
    for key in ('before','after','matrix'):
        one.add_argument('--'+key,required=True)
    one.add_argument('--repeat',type=int,default=6)
    one.add_argument('--limit',type=float,default=1.05)
    one.set_defaults(func=single)
    s = sub.add_parser('series')
    for key in ('before','after','matrix'):
        s.add_argument('--'+key,required=True)
    s.add_argument('--repeat',type=int,default=3)
    s.add_argument('--threads',type=int,default=4)
    s.add_argument('--limit',type=float,default=1.05)
    s.set_defaults(func=series)
    m = sub.add_parser('mpi')
    m.add_argument('--exe',required=True)
    m.add_argument('--launcher',default='mpiexec')
    m.add_argument('--threads',default='1,2')
    m.add_argument('--ranks',default='1,2,4')
    m.add_argument('--side',type=int,default=128)
    m.add_argument('--min-domains',type=int,default=1)
    m.add_argument('--weak',action='store_true')
    m.set_defaults(func=mpi)
    args = parser.parse_args()
    args.func(args)
