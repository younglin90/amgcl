"""MPI rank launcher for Linux. Choose a visible GPU and a local RDMA port."""
import argparse
import os
from pathlib import Path
import subprocess


def distance(a, b):
    common = os.path.commonpath([a,b])
    return len(a.parts)+len(b.parts)-2*len(Path(common).parts)


def order(gpus, ports):
    def cost(g):
        hops = min((distance(g[1],p) for p in ports.values()),default=0)
        return (hops,g[0])
    return sorted(gpus,key=cost)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    rank=next((int(os.environ[key]) for key in
               ('OMPI_COMM_WORLD_LOCAL_RANK','MPI_LOCALRANKID','SLURM_LOCALID','LOCAL_RANK')
               if key in os.environ),None)
    if rank is None:
        raise SystemExit('local rank missing')
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id',
                                  '--format=csv,noheader'],text=True)
    visible=os.getenv('CUDA_VISIBLE_DEVICES')
    gpus=[]
    for row in rows.splitlines():
        idx,uuid,pci=map(str.strip,row.split(','))
        if visible is not None and not {idx,uuid}.intersection(visible.split(',')):
            continue
        dev=Path('/sys/bus/pci/devices',pci[-12:].lower()).resolve()
        gpus.append((uuid,dev))
    if not gpus:
        raise SystemExit('no matching GPUs, check visibility or MIG configuration')
    ports={}
    for state in Path('/sys/class/infiniband').glob('*/ports/*/state'):
        if state.read_text().startswith('4:'):
            adapter=state.parents[2]
            ports[adapter.name+':'+state.parent.name]=(adapter/'device').resolve()
    # Use a node-wide order so different process CPU bindings cannot collide.
    ranked=order(gpus,ports)
    uuid,dev=ranked[rank%len(ranked)]
    os.environ['CUDA_VISIBLE_DEVICES']=uuid
    if ports:
        os.environ.setdefault('UCX_NET_DEVICES',min(ports,key=lambda key:distance(dev,ports[key])))
    print(rank,uuid,os.getenv('UCX_NET_DEVICES','default'),flush=True)
    if not args.dry_run:
        if not args.command:
            raise SystemExit('missing executable')
        os.execvp(args.command[0],args.command)


if __name__=='__main__':
    main()
