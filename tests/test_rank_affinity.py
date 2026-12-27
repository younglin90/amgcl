from pathlib import Path
from rank_affinity import distance, order

ports={'mlx5_0:1':Path('/sys/devices/a/b/nic0'), 'mlx5_1:1':Path('/sys/devices/c/d/nic1')}
gpus=[('GPU-A',Path('/sys/devices/a/b/gpu0')),('GPU-B',Path('/sys/devices/c/d/gpu1'))]
assert order(gpus[::-1],ports)==gpus
for i,(_,gpu) in enumerate(gpus):
    assert min(ports,key=lambda p:distance(gpu,ports[p]))=='mlx5_%s:1'%i
