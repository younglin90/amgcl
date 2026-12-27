"""Manufactured 3D cell-centred pressure Poisson systems in Matrix Market format."""
import sys

def write(path, dims, weights):
    nx, ny, nz = dims
    n = nx * ny * nz
    strides = (1, nx, nx*ny)
    with open(path, 'w') as out:
        print('%%MatrixMarket matrix coordinate real symmetric', file=out)
        print(n, n, n + sum(n-n//d for d in dims), file=out)
        for i in range(n):
            # Homogeneous Dirichlet walls, half-cell boundary distance.
            diag = 2*sum(weights)
            for d, s, w in zip(dims, strides, weights):
                j = (i//s) % d
                if j:
                    print(i+1, i+1-s, -w, file=out)
                if j in (0, d-1):
                    diag += w
            print(i+1, i+1, diag, file=out)

if __name__ == '__main__':
    write(sys.argv[1]+'/cube.mtx', (52,52,52), (1,1,1))
    write(sys.argv[1]+'/duct.mtx', (128,48,32), (1,4,16))
