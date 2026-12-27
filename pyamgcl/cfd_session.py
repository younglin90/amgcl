"""Standalone ctypes binding for the optional amgcl_cfd shared library."""
import ctypes as c


class PressureSession:
    def __init__(self, library, ptr, col, val, mode=0, history=0):
        n = len(ptr) - 1
        if not 0 < n < 2**31 or len(col) != len(val) or not 0 <= history < 2**32:
            raise ValueError("invalid CSR dimensions or history")
        self.lib = lib = c.CDLL(str(library))
        self.n = n
        idx = c.c_ssize_t
        dbl = c.c_double
        lib.amgcl_cfd_create.argtypes = [c.c_int, idx, c.POINTER(idx),
                                         c.POINTER(idx), c.POINTER(dbl),
                                         c.c_int, c.c_uint]
        lib.amgcl_cfd_create.restype = c.c_void_p
        lib.amgcl_cfd_solve.argtypes = [c.c_void_p, c.c_int, c.POINTER(dbl),
                                        c.POINTER(dbl), c.POINTER(c.c_uint),
                                        c.POINTER(dbl)]
        lib.amgcl_cfd_solve.restype = c.c_int
        lib.amgcl_cfd_destroy.argtypes = [c.c_void_p]
        lib.amgcl_cfd_destroy.restype = None
        self.handle = lib.amgcl_cfd_create(
            n, len(col), (idx * len(ptr))(*ptr), (idx * len(col))(*col),
            (dbl * len(val))(*val), mode, history)
        if not self.handle:
            raise ValueError("pressure setup failed")

    def solve(self, rhs):
        if not self.handle or len(rhs) != self.n:
            raise ValueError("closed session or invalid RHS")
        array = c.c_double * self.n
        x, it, rel = array(), c.c_uint(), c.c_double()
        status = self.lib.amgcl_cfd_solve(self.handle, self.n, array(*rhs), x,
                                          c.byref(it), c.byref(rel))
        if status < 0:
            raise RuntimeError("pressure solve failed")
        return list(x), it.value, rel.value, status == 0

    def close(self):
        if getattr(self, "handle", None):
            self.lib.amgcl_cfd_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()
