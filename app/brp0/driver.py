# SPDX-License-Identifier: GPL-3.0-or-later
"""BR/P0 CUDA driver. The host replay executes the same kernel source with OpenMP."""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import ctypes as ct, math
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent


def canonical(A):
    A = A.tocsr()
    A.sum_duplicates()
    A.eliminate_zeros()
    A.sort_indices()
    if (
        A.indices.dtype != np.int32
        or A.indptr.dtype != np.int32
        or A.data.dtype != np.float64
    ):
        raise TypeError("Expected float64 CSR with 32-bit indices")
    return A


Ptr = ct.c_void_p
I = ct.c_int
F = ct.c_double


def fields(t, names):
    return [(s, t) for s in names.split()]


class Row(ct.Structure):
    _fields_ = fields(Ptr, "start col")


class Level(ct.Structure):
    _fields_ = (
        fields(I, "n nc")
        + [("row", Row)]
        + fields(Ptr, "a inv group off list b x r coarse balance factor h leaf")
    )


class Mesh(ct.Structure):
    _fields_ = (
        fields(I, "t v n refreshFirst nnz nsc nw")
        + fields(F, "nu gd sd pseudo tauFloor")
        + fields(
            Ptr,
            "id ind perm wall wf nodes fixed mask geometry dir dist quad mom bcwall b b0 load bf",
        )
        + fields(Row, "A C")
    )


class State(ct.Structure):
    _fields_ = fields(
        Ptr,
        "u k tau res wall sum a w d v z work kappa c f st tmp h history original delta timers",
    )


class Params(ct.Structure):
    _fields_ = (
        [("m", Mesh), ("s", State), ("level", Level * 16)]
        + fields(I, "nl cap sweeps restarts")
        + fields(F, "relax srelax inner omega tol area")
        + fields(I, "steps bench project warp verify")
        + fields(ct.c_float, "post")
    )


def ptr(a):
    return Ptr(a.ctypes.data)


def call(fn, *args):
    return fn(
        *(
            (
                ptr(x)
                if isinstance(x, np.ndarray)
                else F(x) if isinstance(x, float) else I(x)
            )
            for x in args
        )
    )


class Pool:
    def __init__(self, args):
        self.names = {}
        self.peak = {}
        self.high = 0
        self.R = np.float64 if args.audit64 else np.float32
        name = (
            ("host64" if args.audit64 else "host")
            if args.host
            else ("audit_" if args.audit64 else "device_")
            + os.environ.get("ARCH", "sm_86")
        )
        self.lib = ct.CDLL(str(ROOT / (name + ".so")))
        self.lib.message.restype = ct.c_char_p
        self.setup = ct.CDLL(str(ROOT / "setup.so"))
        self.setup.rule.restype = None
        label = ct.create_string_buffer(128)
        self.check(
            self.lib.initialize(
                args.gpu,
                args.threads,
                ct.sizeof(Params),
                np.dtype(self.R).itemsize,
                label,
            )
        )
        self.label = label.value.decode()
        self.free0, self.total = self.memory()
        self.minfree = self.free0

    def check(self, code):
        if code:
            raise RuntimeError(self.lib.message().decode())

    def memory(self):
        a, b = ct.c_size_t(), ct.c_size_t()
        self.check(self.lib.memory(ct.byref(a), ct.byref(b)))
        return a.value, b.value

    def alloc(self, key, count, dtype=np.float32, data=None):
        size = int(count) * np.dtype(dtype).itemsize
        p = Ptr()
        self.check(self.lib.buffer(ct.byref(p), ct.c_size_t(size), 0))
        self.names[key] = (p, size)
        if data is not None:
            a = np.ascontiguousarray(data, dtype=dtype)
            if size != a.nbytes:
                raise ValueError(key)
            self.check(self.lib.copydata(p, ptr(a), ct.c_size_t(size), 0))
        return p.value

    def put(self, key, val, dtype):
        return self.alloc(key, val.size, dtype, val)

    def row(self, key, A):
        if A.nnz >= 2**31:
            raise OverflowError("CSR exceeds 32-bit indexing")
        return Row(
            self.put(key + ".row", A.indptr, "i"),
            self.put(key + ".col", A.indices, "i"),
        )

    def fetch(self, p, n, dtype="d"):
        a = np.empty(n, dtype=dtype)
        self.check(self.lib.copydata(ptr(a), Ptr(p), ct.c_size_t(a.nbytes), 1))
        return a

    def record(self):
        usage = {}
        for k, (_, size) in self.names.items():
            g = k.split(".")[0]
            usage[g] = usage.get(g, 0) + size
        if sum(usage.values()) > self.high:
            self.high = sum(usage.values())
            self.peak = usage
        self.minfree = min(self.minfree, self.memory()[0])

    def clear(self, prefix=""):
        for k in list(self.names):
            if k.startswith(prefix):
                p, size = self.names.pop(k)
                self.check(self.lib.buffer(ct.byref(p), ct.c_size_t(size), 1))


def graph(conn, n):
    t, w = conn.shape
    inc = csr_matrix(
        (np.ones(t * w), conn.ravel(), np.arange(t + 1, dtype="i") * w), shape=(t, n)
    )
    A = (inc.T.tocsr() @ inc).tocsr()
    A.sort_indices()
    return A


def moments():
    T = np.eye(4, dtype=int)
    exp = np.vstack([T, 1 - T])
    scales = [1] * 4 + [27] * 4
    M = np.zeros((8, 4, 8, 8))
    for l, r, i, j in np.ndindex(M.shape):
        a = exp[j, r] + exp[l, r]
        if a:
            powers = exp[i] + exp[j] + exp[l] - T[r]
            M[l, r, i, j] = (
                6
                * scales[l]
                * scales[i]
                * scales[j]
                * a
                * math.prod(math.factorial(v) for v in powers)
                / math.factorial(3 + sum(powers))
            )
    return M


def setup(m, c, pool, args):
    p = Params()
    a = p.m
    s = p.s
    t, v, n = m.ne, m.nv, m.nv * 3 + len(m.f)
    if (n + t) * (args.cap + 1) >= 2**31:
        raise OverflowError("Krylov offsets exceed int32")
    R = pool.R
    a.t = t
    a.v = v
    a.n = n
    a.refreshFirst = c["startup"]
    a.tauFloor = m.tau_floor
    a.nu = m.nu
    a.gd = c["gd"]
    a.sd = c["streamline"]
    a.pseudo = c["pseudo"]
    p.cap = args.cap
    p.sweeps = args.smooth
    p.restarts = getattr(args, "restarts", 1)
    p.relax = c["flow_relax"]
    p.srelax = c["scalar_relax"]
    p.inner = c["inner_tol"]
    p.omega = args.omega
    p.post = getattr(args, "post", 0.0)
    p.warp = int(getattr(args, "csr", "warp") == "warp")
    p.verify = int(getattr(args, "verify_linear", False))
    p.tol, p.area = c["rtol"], m.af
    p.steps, p.bench, p.project = (
        c["steps"],
        bool(getattr(args, "benchmark", False)),
        getattr(args, "project", False),
    )
    s.h = pool.alloc("krylov.control", pool.lib.control_size(), "B")
    if getattr(args, "profile", False):
        s.timers = pool.alloc("audit.timers", 1 + 5 * p.steps, np.uint64)
    s.history = pool.alloc("krylov.history", 8 * (p.steps + 1), "d")
    A = graph(m.conn, n)
    a.nnz = A.nnz
    a.A = pool.row("velocity", A)
    del A
    C = graph(m.E, v)
    a.nsc = C.nnz
    a.C = pool.row("scalars", C)
    colors = np.empty(v, "i")
    ncolor = call(pool.setup.colors, v, C.indptr, C.indices, colors)
    if ncolor < 1:
        raise ValueError("Coloring failed")
    off = np.r_[0, np.bincount(colors).cumsum()].astype("i")
    a.nodes = pool.put("scalars.color", np.argsort(colors), "i")
    a.id = pool.put("topology.conn", m.conn, "i")
    a.perm = pool.put("topology.perm", np.argsort(m.conn.ravel(), kind="stable"), "i")
    a.ind = pool.put(
        "topology.ind", np.r_[0, np.bincount(m.conn.ravel()).cumsum()], "i"
    )
    a.fixed = pool.put("topology.fixed", m.fixed, "B")
    mask = 2 * m.wall_nodes.astype("B")
    mask[m.inlet] = 1
    a.mask = pool.put("scalars.mask", mask, "B")
    a.dir = pool.put("geometry.dirs", m.dirs, R)
    a.b = pool.put("topology.B", m.bloc, "d")
    a.b0 = pool.put("topology.offset", m.offset, "d")
    if m.load is not None:
        a.load = pool.put("topology.traction", m.load, "d")
    a.bf = pool.put("topology.B32", m.bloc, "f")
    g = np.empty((t, 4, 3))
    g[:, 1:] = np.linalg.inv(m.xloc[:, 1:] - m.xloc[:, :1]).transpose(0, 2, 1)
    g[:, 0] = -g[:, 1:].sum(1)
    G = 0.75 * (g.transpose(0, 2, 1) @ g)
    geom = np.column_stack(
        (g.reshape(t, 12), m.vol, (g * g).sum((1, 2)) * 0.25, (G * G).sum((1, 2)))
    )
    a.geometry = pool.put("geometry.tet", geom, R)
    del G, g, geom
    q = np.empty((24, 5))
    pool.setup.rule(ptr(q))
    a.quad = pool.put("geometry.q", q, R)
    a.mom = pool.put("geometry.mom", moments(), R)
    dist = np.empty((t, 24), R)
    pool.setup.distance.restype = I
    if call(
        pool.setup.distance,
        t,
        m.xloc,
        len(m.wall_faces),
        np.ascontiguousarray(m.X[m.f[m.wall_faces]]),
        q,
        dist,
        dist.itemsize,
        args.threads,
    ):
        raise RuntimeError("Could not compute SST wall distance")
    a.dist = pool.put("geometry.dist", dist, R)
    if dist.min() <= 0:
        raise ValueError("Bad wall distance")
    del dist
    wf = m.wall_faces
    w = len(wf)
    a.nw = w
    wall = np.where(m.closed[m.F], -2, -1).astype("i")
    wall[m.owner, m.opp] = np.arange(w)
    a.wall = pool.put("geometry.wall", wall, "i")
    a.wf = pool.put("geometry.wf", 4 * m.owner + m.opp, "i")
    area = m.area[wf]
    denom = np.bincount(m.f[wf].ravel(), weights=np.repeat(area, 3), minlength=v)
    nodes = m.E[m.owner][np.arange(4)[None, :] != m.opp[:, None]].reshape(w, 3)
    wallinfo = np.column_stack(
        (area, 3 * m.vol[m.owner] / area / 4, area[:, None] / denom[nodes])
    )
    a.bcwall = pool.put("geometry.wall_bc", wallinfo, R)
    N = n + t
    s.u = pool.put("fields.up", m.up, "d")
    s.k = pool.put("fields.k", m.k, "d")
    s.tau = pool.put("fields.tau", m.tau, "d")
    s.tmp = pool.alloc("fields.nut", t, R)
    s.res = pool.alloc("fields.residual", N, "d")
    s.wall = pool.alloc("fields.wall", 4 * w, "d")
    s.sum = pool.alloc("krylov.reduction", 18, "d")
    s.a = pool.alloc("velocity.values", a.nnz)
    s.w = pool.alloc("velocity.inverse", n)
    s.v = pool.alloc("krylov.V", (p.cap + 1) * N)
    s.z = pool.alloc("krylov.Z", p.cap * N)
    s.work = pool.alloc("krylov.work", N)
    if p.verify:
        s.original = pool.alloc("audit.rhs", N)
        s.delta = pool.alloc("audit.dx", N)
    s.kappa = pool.alloc("velocity.patch", t)
    s.c = pool.alloc("scalars.matrix", 2 * a.nsc, R)
    s.f = pool.alloc("scalars.rhs", 3 * v, R)
    s.st = pool.alloc("scalars.predicted", 2 * v, R)
    pool.record()
    return p, off


def hierarchy(m, c, p, pool):
    """Mesh-only symbolic phase. No field, solver diagonal or numeric S on host."""
    p.s.d = pool.alloc("amg.D", m.n)
    # Build full adjacency on nonzero B entries. Boolean products retain
    # structurally present entries even when real-valued contributions cancel.
    pattern = m.B.astype(bool)
    A = (pattern @ pattern.T).tocsr()
    del pattern
    F = m.B[:, 3 * m.nv :]
    volume = np.bincount(m.F.ravel(), weights=np.repeat(m.vol, 4))
    graph = canonical(F.multiply(1.0 / volume) @ F.T)
    del F, volume
    levels = []
    for i in range(16):
        a = p.level[i]
        base = f"amg.{i}."
        A.sort_indices()
        a.n = n = A.shape[0]
        a.h = p.s.h
        levels.append([n, A.nnz])
        a.row = pool.row(base + "S", A)
        a.a = pool.alloc(base + "val", A.nnz)
        a.inv = pool.alloc(base + "diag", n)
        a.balance = pool.alloc(base + "balance", n, "d")
        a.x = pool.alloc(base + "x", n)
        a.b = pool.alloc(base + "rhs", n)
        if n <= c["amg_coarse"]:
            a.coarse = pool.alloc(base + "coarse", n * n, "d")
            a.leaf = pool.alloc(base + "leaf", n * n, "f")
            a.factor = pool.alloc(base + "factor", n * n, "d")
            break
        labels = np.empty(n, "i")
        nc = call(
            pool.setup.aggregates,
            n,
            graph.indptr,
            graph.indices,
            graph.data,
            0.25,
            labels,
            np.empty(n),
        )
        if nc <= 0 or nc >= n:
            raise RuntimeError("AMG found no connected aggregates")
        a.nc = nc
        P = csr_matrix((np.ones(n), labels, np.arange(n + 1, dtype="i")), shape=(n, nc))
        T = P.T.tocsr()
        a.group = pool.put(base + "group", labels, "i")
        a.off = pool.put(base + "Rr", T.indptr, "i")
        a.list = pool.put(base + "Rc", T.indices, "i")
        a.r = pool.alloc(base + "tmp", n)
        graph = canonical(T @ (graph @ P))
        Pb = P.astype(bool)
        A = (Pb.T @ (A @ Pb)).tocsr()
    else:
        raise RuntimeError("Too many AMG levels")
    p.nl = len(levels)
    pool.record()
    return dict(
        mode="br-aggregation",
        schur_nnz=levels[0][1],
        levels=levels,
        complexity=sum(l[1] for l in levels) / levels[0][1],
    )
