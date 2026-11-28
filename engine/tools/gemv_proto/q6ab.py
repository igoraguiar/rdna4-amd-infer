# Q6_K verify GEMV bench (q6ab.py). Based on ab.py: A/B of multi-token GEMV kernels on real shapes. usage: python3 ab.py PROTO.hsaco [rows,cols,T ...]
# engine: ie_gemv_q5kq8 (T = 1, one launch per token) and ie_gemv_q5kq8_tr4 / _tr8 vs proto rl_q5k{1,4,8}.
from ctypes import CDLL, POINTER, byref, c_char_p, c_float, c_int, c_size_t, c_uint, c_void_p, cast
from statistics import median
import os, sys
import numpy as np
hip = CDLL("/opt/rocm/lib/libamdhip64.so")
p, u = c_void_p, c_uint
sig = {"hipInit": [u], "hipModuleLoad": [POINTER(p), c_char_p], "hipModuleGetFunction": [POINTER(p), p, c_char_p],
       "hipMalloc": [POINTER(p), c_size_t], "hipFree": [p], "hipMemcpy": [p, p, c_size_t, c_int], "hipMemset": [p, c_int, c_size_t],
       "hipModuleLaunchKernel": [p, u, u, u, u, u, u, u, p, POINTER(p), p], "hipDeviceSynchronize": [],
       "hipEventCreate": [POINTER(p)], "hipEventRecord": [p, p], "hipEventSynchronize": [p],
       "hipEventElapsedTime": [POINTER(c_float), p, p]}
for n, a in sig.items(): getattr(hip, n).argtypes = a
def call(n, *a):
    c = getattr(hip, n)(*a)
    if c: raise RuntimeError(f"{n} returned {c}")
call("hipInit", 0)
mods = {}
def load(path, name):
    if path not in mods:
        m = p(); call("hipModuleLoad", byref(m), os.fsencode(path)); mods[path] = m
    fn = p(); call("hipModuleGetFunction", byref(fn), mods[path], name.encode()); return fn
TRW = int(os.environ.get("TRW", "16"))  # rows per workgroup of the engine _tr kernel (8 for -DQ5K_TR_R=1)
ENG = os.environ.get("ENG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../build-gfx1100/ie_kernels.hsaco"))
PROTO = None
start, end = p(), p(); call("hipEventCreate", byref(start)); call("hipEventCreate", byref(end))
rng = np.random.default_rng(1234)
def dev(arr):
    ptr = p(); call("hipMalloc", byref(ptr), max(arr.nbytes, 4)); call("hipMemcpy", ptr, arr.ctypes.data, arr.nbytes, 1); return ptr
def params(*a): return (p * len(a))(*(cast(byref(x), p) for x in a)), a
def g257(g): return 257 if 253 <= g <= 256 else g
def timeit(fn, reps=40, trials=5):
    for _ in range(100): fn()  # warm-up: clocks up
    call("hipDeviceSynchronize")
    ts = []
    for _ in range(trials):
        call("hipEventRecord", start, None)
        for _ in range(reps): fn()
        call("hipEventRecord", end, None); call("hipEventSynchronize", end)
        ms = c_float(); call("hipEventElapsedTime", byref(ms), start, end); ts.append(ms.value / reps * 1000)
    return median(ts)

KT = os.environ.get("KT", "ie_gemv_q6kq8_ts2")  # kernel under test (T = 6..8: ts2; ts4/ts16/tr8 also work)
TRWQ = {"ie_gemv_q6kq8_ts2": 32, "ie_gemv_q6kq8_ts4": 32, "ie_gemv_q6kq8_ts16": 32, "ie_gemv_q6kq8_tr8": 64}
def bench(rows, cols, T):
    nb = cols // 32
    qw = rng.integers(0, 2**32, 6 * rows * nb, dtype=np.uint32)
    sc = rng.integers(0, 2**16, rows * nb, dtype=np.uint16)
    dd = rng.uniform(0.00001, 0.002, rows * (nb // 8)).astype(np.float16)
    qs = np.concatenate((sc, dd.view(np.uint16)))
    q = rng.integers(-127, 128, (T, nb, 32), dtype=np.int8)
    dx = rng.uniform(0.00002, 0.005, (T, nb)).astype(np.float32)
    sa = q.sum(axis=-1, dtype=np.int32)
    x = np.concatenate((q.reshape(T, -1).view(np.uint8), dx.view(np.uint8), sa.view(np.uint8)), axis=1)
    xs, ys = nb * 40, rows * 4
    wbytes = rows * nb * 24 + rows * nb * 2 + rows * (nb // 8) * 2
    NC = max(2, -(-400 * 2**20 // wbytes))
    cw = [(dev(qw), dev(qs)) for _ in range(NC)]
    dx_, dy = dev(x), dev(np.zeros((T, rows), np.float32))
    nul = p(); out = {}
    def run_get(fn):
        call("hipMemset", dy, 0, T * rows * 4); fn(); call("hipDeviceSynchronize")
        r = np.empty((T, rows), np.float32); call("hipMemcpy", r.ctypes.data, dy, r.nbytes, 2); return r
    k1 = load(ENG, "ie_gemv_q6kq8")
    p1 = [[params(w_, s_, p(dx_.value + t * xs), p(dy.value + t * ys), u(rows), u(nb), nul, nul, nul, nul, nul, c_float(1e-6), nul)
           for t in range(T)] for (w_, s_) in cw]
    it = [0]
    def rot(lst):
        it[0] += 1; return lst[it[0] % len(lst)]
    def e1():
        for pp, _ in rot(p1): call("hipModuleLaunchKernel", k1, g257((rows + 7) // 8), 1, 1, 256, 1, 1, 0, None, pp, None)
    ref = run_get(e1); out["eng1 x T"] = timeit(e1)
    kt = load(ENG, KT); TRW = TRWQ[KT]
    pt = [params(w_, s_, dx_, dy, u(rows), u(nb), nul, nul, u(T), u(xs), u(rows), u(0)) for (w_, s_) in cw]
    def et(): call("hipModuleLaunchKernel", kt, g257((rows + TRW - 1) // TRW), 1, 1, 256, 1, 1, 0, None, rot(pt)[0], None)
    r = run_get(et)
    ok = np.array_equal(r.view(np.uint32), ref.view(np.uint32)); print("nan", np.isnan(ref).sum(), "diff", (r.view(np.uint32) != ref.view(np.uint32)).sum(), "of", r.size, "ref0", ref[0, :3], "r0", r[0, :3], "t5", ref[T-1, :2], r[T-1, :2]); assert ok, f"{KT} != T=1 kernel"
    out[KT] = timeit(et)
    for d in [a for c in cw for a in c] + [dx_, dy]: call("hipFree", d)
    print(f"{rows}x{cols} T={T}: " + "  ".join(f"{k} {v:.1f}us ({wbytes/v/1e3:.0f} GB/s)" for k, v in out.items()), flush=True)
shapes = [tuple(int(v) for v in s.split(",")) for s in sys.argv[1:]] or [(5120, 17408, 6), (10240, 5120, 6), (1024, 5120, 6)]
for s in shapes: bench(*s)
