# A/B: committed ie_gemm_kx vs ie_gemm_a2. usage: python3 ab.py A2.hsaco [kind rows cols T] ...  (env T_A2=128 tokens/WG)
from ctypes import CDLL, POINTER, byref, c_char_p, c_float, c_int, c_size_t, c_uint, c_void_p, cast
from statistics import median
import os, sys
import numpy as np
hip = CDLL("/opt/rocm/lib/libamdhip64.so")
p, u = c_void_p, c_uint
sig = {"hipInit": [u], "hipModuleLoad": [POINTER(p), c_char_p], "hipModuleGetFunction": [POINTER(p), p, c_char_p],
       "hipMalloc": [POINTER(p), c_size_t], "hipFree": [p], "hipMemcpy": [p, p, c_size_t, c_int],
       "hipModuleLaunchKernel": [p, u, u, u, u, u, u, u, p, POINTER(p), p], "hipDeviceSynchronize": [],
       "hipEventCreate": [POINTER(p)], "hipEventRecord": [p, p], "hipEventSynchronize": [p],
       "hipEventElapsedTime": [POINTER(c_float), p, p]}
for n, a in sig.items(): getattr(hip, n).argtypes = a
def call(n, *a):
    c = getattr(hip, n)(*a)
    if c: raise RuntimeError(f"{n} returned {c}")
call("hipInit", 0)
def load(path, name):
    mod, fn = p(), p()
    call("hipModuleLoad", byref(mod), os.fsencode(path)); call("hipModuleGetFunction", byref(fn), mod, name)
    return fn
NOCONV = int(os.environ.get('NOCONV', '0'))
TA = int(os.environ.get("T_A2", "128")); RA = int(os.environ.get("R_A2", "128"))
kern = {"kx": (load("/home/igor/opt/rdna4-amd-infer/engine/build-gfx1100/ie_kernels.hsaco", b"ie_gemm_kx"), 128, 128),
        "a2": (load(sys.argv[1], os.environ.get("KN","ie_gemm_a3").encode()), int(os.environ.get("R_A","128")), int(os.environ.get("T_A","128")))}
conv = load(sys.argv[1], os.environ.get("CN","ie_q8_f16p").encode())
start, end = p(), p(); call("hipEventCreate", byref(start)); call("hipEventCreate", byref(end))
rng = np.random.default_rng(5681)
def bench(kind, rows, cols, t):
    nb = cols // 32
    weights = rng.integers(0, 2**32, (5 if kind == 5 else 4) * rows * nb, dtype=np.uint32)
    sc = rng.integers(0, 64, rows * nb, dtype=np.uint16)
    if kind == 5: sc |= rng.integers(0, 64, rows * nb, dtype=np.uint16) << 8
    dd = rng.uniform(0.00001, 0.002, rows * (nb // 8) * 2).astype(np.float16)
    scales = np.concatenate((sc, dd.view(np.uint16)))
    q = rng.integers(-127, 128, (t, nb, 32), dtype=np.int8)
    dx = rng.uniform(0.00002, 0.005, (t, nb)).astype(np.float32)
    sa = q.sum(axis=-1, dtype=np.int32)
    x = np.concatenate((q.reshape(t, -1).view(np.uint8), dx.view(np.uint8), sa.view(np.uint8)), axis=1)
    y = np.empty((t, rows), dtype=np.float32)
    dev = []
    for arr in (weights, scales, x, y):
        ptr = p(); call("hipMalloc", byref(ptr), arr.nbytes); call("hipMemcpy", ptr, arr.ctypes.data, arr.nbytes, 1); dev.append(ptr)
    args = (*dev, u(rows), u(nb), p(), p(), u(t), u(0), u(0), u(nb * 40), u(rows * 4), u(1), u(kind), p(), u(0))
    params = (p * len(args))(*(cast(byref(a), p) for a in args))
    xh = p(); call("hipMalloc", byref(xh), t * nb * 64)
    cargs = (dev[2], xh, u(nb), u(t), u(nb * 40)); cparams = (p * 5)(*(cast(byref(a), p) for a in cargs))
    args3 = (dev[0], dev[1], xh, dev[3], u(rows), u(nb), p(), p(), u(t), u(0), u(0), u(t), u(rows * 4), u(1), u(kind), p(), u(0))
    params3 = (p * len(args3))(*(cast(byref(a), p) for a in args3))
    call("hipModuleLaunchKernel", conv, (nb * t + 255) // 256, 1, 1, 256, 1, 1, 0, None, cparams, None)
    call("hipEventRecord", start, None)
    for _ in range(20): call("hipModuleLaunchKernel", conv, (nb * t + 255) // 256, 1, 1, 256, 1, 1, 0, None, cparams, None)
    call("hipEventRecord", end, None); call("hipEventSynchronize", end)
    cms = c_float(); call("hipEventElapsedTime", byref(cms), start, end)
    res, times = {}, {k: [] for k in kern}
    for trial in range(int(os.environ.get("TRIALS", "8"))):
        for tag in (list(kern) if trial % 2 == 0 else list(reversed(kern))):
            fn, R, TT = kern[tag]
            def launch():
                if tag == "a2" and not NOCONV: call("hipModuleLaunchKernel", conv, (nb * t + 255) // 256, 1, 1, 256, 1, 1, 0, None, cparams, None)
                call("hipModuleLaunchKernel", fn, (rows + R - 1) // R, (t + TT - 1) // TT, 1, 256, 1, 1, 0, None, params3 if tag == "a2" else params, None)
            if trial == 0:
                launch(); call("hipDeviceSynchronize"); r = np.empty_like(y); call("hipMemcpy", r.ctypes.data, dev[3], y.nbytes, 2); res[tag] = r
            call("hipEventRecord", start, None)
            for _ in range(20): launch()
            call("hipEventRecord", end, None); call("hipEventSynchronize", end)
            ms = c_float(); call("hipEventElapsedTime", byref(ms), start, end); times[tag].append(ms.value / 20)
    for ptr in dev + [xh]: call("hipFree", ptr)
    a, b = res["a2"].astype(np.float64), res["kx"].astype(np.float64)
    if os.environ.get("REF"):
        W = np.zeros((rows, nb * 32))
        nib = weights[:rows * nb * 4].view(np.uint8).reshape(rows, nb, 16)
        qv = np.concatenate((nib & 15, nib >> 4), axis=2).astype(np.int64)
        if kind == 5:
            hw = weights[rows * nb * 4:].reshape(rows, nb)
            bits = (hw[:, :, None] >> np.arange(32, dtype=np.uint32)) & 1
            qv = qv + 16 * bits.astype(np.int64)
        dd2 = dd.astype(np.float64).reshape(rows, nb // 8, 2)
        d = np.repeat(dd2[:, :, 0], 8, axis=1); dm = np.repeat(dd2[:, :, 1], 8, axis=1)
        s6 = (sc & 63).astype(np.float64).reshape(rows, nb); m6 = (sc >> 8).astype(np.float64).reshape(rows, nb)
        if kind == 5: W = (d * s6)[:, :, None] * qv - (dm * m6)[:, :, None]
        else:
            kv = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float64)
            W = (d * (s6 - 32))[:, :, None] * kv[qv]
        X = q.astype(np.float64) * dx.astype(np.float64)[:, :, None]
        ref = X.reshape(t, -1) @ W.reshape(rows, -1).T
        rr = np.sqrt((ref * ref).mean())
        print(f"   vs f64 ref: kx rms err/rms={np.sqrt(((b-ref)**2).mean())/rr:.2e} max={np.abs(b-ref).max()/rr:.2e} | a2 rms={np.sqrt(((a-ref)**2).mean())/rr:.2e} max={np.abs(a-ref).max()/rr:.2e}")
    rel = np.abs(a - b).max() / np.sqrt((b * b).mean())
    mk = {k: median(v) for k, v in times.items()}
    print(f"kind={kind} {rows}x{cols} t={t} maxerr/rms={rel:.2e} finite={np.isfinite(a).all()} ms: kx={mk['kx']:.4f} a2={mk['a2']:.4f} "
          f"speedup={mk['kx']/mk['a2']:.3f} a2 TMAC/s={rows*cols*t/mk['a2']/1e9:.1f} conv={cms.value/20:.4f}", flush=True)
shapes = [tuple(int(v) for v in s.split(",")) for s in sys.argv[2:]] or [(5, 5120, 17408, 512), (6, 5120, 17408, 512), (5, 17408, 5120, 512), (5, 10240, 5120, 512), (5, 135, 256, 129)]
for s in shapes: bench(*s)
