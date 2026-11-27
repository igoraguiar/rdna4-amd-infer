# launch gap: N dependent tiny kernels on a stream vs the same N captured in a HIP graph
from ctypes import CDLL, POINTER, byref, c_char_p, c_float, c_int, c_size_t, c_uint, c_void_p, cast
import os, sys
hip = CDLL("/opt/rocm/lib/libamdhip64.so"); p, u = c_void_p, c_uint
sig = {"hipInit": [u], "hipModuleLoad": [POINTER(p), c_char_p], "hipModuleGetFunction": [POINTER(p), p, c_char_p],
       "hipMalloc": [POINTER(p), c_size_t], "hipModuleLaunchKernel": [p, u, u, u, u, u, u, u, p, POINTER(p), p],
       "hipDeviceSynchronize": [], "hipEventCreate": [POINTER(p)], "hipEventRecord": [p, p], "hipEventSynchronize": [p],
       "hipEventElapsedTime": [POINTER(c_float), p, p], "hipStreamCreate": [POINTER(p)], "hipStreamBeginCapture": [p, c_int],
       "hipStreamEndCapture": [p, POINTER(p)], "hipGraphInstantiate": [POINTER(p), p, p, p, c_size_t], "hipGraphLaunch": [p, p],
       "hipStreamSynchronize": [p]}
for n, a in sig.items(): getattr(hip, n).argtypes = a
def call(n, *a):
    c = getattr(hip, n)(*a)
    if c: raise RuntimeError(f"{n} {c}")
call("hipInit", 0)
m, f = p(), p(); call("hipModuleLoad", byref(m), sys.argv[1].encode()); call("hipModuleGetFunction", byref(f), m, b"tiny")
y = p(); call("hipMalloc", byref(y), 4 * 65536)
st = p(); call("hipStreamCreate", byref(st))
e0, e1 = p(), p(); call("hipEventCreate", byref(e0)); call("hipEventCreate", byref(e1))
for groups in (1, 20, 640):
    n = u(groups * 256); args = (p * 2)(cast(byref(y), p), cast(byref(n), p))
    N = 650
    def burst():
        for _ in range(N): call("hipModuleLaunchKernel", f, groups, 1, 1, 256, 1, 1, 0, st, args, None)
    burst(); call("hipStreamSynchronize", st)
    call("hipEventRecord", e0, st); burst(); burst(); call("hipEventRecord", e1, st); call("hipEventSynchronize", e1)
    ms = c_float(); call("hipEventElapsedTime", byref(ms), e0, e1); t_stream = ms.value * 1000 / (2 * N)
    g, ge = p(), p()
    call("hipStreamBeginCapture", st, 0); burst(); call("hipStreamEndCapture", st, byref(g))
    call("hipGraphInstantiate", byref(ge), g, None, None, 0)
    call("hipGraphLaunch", ge, st); call("hipStreamSynchronize", st)
    call("hipEventRecord", e0, st); call("hipGraphLaunch", ge, st); call("hipGraphLaunch", ge, st); call("hipEventRecord", e1, st); call("hipEventSynchronize", e1)
    call("hipEventElapsedTime", byref(ms), e0, e1); t_graph = ms.value * 1000 / (2 * N)
    print(f"groups {groups}: stream {t_stream:.2f} us/kernel, graph {t_graph:.2f} us/kernel")
