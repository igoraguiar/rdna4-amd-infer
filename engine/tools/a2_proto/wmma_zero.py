"""wmma_zero.py -- does a gfx11 WMMA's f32 result depend on B[k] where A[k] = 0?

  python3 wmma_zero.py            (builds the one-WMMA kernel in a temporary directory with /opt/rocm)

One v_wmma_f32_16x16x16_f16 per launch (C = 0). For a set of K indices ks, A[:, ks] = 0 and B[ks, :] is redrawn;
the script prints the fraction of the 256 C values whose bits change. An exact dot product gives 0.

Result on the RX 7900 XTX (2026-11-27): a single zero K changes 1-10% of C (more for the high k); a zero K pair
(2i, 2i + 1) or an aligned quad changes nothing; any set with a lone member of a pair does. ie_attn_long's P V
(A = P, 0 for masked keys) therefore depended on the V rows of keys the token does not see (AL_VZ fixes it).

Operand layout (probed here, wave32): lane n (and n + 16) holds A row n / B column n, element k = K index k;
C[m][n] is element m / 2 of lane n + 16 (m % 2).
"""
import ctypes as C
import os
import subprocess
import tempfile

import numpy as np

SRC = r"""
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
#define G __attribute__((address_space(1)))
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void wz(const G h16 *a, const G h16 *b, G v8f *c) {
  unsigned l = __builtin_amdgcn_workitem_id_x();
  c[l] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[l], b[l], (v8f)(0.0f));
}
"""


def build():
    out = os.path.join(tempfile.mkdtemp(prefix="wmma_zero_"), "wmma_zero.hsaco")
    src = out + ".c"
    open(src, "w").write(SRC)
    subprocess.check_call(["/opt/rocm/bin/amdclang", "-x", "c", "-std=c11", "--target=amdgcn-amd-amdhsa", "-mcpu=gfx1100",
                           "-nogpulib", "-O3", "-c", "-o", out + ".o", src])
    subprocess.check_call(["/opt/rocm/lib/llvm/bin/ld.lld", "-shared", "-o", out, out + ".o"])
    return out


H = C.CDLL("/opt/rocm/lib/libamdhip64.so")
H.hipModuleLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] * 3
H.hipMemcpy.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int]
H.hipMalloc.argtypes = [C.c_void_p, C.c_size_t]
H.hipFree.argtypes = [C.c_void_p]


def ck(e):
    assert e == 0, "hip error %d" % e


mod, fn = C.c_void_p(), C.c_void_p()
ck(H.hipModuleLoad(C.byref(mod), build().encode()))
ck(H.hipModuleGetFunction(C.byref(fn), mod, b"wz"))


def dev(x):
    p = C.c_void_p()
    ck(H.hipMalloc(C.byref(p), x.nbytes))
    ck(H.hipMemcpy(p, x.ctypes.data, x.nbytes, 1))
    return p


def mm(A, B):
    """C = A B (16 x 16 fp16 in, f32 out) by one WMMA."""
    a = np.ascontiguousarray(np.concatenate([A, A]), dtype=np.float16)  # (contiguous: B.T is not)
    b = np.ascontiguousarray(np.concatenate([B.T, B.T]), dtype=np.float16)
    o = np.zeros((32, 8), np.float32)
    pa, pb, pc = dev(a), dev(b), dev(o)
    ptrs = (C.c_void_p * 3)(*[C.addressof(x) for x in (pa, pb, pc)])
    ck(H.hipModuleLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, None, ptrs, None))
    ck(H.hipMemcpy(o.ctypes.data, pc, o.nbytes, 2))
    for p in (pa, pb, pc):
        ck(H.hipFree(p))
    m = np.arange(16)[:, None]
    n = np.arange(16)[None, :]
    return o[n + 16 * (m % 2), m // 2]


rng = np.random.default_rng(5)


def frac(ks, n=60):
    tot = 0
    for _ in range(n):
        A = rng.standard_normal((16, 16)).astype(np.float16)
        A[:, ks] = 0
        B = rng.standard_normal((16, 16)).astype(np.float16)
        B2 = B.copy()
        B2[ks, :] = rng.standard_normal((len(ks), 16)).astype(np.float16)
        tot += (mm(A, B).view(np.uint32) != mm(A, B2).view(np.uint32)).sum()
    return tot / (n * 256)


A = rng.standard_normal((16, 16)).astype(np.float16)
B = rng.standard_normal((16, 16)).astype(np.float16)
print("layout check, max |C - A B|: %.2e" % np.abs(mm(A, B) - A.astype(np.float64) @ B.astype(np.float64)).max())
print("one zero K:", " ".join("%d:%.2f" % (k, frac([k])) for k in range(16)))
for ks in ([14, 15], [12, 13, 14, 15], [0, 1, 2, 3], [13, 14, 15], [1, 3, 5, 7], list(range(9, 16))):
    print("zero K %-24s fraction of C changed %.3f" % (ks, frac(ks)))
