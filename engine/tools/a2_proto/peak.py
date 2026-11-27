from ctypes import *
import os
hip = CDLL("/opt/rocm/lib/libamdhip64.so"); p=c_void_p; u=c_uint
hip.hipModuleLoad.argtypes=[POINTER(p), c_char_p]; hip.hipModuleGetFunction.argtypes=[POINTER(p), p, c_char_p]
hip.hipMalloc.argtypes=[POINTER(p), c_size_t]; hip.hipModuleLaunchKernel.argtypes=[p,u,u,u,u,u,u,u,p,POINTER(p),p]
hip.hipEventCreate.argtypes=[POINTER(p)]; hip.hipEventRecord.argtypes=[p,p]; hip.hipEventSynchronize.argtypes=[p]
hip.hipEventElapsedTime.argtypes=[POINTER(c_float),p,p]
hip.hipInit(0); m=p(); assert hip.hipModuleLoad(byref(m), b"peak.hsaco")==0
out=p(); hip.hipMalloc(byref(out), 96*64*256*4)
e0,e1=p(),p(); hip.hipEventCreate(byref(e0)); hip.hipEventCreate(byref(e1))
for name in (b"pk_f16", b"pk_i8"):
  f=p(); hip.hipModuleGetFunction(byref(f), m, name)
  for wgs in (96*8, 96*16):
    n=u(20000); args=(p*2)(cast(byref(out),p), cast(byref(n),p))
    for rep in range(3):
      hip.hipEventRecord(e0,None); hip.hipModuleLaunchKernel(f,wgs,1,1,256,1,1,0,None,args,None); hip.hipEventRecord(e1,None); hip.hipEventSynchronize(e1)
      ms=c_float(); hip.hipEventElapsedTime(byref(ms),e0,e1)
    mac = wgs*8*20000*8*4096
    print(name.decode(), wgs, f"{ms.value:.2f} ms  {mac/ms.value/1e9:.1f} T MAC/s")
