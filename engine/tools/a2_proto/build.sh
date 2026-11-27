#!/bin/sh
# usage: build.sh out.hsaco [-DA2_...]
set -e
cd "$(dirname "$0")"
out=$1; shift
/opt/rocm/bin/amdclang -x c -std=c11 -Wall -Wextra --target=amdgcn-amd-amdhsa -mcpu=gfx1100 -nogpulib -O3 "$@" -S -emit-llvm -o $out.ll.tmp ${SRC:-a2.c}
sed -E '/^attributes #[0-9]+ = \{.*"target-cpu"/ s/"target-cpu"/"amdgpu-flat-work-group-size"="256,256" "target-cpu"/' $out.ll.tmp > $out.ll
/opt/rocm/bin/amdclang -nogpulib --target=amdgcn-amd-amdhsa -mcpu=gfx1100 -O3 -c -o $out.o $out.ll -Rpass-analysis=kernel-resource-usage 2>&1 | grep -E "VGPRs:|SGPRs|Spill|LDS|Occupancy" | sed 's/.*remark: //'
/opt/rocm/lib/llvm/bin/ld.lld -shared -o $out $out.o
rm -f $out.ll.tmp
