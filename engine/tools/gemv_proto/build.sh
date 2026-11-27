#!/bin/sh
# usage: build.sh SRC out.hsaco [-D...]
set -e
cd "$(dirname "$0")"
src=$1 out=$2; shift 2
/opt/rocm/bin/amdclang -x c -std=c11 -Wall -Wextra --target=amdgcn-amd-amdhsa -mcpu=gfx1100 -nogpulib -O3 "$@" -S -emit-llvm -o $out.ll.tmp $src
sed -E '/^attributes #[0-9]+ = \{.*"target-cpu"/ s/"target-cpu"/"amdgpu-flat-work-group-size"="256,256" "target-cpu"/' $out.ll.tmp > $out.ll
/opt/rocm/bin/amdclang -nogpulib --target=amdgcn-amd-amdhsa -mcpu=gfx1100 -O3 -c -o $out.o $out.ll -Rpass-analysis=kernel-resource-usage 2>&1 | grep -E "Function Name|VGPRs:|SGPRs:|Spill|Occupancy" | sed 's/.*remark: //'
/opt/rocm/lib/llvm/bin/ld.lld -shared -o $out $out.o
rm -f $out.ll.tmp $out.ll $out.o
