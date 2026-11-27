#define G __attribute__((address_space(1)))
#define KERNEL __attribute__((amdgpu_kernel, visibility("protected"))) void
KERNEL tiny(G float *y, unsigned n) { unsigned i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x(); if (i < n) y[i] = y[i] * 0.5f + 1.0f; }
