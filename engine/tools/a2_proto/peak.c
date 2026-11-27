typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
#define G __attribute__((address_space(1)))
#define K __attribute__((amdgpu_kernel, visibility("protected"))) void
K pk_f16(G float *out, unsigned n) {
  const unsigned t = __builtin_amdgcn_workitem_id_x();
  h16 a[2], b[4]; f8 c[8];
  for (int i = 0; i < 2; i++) a[i] = (h16)(_Float16)(t * 0.001f + i);
  for (int i = 0; i < 4; i++) b[i] = (h16)(_Float16)(t * 0.002f + i);
  for (int i = 0; i < 8; i++) c[i] = (f8)(0.0f);
  for (unsigned it = 0; it < n; it++) {
    for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) c[i * 4 + j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b[j], c[i * 4 + j]);
    __asm__ volatile("" : "+v"(a[0]), "+v"(b[0]));
  }
  float s = 0; for (int i = 0; i < 8; i++) s += c[i][0] + c[i][7];
  out[__builtin_amdgcn_workgroup_id_x() * 256 + t] = s;
}
K pk_i8(G float *out, unsigned n) {
  const unsigned t = __builtin_amdgcn_workitem_id_x();
  v4i a[2], b[4]; v8i c[8];
  for (int i = 0; i < 2; i++) a[i] = (v4i)(int)(t + i);
  for (int i = 0; i < 4; i++) b[i] = (v4i)(int)(t * 3 + i);
  for (int i = 0; i < 8; i++) c[i] = (v8i)(0);
  for (unsigned it = 0; it < n; it++) {
    for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) c[i * 4 + j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, a[i], 1, b[j], c[i * 4 + j], 0);
    __asm__ volatile("" : "+v"(a[0]), "+v"(b[0]));
  }
  float s = 0; for (int i = 0; i < 8; i++) s += (float)c[i][0] + (float)c[i][7];
  out[__builtin_amdgcn_workgroup_id_x() * 256 + t] = s;
}
