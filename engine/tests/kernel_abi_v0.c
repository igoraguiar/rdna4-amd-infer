/* Loadable, deliberately incompatible module for the startup ABI check. */
__attribute__((address_space(4), visibility("protected"), used))
const unsigned int ie_kernel_abi_version = 0u;
__attribute__((amdgpu_kernel, visibility("protected"))) void probe(void) {}
