/* Bump when an existing kernel's launch arguments, shared buffer layouts or
 * megakernel call table change incompatibly. Optional new kernels are probed
 * individually by the host. All inference modules use the same ABI. */
#ifndef IE_KERNEL_ABI_H
#define IE_KERNEL_ABI_H

#define IE_KERNEL_ABI_VERSION 1u

#ifdef __AMDGCN__
__attribute__((address_space(4), visibility("protected"), used))
const unsigned int ie_kernel_abi_version = IE_KERNEL_ABI_VERSION;
#endif

#endif
