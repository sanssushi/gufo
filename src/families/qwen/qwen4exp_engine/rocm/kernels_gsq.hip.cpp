void NarrowBf16Weights(const void* x, void* out, std::size_t count,
                       hipStream_t stream) {
  hipLaunchKernelGGL((NarrowKernel<__half, hip_bfloat16>), dim3(Blocks(count)),
                     dim3(kThreads), 0, stream,
                     static_cast<const hip_bfloat16*>(x),
                     static_cast<__half*>(out), count);
