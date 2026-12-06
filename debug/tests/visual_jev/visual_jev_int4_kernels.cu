#include "fused_int4.cuh"

template int visualjev::runPacked<float>(const void*, const void*, const void*, void*,
                                         int, int, int, int, cudaStream_t);
template int visualjev::runPacked<half>(const void*, const void*, const void*, void*,
                                        int, int, int, int, cudaStream_t);
