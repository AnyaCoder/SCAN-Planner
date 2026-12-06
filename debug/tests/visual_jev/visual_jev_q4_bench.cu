#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "marlin/kernel.cuh"

void mul(const torch::Tensor& a,const torch::Tensor& b,torch::Tensor& c,
         const torch::Tensor& scales,torch::Tensor& locks,int tileK,int tileN) {
    TORCH_CHECK(a.is_cuda() && a.scalar_type()==torch::kFloat16 && a.is_contiguous());
    int status=visualjev_marlin::marlin_cuda(a.data_ptr(),b.data_ptr(),c.data_ptr(),scales.data_ptr(),
        a.size(0),c.size(1),a.size(1),locks.data_ptr(),32,a.get_device(),
        at::cuda::getCurrentCUDAStream(),tileK,tileN,-1,16);
    TORCH_CHECK(status==0,"Q4 GEMM status ",status);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,module) {module.def("mul",&mul);}
