#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include "fused_int4.cuh"

static cublasHandle_t cublasHandle = nullptr;

torch::Tensor fused(const torch::Tensor& activation, const torch::Tensor& packed,
                    const torch::Tensor& scales, int64_t block) {
    const auto rows = activation.size(0), K = activation.size(1), N = scales.size(0);
    auto output = torch::empty({rows, N}, activation.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    int status;
    if (activation.scalar_type() == torch::kFloat16)
        status = visualjev::runPacked<half>(activation.data_ptr(), packed.data_ptr(), scales.data_ptr(),
            output.data_ptr(), rows, K, N, block, stream);
    else if (activation.scalar_type() == torch::kFloat32)
        status = visualjev::runPacked<float>(activation.data_ptr(), packed.data_ptr(), scales.data_ptr(),
            output.data_ptr(), rows, K, N, block, stream);
    else TORCH_CHECK(false, "activation must be fp16 or fp32");
    TORCH_CHECK(status == 0, "Visual Jev INT4 kernel launch failed: ", status);
    return output;
}

__global__ void dequantizeAll(const unsigned char* packed, const float* scales,
                              half* weight, int K, int N, int block) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K * N) return;
    const int n = i / K, k = i % K, blocks = (K + block - 1) / block;
    const int group = n * blocks + k / block;
    const int offset = group * (block / 2) + (k % block) / 2;
    const int q = ((packed[offset] >> (4 * (k & 1))) & 15) - 8;
    weight[i] = __float2half_rn(q * scales[group]);
}

torch::Tensor legacy(const torch::Tensor& activation, const torch::Tensor& packed,
                     const torch::Tensor& scales, int64_t block) {
    const auto rows = activation.size(0), K = activation.size(1), N = scales.size(0);
    auto weight = torch::empty({N, K}, torch::TensorOptions().dtype(torch::kFloat16).device(activation.device()));
    auto stream = at::cuda::getCurrentCUDAStream();
    dequantizeAll<<<(K * N + 255) / 256, 256, 0, stream>>>(packed.data_ptr<unsigned char>(),
        scales.data_ptr<float>(), reinterpret_cast<half*>(weight.data_ptr()), K, N, block);
    auto x = activation.scalar_type() == torch::kFloat16 ? activation : activation.to(torch::kFloat16);
    auto y = torch::matmul(x, weight.transpose(0, 1));
    return activation.scalar_type() == torch::kFloat16 ? y : y.to(activation.scalar_type());
}

torch::Tensor cublasGemm(const torch::Tensor& activation, const torch::Tensor& weight,
                         int algorithm) {
    TORCH_CHECK(activation.scalar_type() == torch::kFloat16 && weight.scalar_type() == torch::kFloat16,
                "cuBLAS benchmark requires FP16 inputs");
    if (!cublasHandle) TORCH_CHECK(cublasCreate(&cublasHandle) == CUBLAS_STATUS_SUCCESS);
    auto output = torch::empty({activation.size(0), weight.size(0)}, activation.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(cublasSetStream(cublasHandle, stream) == CUBLAS_STATUS_SUCCESS);
    const float alpha = 1.f, beta = 0.f;
    const auto status = cublasGemmEx(cublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
        weight.size(0), activation.size(0), activation.size(1), &alpha,
        weight.data_ptr(), CUDA_R_16F, activation.size(1), activation.data_ptr(), CUDA_R_16F,
        activation.size(1), &beta, output.data_ptr(), CUDA_R_16F, weight.size(0),
        CUBLAS_COMPUTE_32F, static_cast<cublasGemmAlgo_t>(algorithm));
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cuBLAS status ", status, " for algorithm ", algorithm);
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("fused", &fused);
    module.def("legacy", &legacy);
    module.def("cublas_gemm", &cublasGemm);
}
