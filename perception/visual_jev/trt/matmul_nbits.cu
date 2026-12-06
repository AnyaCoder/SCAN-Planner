#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstring>
#include <string>
#include <vector>

using namespace nvinfer1;

namespace visualjev {
constexpr char kType[] = "VisualJevMatMulNBits";
constexpr char kVersion[] = "1";

size_t aligned(size_t bytes) { return (bytes + 255) & ~size_t(255); }

int rows(const Dims& dims) {
    int count = 1;
    for (int i = 0; i + 1 < dims.nbDims; ++i) {
        if (dims.d[i] <= 0) return 1;
        count *= dims.d[i];
    }
    return count;
}

__global__ void dequantize(const unsigned char* packed, const float* scales,
                           half* weight, int K, int N, int block) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K * N) return;
    const int n = i / K, k = i % K, blocks = (K + block - 1) / block;
    const int group = n * blocks + k / block;
    const int offset = group * (block / 2) + (k % block) / 2;
    const int q = ((packed[offset] >> (4 * (k & 1))) & 15) - 8;
    weight[i] = __float2half_rn(q * scales[group]);
}

__global__ void convertToHalf(const float* input, half* output, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = __float2half_rn(input[i]);
}

class MatMulNBits final : public IPluginV2DynamicExt {
public:
    MatMulNBits(int k, int n, int block) : k_(k), n_(n), block_(block) {}
    MatMulNBits(const void* data, size_t size) {
        int values[3]{};
        if (size == sizeof(values)) std::memcpy(values, data, sizeof(values));
        k_ = values[0]; n_ = values[1]; block_ = values[2];
    }
    ~MatMulNBits() override { release(); }

    const char* getPluginType() const noexcept override { return kType; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    int getNbOutputs() const noexcept override { return 1; }
    int initialize() noexcept override { return 0; }
    void terminate() noexcept override { release(); }
    size_t getSerializationSize() const noexcept override { return 3 * sizeof(int); }
    void serialize(void* buffer) const noexcept override {
        const int values[] = {k_, n_, block_};
        std::memcpy(buffer, values, sizeof(values));
    }
    void destroy() noexcept override { delete this; }
    IPluginV2DynamicExt* clone() const noexcept override {
        auto* copy = new MatMulNBits(k_, n_, block_);
        copy->setPluginNamespace(ns_.c_str());
        return copy;
    }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns ? ns : ""; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }

    DataType getOutputDataType(int, const DataType* inputTypes, int) const noexcept override {
        return inputTypes[0];
    }
    DimsExprs getOutputDimensions(int, const DimsExprs* inputs, int,
                                  IExprBuilder& builder) noexcept override {
        DimsExprs output = inputs[0];
        output.d[output.nbDims - 1] = builder.constant(n_);
        return output;
    }
    bool supportsFormatCombination(int position, const PluginTensorDesc* desc,
                                    int nbInputs, int) noexcept override {
        if (nbInputs != 3 || desc[position].format != TensorFormat::kLINEAR) return false;
        if (position == 0) return desc[0].type == DataType::kFLOAT || desc[0].type == DataType::kHALF;
        if (position == 1) return desc[1].type == DataType::kINT32;
        if (position == 2) return desc[2].type == DataType::kFLOAT;
        return desc[position].type == desc[0].type;
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int,
                         const DynamicPluginTensorDesc*, int) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc* inputs, int,
                            const PluginTensorDesc*, int) const noexcept override {
        const int m = rows(inputs[0].dims);
        const size_t weightBytes = aligned(size_t(k_) * n_ * sizeof(half));
        const size_t activationBytes = inputs[0].type == DataType::kFLOAT
            ? aligned(size_t(m) * k_ * sizeof(half)) : 0;
        return weightBytes + activationBytes;
    }

    int enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc*,
                const void* const* inputs, void* const* outputs, void* workspace,
                cudaStream_t stream) noexcept override {
        const int m = rows(inputDesc[0].dims);
        if (k_ <= 0 || n_ <= 0 || m <= 0 || !workspace) return 1;

        half* weight = residentWeight(inputs, stream);
        const size_t weightBytes = aligned(size_t(k_) * n_ * sizeof(half));
        half* activationHalf = nullptr;
        if (inputDesc[0].type == DataType::kFLOAT) {
            activationHalf = reinterpret_cast<half*>(static_cast<char*>(workspace) + weightBytes);
            convertToHalf<<<(m * k_ + 255) / 256, 256, 0, stream>>>(
                static_cast<const float*>(inputs[0]), activationHalf, m * k_);
            if (cudaPeekAtLastError() != cudaSuccess) return 1;
        } else {
            activationHalf = const_cast<half*>(static_cast<const half*>(inputs[0]));
        }

        if (!weight) {
            weight = static_cast<half*>(workspace);
            dequantize<<<(k_ * n_ + 255) / 256, 256, 0, stream>>>(
                static_cast<const unsigned char*>(inputs[1]),
                static_cast<const float*>(inputs[2]), weight, k_, n_, block_);
            if (cudaPeekAtLastError() != cudaSuccess) return 1;
        } else if (cacheStream_ != stream) {
            if (cudaStreamWaitEvent(stream, cacheReady_, 0) != cudaSuccess) return 1;
        }

        if (!handle_ && cublasCreate(&handle_) != CUBLAS_STATUS_SUCCESS) return 1;
        if (handleStream_ != stream) {
            if (cublasSetStream(handle_, stream) != CUBLAS_STATUS_SUCCESS) return 1;
            handleStream_ = stream;
        }
        const float alpha = 1.f, beta = 0.f;
        const cudaDataType_t outputType = inputDesc[0].type == DataType::kHALF ? CUDA_R_16F : CUDA_R_32F;
        cublasGemmAlgo_t algorithm = CUBLAS_GEMM_ALGO2_TENSOR_OP;
        const auto status = cublasGemmEx(handle_, CUBLAS_OP_T, CUBLAS_OP_N, n_, m, k_,
            &alpha, weight, CUDA_R_16F, k_, activationHalf, CUDA_R_16F, k_, &beta,
            outputs[0], outputType, n_, CUBLAS_COMPUTE_32F, algorithm);
        return status == CUBLAS_STATUS_SUCCESS ? 0 : 1;
    }

    void attachToContext(cudnnContext*, cublasContext*, IGpuAllocator*) noexcept override {}
    void detachFromContext() noexcept override {}

private:
    half* residentWeight(const void* const* inputs, cudaStream_t stream) noexcept {
        if (cachedWeight_ || cacheUnavailable_) return cachedWeight_;
        cacheUnavailable_ = true;
        if (cudaMalloc(reinterpret_cast<void**>(&cachedWeight_), size_t(k_) * n_ * sizeof(half)) == cudaSuccess) {
            dequantize<<<(k_ * n_ + 255) / 256, 256, 0, stream>>>(
                static_cast<const unsigned char*>(inputs[1]),
                static_cast<const float*>(inputs[2]), cachedWeight_, k_, n_, block_);
            if (cudaPeekAtLastError() == cudaSuccess &&
                cudaEventCreateWithFlags(&cacheReady_, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventRecord(cacheReady_, stream) == cudaSuccess) {
                cacheStream_ = stream;
                cacheUnavailable_ = false;
                return cachedWeight_;
            }
        }
        cudaGetLastError();
        if (cacheReady_) cudaEventDestroy(cacheReady_);
        if (cachedWeight_) cudaFree(cachedWeight_);
        cacheReady_ = nullptr; cachedWeight_ = nullptr;
        return nullptr;
    }

    void release() noexcept {
        if (cacheReady_) cudaEventDestroy(cacheReady_);
        cacheReady_ = nullptr;
        cacheStream_ = nullptr;
        if (cachedWeight_) cudaFree(cachedWeight_);
        cachedWeight_ = nullptr;
        if (handle_) cublasDestroy(handle_);
        handle_ = nullptr;
        handleStream_ = nullptr;
    }

    int k_{0}, n_{0}, block_{32};
    std::string ns_;
    half* cachedWeight_{nullptr};
    cudaEvent_t cacheReady_{nullptr};
    cublasHandle_t handle_{nullptr};
    cudaStream_t cacheStream_{nullptr};
    cudaStream_t handleStream_{nullptr};
    bool cacheUnavailable_{false};
};

class MatMulNBitsCreator final : public IPluginCreator {
public:
    MatMulNBitsCreator() {
        for (const auto* name : {"K", "N", "block_size", "bits"})
            fields_.push_back(PluginField{name, nullptr, PluginFieldType::kINT32, 1});
        collection_.nbFields = static_cast<int>(fields_.size());
        collection_.fields = fields_.data();
    }
    const char* getPluginName() const noexcept override { return kType; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &collection_; }
    IPluginV2* createPlugin(const char*, const PluginFieldCollection* fields) noexcept override {
        int k = 0, n = 0, block = 32, bits = 4;
        for (int i = 0; i < fields->nbFields; ++i) {
            const auto& field = fields->fields[i];
            if (!field.data) continue;
            const int value = *static_cast<const int*>(field.data);
            if (!std::strcmp(field.name, "K")) k = value;
            else if (!std::strcmp(field.name, "N")) n = value;
            else if (!std::strcmp(field.name, "block_size")) block = value;
            else if (!std::strcmp(field.name, "bits")) bits = value;
        }
        if (k <= 0 || n <= 0 || bits != 4 || block < 16 || block % 2) return nullptr;
        auto* plugin = new MatMulNBits(k, n, block);
        plugin->setPluginNamespace(ns_.c_str());
        return plugin;
    }
    IPluginV2* deserializePlugin(const char*, const void* data, size_t size) noexcept override {
        if (size != 3 * sizeof(int)) return nullptr;
        auto* plugin = new MatMulNBits(data, size);
        plugin->setPluginNamespace(ns_.c_str());
        return plugin;
    }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns ? ns : ""; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }

private:
    std::vector<PluginField> fields_;
    PluginFieldCollection collection_{};
    std::string ns_;
};

REGISTER_TENSORRT_PLUGIN(MatMulNBitsCreator);
} // namespace visualjev
