#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <cstring>
#include <string>
#include <vector>

namespace visualjev {
using namespace nvinfer1;

// Keep the residual stream and the reduction in FP32. Squaring large residuals
// in FP16 overflows before the final norm, turning complete token rows to zero.
__global__ void rmsNorm(const float* input, const float* residual, const float* gamma,
                        const float* bias, float* output, float* sumOutput, int width, float epsilon) {
    const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const size_t base = size_t(row) * width;
    float sum = 0.f;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        const float value = input[base + col] + (residual ? residual[base + col] : 0.f);
        sum += bias ? value : value * value;
    }
    for (int delta = 16; delta; delta /= 2) sum += __shfl_down_sync(0xffffffff, sum, delta);
    __shared__ float partial[8];
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < blockDim.x / 32 ? partial[lane] : 0.f;
        for (int delta = 16; delta; delta /= 2) sum += __shfl_down_sync(0xffffffff, sum, delta);
        if (lane == 0) partial[0] = bias ? sum / width : rsqrtf(sum / width + epsilon);
    }
    __syncthreads();
    const float mean = bias ? partial[0] : 0.f;
    if (bias) {
        sum = 0.f;
        for (int col = threadIdx.x; col < width; col += blockDim.x) {
            const float value = input[base + col] + (residual ? residual[base + col] : 0.f) - mean;
            sum += value * value;
        }
        for (int delta = 16; delta; delta /= 2) sum += __shfl_down_sync(0xffffffff, sum, delta);
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            sum = lane < blockDim.x / 32 ? partial[lane] : 0.f;
            for (int delta = 16; delta; delta /= 2) sum += __shfl_down_sync(0xffffffff, sum, delta);
            if (lane == 0) partial[0] = rsqrtf(sum / width + epsilon);
        }
        __syncthreads();
    }
    const float reciprocal = partial[0];
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        const float value = input[base + col] + (residual ? residual[base + col] : 0.f);
        output[base + col] = ((value - mean) * reciprocal) * gamma[col] + (bias ? bias[col] : 0.f);
        if (sumOutput) sumOutput[base + col] = value;
    }
}

class RmsNorm final : public IPluginV2DynamicExt {
public:
    RmsNorm(float epsilon, int residual) : epsilon_(epsilon), residual_(residual) {}
    explicit RmsNorm(const void* data) {
        std::memcpy(&epsilon_, data, sizeof(float));
        std::memcpy(&residual_, static_cast<const char*>(data) + sizeof(float), sizeof(int));
    }
    const char* getPluginType() const noexcept override { return "VisualJevRmsNorm"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    int getNbOutputs() const noexcept override { return (residual_ & 1) ? 2 : 1; }
    int initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return sizeof(float) + sizeof(int); }
    void serialize(void* data) const noexcept override {
        std::memcpy(data, &epsilon_, sizeof(float));
        std::memcpy(static_cast<char*>(data) + sizeof(float), &residual_, sizeof(int));
    }
    void destroy() noexcept override { delete this; }
    IPluginV2DynamicExt* clone() const noexcept override {
        auto* plugin = new RmsNorm(epsilon_, residual_); plugin->ns_ = ns_; return plugin;
    }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns ? ns : ""; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    DataType getOutputDataType(int, const DataType*, int) const noexcept override { return DataType::kFLOAT; }
    DimsExprs getOutputDimensions(int, const DimsExprs* inputs, int, IExprBuilder&) noexcept override {
        return inputs[0];
    }
    bool supportsFormatCombination(int position, const PluginTensorDesc* desc, int, int) noexcept override {
        return desc[position].type == DataType::kFLOAT && desc[position].format == TensorFormat::kLINEAR;
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int, const DynamicPluginTensorDesc*, int) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*, int, const PluginTensorDesc*, int) const noexcept override { return 0; }
    int enqueue(const PluginTensorDesc* desc, const PluginTensorDesc*, const void* const* inputs,
                void* const* outputs, void*, cudaStream_t stream) noexcept override {
        int count = 1;
        for (int i = 0; i + 1 < desc[0].dims.nbDims; ++i) count *= desc[0].dims.d[i];
        const int width = desc[0].dims.d[desc[0].dims.nbDims - 1];
        if (count == 0) return 0;
        const int residual = residual_ & 1;
        const int gammaIndex = residual ? 2 : 1;
        rmsNorm<<<count, width <= 128 ? 128 : 256, 0, stream>>>(
            static_cast<const float*>(inputs[0]), residual ? static_cast<const float*>(inputs[1]) : nullptr,
            static_cast<const float*>(inputs[gammaIndex]), (residual_ & 2) ? static_cast<const float*>(inputs[gammaIndex + 1]) : nullptr,
            static_cast<float*>(outputs[0]), residual ? static_cast<float*>(outputs[1]) : nullptr, width, epsilon_);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
    void attachToContext(cudnnContext*, cublasContext*, IGpuAllocator*) noexcept override {}
    void detachFromContext() noexcept override {}
private:
    float epsilon_;
    int residual_;
    std::string ns_;
};

class RmsNormCreator final : public IPluginCreator {
public:
    RmsNormCreator() {
        fields_.push_back(PluginField{"epsilon", nullptr, PluginFieldType::kFLOAT32, 1});
        fields_.push_back(PluginField{"residual", nullptr, PluginFieldType::kINT32, 1});
        fields_.push_back(PluginField{"center", nullptr, PluginFieldType::kINT32, 1});
        collection_ = {int(fields_.size()), fields_.data()};
    }
    const char* getPluginName() const noexcept override { return "VisualJevRmsNorm"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &collection_; }
    IPluginV2* createPlugin(const char*, const PluginFieldCollection* fields) noexcept override {
        float epsilon = 1e-6f; int residual = 0, center = 0;
        for (int i = 0; i < fields->nbFields; ++i) {
            const auto& field = fields->fields[i];
            if (!std::strcmp(field.name, "epsilon")) epsilon = *static_cast<const float*>(field.data);
            if (!std::strcmp(field.name, "residual")) residual = *static_cast<const int*>(field.data);
            if (!std::strcmp(field.name, "center")) center = *static_cast<const int*>(field.data);
        }
        auto* plugin = new RmsNorm(epsilon, residual | (center << 1)); plugin->setPluginNamespace(ns_.c_str()); return plugin;
    }
    IPluginV2* deserializePlugin(const char*, const void* data, size_t size) noexcept override {
        if (size != sizeof(float) + sizeof(int)) return nullptr;
        auto* plugin = new RmsNorm(data); plugin->setPluginNamespace(ns_.c_str()); return plugin;
    }
    void setPluginNamespace(const char* ns) noexcept override { ns_ = ns ? ns : ""; }
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
private:
    std::vector<PluginField> fields_;
    PluginFieldCollection collection_{};
    std::string ns_;
};
REGISTER_TENSORRT_PLUGIN(RmsNormCreator);
} // namespace visualjev
