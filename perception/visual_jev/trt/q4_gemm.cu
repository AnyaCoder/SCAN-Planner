#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <cstring>
#include <string>
#include <vector>
#include "marlin/kernel.cuh"

namespace visualjev {
using namespace nvinfer1;

class Q4Gemm final : public IPluginV2DynamicExt {
public:
    Q4Gemm(int k, int n, int block) : k_(k), n_(n), block_(block) {}
    explicit Q4Gemm(const void* data) {
        int values[3]; std::memcpy(values, data, sizeof(values));
        k_=values[0]; n_=values[1]; block_=values[2];
    }
    const char* getPluginType() const noexcept override {return "VisualJevQ4Gemm";}
    const char* getPluginVersion() const noexcept override {return "1";}
    int getNbOutputs() const noexcept override {return 1;}
    int initialize() noexcept override {
        return cudaGetDevice(&device_) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, device_) == cudaSuccess ? 0 : 1;
    }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override {return 3*sizeof(int);}
    void serialize(void* data) const noexcept override {
        const int values[]{k_,n_,block_}; std::memcpy(data,values,sizeof(values));
    }
    void destroy() noexcept override {delete this;}
    IPluginV2DynamicExt* clone() const noexcept override {
        auto* plugin = new Q4Gemm(k_,n_,block_); plugin->ns_=ns_;
        plugin->device_=device_; plugin->sms_=sms_; return plugin;
    }
    void setPluginNamespace(const char* ns) noexcept override {ns_=ns ? ns : "";}
    const char* getPluginNamespace() const noexcept override {return ns_.c_str();}
    DataType getOutputDataType(int, const DataType*, int) const noexcept override {return DataType::kHALF;}
    DimsExprs getOutputDimensions(int, const DimsExprs* inputs, int, IExprBuilder& builder) noexcept override {
        DimsExprs result=inputs[0]; result.d[result.nbDims-1]=builder.constant(n_); return result;
    }
    bool supportsFormatCombination(int position, const PluginTensorDesc* desc, int count, int) noexcept override {
        return count == 3 && desc[position].format == TensorFormat::kLINEAR &&
            desc[position].type == (position == 1 ? DataType::kINT32 : DataType::kHALF);
    }
    void configurePlugin(const DynamicPluginTensorDesc*,int,const DynamicPluginTensorDesc*,int) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*,int,const PluginTensorDesc*,int) const noexcept override {
        return size_t(n_/128)*16*sizeof(int);
    }
    int enqueue(const PluginTensorDesc* desc,const PluginTensorDesc*,const void* const* inputs,
                void* const* outputs,void* workspace,cudaStream_t stream) noexcept override {
        int m=1;
        for(int i=0;i+1<desc[0].dims.nbDims;++i) m*=desc[0].dims.d[i];
        if(m==0) return 0;
        // Only a few KB of reduction locks; no full FP16 weight buffer exists.
        if(cudaMemsetAsync(workspace,0,getWorkspaceSize(nullptr,0,nullptr,0),stream)!=cudaSuccess) return 1;
        int status=visualjev_marlin::marlin_cuda(inputs[0],inputs[1],outputs[0],
            const_cast<void*>(inputs[2]),m,n_,k_,workspace,block_,device_,stream,-1,-1,sms_,16);
        return status ? status : (cudaPeekAtLastError()==cudaSuccess ? 0 : 1);
    }
    void attachToContext(cudnnContext*,cublasContext*,IGpuAllocator*) noexcept override {}
    void detachFromContext() noexcept override {}
private:
    int k_,n_,block_,device_{0},sms_{-1};
    std::string ns_;
};

class Q4GemmCreator final : public IPluginCreator {
public:
    Q4GemmCreator() {
        for(const char* name : {"K","N","block_size"}) fields_.push_back({name,nullptr,PluginFieldType::kINT32,1});
        collection_={int(fields_.size()),fields_.data()};
    }
    const char* getPluginName() const noexcept override {return "VisualJevQ4Gemm";}
    const char* getPluginVersion() const noexcept override {return "1";}
    const PluginFieldCollection* getFieldNames() noexcept override {return &collection_;}
    IPluginV2* createPlugin(const char*,const PluginFieldCollection* fields) noexcept override {
        int k=0,n=0,block=32;
        for(int i=0;i<fields->nbFields;++i) {
            const auto& f=fields->fields[i];
            if(!std::strcmp(f.name,"K")) k=*static_cast<const int*>(f.data);
            if(!std::strcmp(f.name,"N")) n=*static_cast<const int*>(f.data);
            if(!std::strcmp(f.name,"block_size")) block=*static_cast<const int*>(f.data);
        }
        if(k<=0 || n<=0 || k%128 || n%256 || block!=32) return nullptr;
        auto* plugin=new Q4Gemm(k,n,block);plugin->setPluginNamespace(ns_.c_str());return plugin;
    }
    IPluginV2* deserializePlugin(const char*,const void* data,size_t size) noexcept override {
        if(size!=3*sizeof(int)) return nullptr;
        auto* plugin=new Q4Gemm(data);plugin->setPluginNamespace(ns_.c_str());return plugin;
    }
    void setPluginNamespace(const char* ns) noexcept override {ns_=ns ? ns : "";}
    const char* getPluginNamespace() const noexcept override {return ns_.c_str();}
private:
    std::vector<PluginField> fields_;
    PluginFieldCollection collection_{};
    std::string ns_;
};
REGISTER_TENSORRT_PLUGIN(Q4GemmCreator);
} // namespace visualjev
