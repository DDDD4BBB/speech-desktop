#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#define CUDA_API extern "C" __declspec(dllexport)
#else
#define CUDA_API extern "C" __attribute__((visibility("default")))
#endif

namespace {
using namespace nvinfer1;
thread_local char lastError[1024]{};

template<class F> int invoke(F action) noexcept {
    try {
        action();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(lastError, sizeof(lastError), "%s", e.what());
    } catch (...) {
        std::snprintf(lastError, sizeof(lastError), "Unknown CUDA adapter error");
    }
    return 1;
}

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

void cudaCheck(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

class DeviceScope {
    int previous;
    int device;
public:
    explicit DeviceScope(int index) : device(index) {
        cudaCheck(cudaGetDevice(&previous));
        if (previous != device) cudaCheck(cudaSetDevice(device));
    }
    ~DeviceScope() { if (previous != device) cudaSetDevice(previous); }
};

class Logger final : public ILogger {
    std::mutex mutex;
    char error[1024]{};
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity > Severity::kERROR) return;
        std::lock_guard<std::mutex> lock(mutex);
        std::snprintf(error, sizeof(error), "%s", message);
    }
    void require(bool ok, const char* operation) {
        if (ok) return;
        std::lock_guard<std::mutex> lock(mutex);
        throw std::runtime_error(std::string(operation) + ": " + error);
    }
};

struct Port {
    std::string name;
    int type = 0;
    void* gpu = nullptr;
    size_t capacity = 0;
    ~Port() { if (gpu) cudaFree(gpu); }

    size_t bytes(Dims shape) const {
        check(shape.nbDims >= 0 && shape.nbDims <= Dims::MAX_DIMS, "Invalid tensor rank: " + name);
        size_t size = type == 0 ? 4 : 8;
        for (int i = 0; i < shape.nbDims; ++i) {
            auto dim = shape.d[i];
            check(dim > 0 && size <= (1ULL << 30) / dim, "Invalid tensor shape: " + name);
            size *= dim;
        }
        return size;
    }
};

struct Stream {
    cudaStream_t handle = nullptr;
    ~Stream() { if (handle) cudaStreamDestroy(handle); }
};

struct Graph {
    int device;
    Logger logger;
    std::unique_ptr<IRuntime> runtime;
    std::unique_ptr<ICudaEngine> engine;
    std::vector<std::unique_ptr<Port>> ports[2];
    Stream stream;
    std::unique_ptr<IExecutionContext> context;

    Graph(int index, const std::filesystem::path& path) : device(index) {
        runtime.reset(createInferRuntime(logger));
        logger.require(bool(runtime), "Cannot create TensorRT runtime");
        {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            auto size = file.tellg();
            check(size > 0, "Cannot read TensorRT engine");
            std::vector<char> plan(static_cast<size_t>(size));
            file.seekg(0);
            check(bool(file.read(plan.data(), plan.size())), "Cannot read TensorRT engine");
            engine.reset(runtime->deserializeCudaEngine(plan.data(), plan.size()));
            logger.require(bool(engine), "Cannot deserialize TensorRT engine");
        }
        context.reset(engine->createExecutionContext());
        logger.require(bool(context), "Cannot create TensorRT execution context");
        auto orderPath = path;
        orderPath.replace_extension(".ports");
        std::ifstream names(orderPath);
        check(bool(names), "Cannot read TensorRT port order");
        std::unordered_set<std::string> seen;
        for (int k = 0; k < 2; ++k) {
            int count = 0;
            check(bool(names >> count) && count > 0 && count <= engine->getNbIOTensors(),
                  "Invalid TensorRT port count");
            for (int i = 0; i < count; ++i) {
                auto port = std::make_unique<Port>();
                check(bool(names >> std::quoted(port->name)) && seen.insert(port->name).second,
                      "Invalid or duplicate TensorRT port name");
                auto name = port->name.c_str();
                auto mode = k ? TensorIOMode::kOUTPUT : TensorIOMode::kINPUT;
                check(engine->getTensorIOMode(name) == mode, "Invalid port: " + port->name);
                auto type = engine->getTensorDataType(name);
                check(type == DataType::kFLOAT || type == DataType::kINT64, "Unsupported type: " + port->name);
                check(engine->getTensorLocation(name) == TensorLocation::kDEVICE &&
                      engine->getTensorFormat(name) == TensorFormat::kLINEAR, "Unsupported layout: " + port->name);
                port->type = type == DataType::kFLOAT ? 0 : 1;
                auto shape = context->getTensorShape(name);
                bool dynamic = false;
                for (int axis = 0; axis < shape.nbDims; ++axis) dynamic |= shape.d[axis] < 0;
                auto capacity = k && dynamic ? context->getMaxOutputSize(name) : int64_t(port->bytes(shape));
                check(capacity > 0 && capacity <= (1LL << 30), "Invalid capacity: " + port->name);
                port->capacity = static_cast<size_t>(capacity);
                cudaCheck(cudaMalloc(&port->gpu, port->capacity));
                logger.require(context->setTensorAddress(name, port->gpu), "Cannot bind TensorRT port");
                ports[k].push_back(std::move(port));
            }
        }
        check(seen.size() == static_cast<size_t>(engine->getNbIOTensors()), "Incomplete TensorRT port list");
        cudaCheck(cudaStreamCreate(&stream.handle));
    }
};

struct PortInfo {
    int type;
    int rank;
    int64_t dims[8];
};
static_assert(Dims::MAX_DIMS <= 8);

struct Input {
    const void* data;
    size_t size;
};
}

CUDA_API const char* speech_cuda_v1_error() noexcept { return lastError; }

CUDA_API int speech_cuda_v1_count(int* count) noexcept {
    return invoke([&] {
        auto status = cudaGetDeviceCount(count);
        if (status == cudaErrorNoDevice) *count = 0;
        else cudaCheck(status);
    });
}

CUDA_API int speech_cuda_v1_device(int index, char* name, char* key) noexcept {
    return invoke([&] {
        cudaDeviceProp property{};
        cudaCheck(cudaGetDeviceProperties(&property, index));
        std::memcpy(name, property.name, sizeof(property.name));
        name[255] = '\0';
        static constexpr char hex[] = "0123456789abcdef";
        static_assert(sizeof(property.name) == 256 && sizeof(property.uuid.bytes) == 16);
        for (size_t i = 0; i < 16; ++i) {
            auto byte = static_cast<unsigned char>(property.uuid.bytes[i]);
            key[i * 2] = hex[byte >> 4];
            key[i * 2 + 1] = hex[byte & 15];
        }
        key[32] = '\0';
    });
}

CUDA_API int speech_cuda_v1_open(int index, const char* path, Graph** graph, int* counts) noexcept {
    return invoke([&] {
        DeviceScope device(index);
        auto opened = std::make_unique<Graph>(index, std::filesystem::u8path(path));
        counts[0] = static_cast<int>(opened->ports[0].size());
        counts[1] = static_cast<int>(opened->ports[1].size());
        *graph = opened.release();
    });
}

CUDA_API void speech_cuda_v1_close(Graph* graph) noexcept {
    // Keep host cleanup unconditional even if the driver can no longer select the GPU.
    int previous = graph->device;
    cudaGetDevice(&previous);
    cudaSetDevice(graph->device);
    delete graph;
    cudaSetDevice(previous);
}

CUDA_API int speech_cuda_v1_port(Graph* graph, int group, int index, PortInfo* info) noexcept {
    return invoke([&] {
        DeviceScope device(graph->device);
        check(group == 0 || group == 1, "Invalid TensorRT port group");
        const auto& port = graph->ports[group].at(index);
        auto shape = graph->context->getTensorShape(port->name.c_str());
        check(port->bytes(shape) <= port->capacity, "TensorRT port exceeds capacity: " + port->name);
        info->type = port->type;
        info->rank = shape.nbDims;
        for (int axis = 0; axis < shape.nbDims; ++axis) info->dims[axis] = shape.d[axis];
    });
}

CUDA_API int speech_cuda_v1_infer(Graph* graph, const Input* inputs, size_t count) noexcept {
    return invoke([&] {
        DeviceScope device(graph->device);
        const auto& ports = graph->ports[0];
        check(count == ports.size(), "Invalid input count");
        auto stream = graph->stream.handle;
        // The blocking stream waits for copies issued on the legacy default stream.
        // cudaMemcpy has finished reading the caller's pageable memory when it returns.
        for (size_t i = 0; i < count; ++i) {
            check(inputs[i].size == ports[i]->capacity, "Invalid input size: " + ports[i]->name);
            cudaCheck(cudaMemcpy(ports[i]->gpu, inputs[i].data, inputs[i].size, cudaMemcpyHostToDevice));
        }
        auto enqueued = graph->context->enqueueV3(stream);
        auto status = cudaStreamSynchronize(stream);
        graph->logger.require(enqueued, "TensorRT enqueue failed");
        cudaCheck(status);
    });
}

CUDA_API int speech_cuda_v1_output(Graph* graph, int index, void* data, size_t size) noexcept {
    return invoke([&] {
        DeviceScope device(graph->device);
        const auto& port = graph->ports[1].at(index);
        auto shape = graph->context->getTensorShape(port->name.c_str());
        check(size == port->bytes(shape) && size <= port->capacity, "Invalid output size: " + port->name);
        cudaCheck(cudaMemcpy(data, port->gpu, size, cudaMemcpyDeviceToHost));
    });
}
