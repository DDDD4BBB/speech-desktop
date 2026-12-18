#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <stdexcept>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using namespace nvinfer1;
struct Logger final : ILogger {
    std::string error;
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kERROR) error = msg;
    }
} logger;

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what + ": " + logger.error);
}
void cudaCheck(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> auto own(T* ptr) {
    check(ptr != nullptr, "TensorRT");
    return std::unique_ptr<T>(ptr);
}
struct Port {
    std::string name;
    char type;
    Dims shape;
    void* gpu = nullptr;
    std::vector<char> host;
    ~Port() { if (gpu) cudaFree(gpu); }
    size_t bytes() const {
        check(shape.nbDims >= 0, name);
        size_t size = type == 'f' ? 4 : 8;
        for (int j = 0; j < shape.nbDims; ++j) {
            auto d = shape.d[j];
            check(d > 0 && size <= (1ULL << 30) / d, "Invalid shape " + name);
            size *= d;
        }
        return size;
    }
};
using Ports = std::vector<std::unique_ptr<Port>>;
void describe(const Ports& ports) {
    std::cout << ports.size() << '\n';
    for (auto& p : ports) {
        std::cout << p->type;
        for (int j = 0; j < p->shape.nbDims; ++j) std::cout << ' ' << p->shape.d[j];
        std::cout << '\n';
    }
    std::cout.flush();
}
void run(const char* path) {
    std::vector<std::string> names[2];
    auto plan = [&] {
        auto builder = own(createInferBuilder(logger));
        auto net = own(builder->createNetworkV2(0));
        auto parser = own(nvonnxparser::createParser(*net, logger));
        check(parser->parseFromFile(path, int(ILogger::Severity::kERROR)), "ONNX parser");
        for (int i = 0; i < net->getNbInputs(); ++i) names[0].push_back(net->getInput(i)->getName());
        for (int i = 0; i < net->getNbOutputs(); ++i) names[1].push_back(net->getOutput(i)->getName());
        auto config = own(builder->createBuilderConfig());
        config->clearFlag(BuilderFlag::kTF32);
        return own(builder->buildSerializedNetwork(*net, *config));
    }();
    auto runtime = own(createInferRuntime(logger));
    auto engine = own(runtime->deserializeCudaEngine(plan->data(), plan->size()));
    plan.reset();
    auto ctx = own(engine->createExecutionContext());
    Ports ports[2];
    for (int k = 0; k < 2; ++k) {
        for (auto& name : names[k]) {
            auto n = name.c_str();
            auto p = std::make_unique<Port>();
            p->name = name;
            auto dtype = engine->getTensorDataType(n);
            check(dtype == DataType::kFLOAT || dtype == DataType::kINT64, "Unsupported type " + name);
            check(engine->getTensorLocation(n) == TensorLocation::kDEVICE &&
                  engine->getTensorFormat(n) == TensorFormat::kLINEAR, "Unsupported layout " + name);
            p->type = dtype == DataType::kFLOAT ? 'f' : 'i';
            p->shape = ctx->getTensorShape(n);
            int64_t capacity = k ? ctx->getMaxOutputSize(n) : static_cast<int64_t>(p->bytes());
            check(capacity > 0 && capacity <= (1LL << 30), "Invalid capacity " + name);
            p->host.resize(static_cast<size_t>(capacity));
            cudaCheck(cudaMalloc(&p->gpu, p->host.size()));
            check(ctx->setTensorAddress(n, p->gpu), name);
            ports[k].push_back(std::move(p));
        }
    }
    cudaStream_t stream{};
    cudaCheck(cudaStreamCreate(&stream));
    describe(ports[0]);
    while (std::cin.peek() != EOF) {
        for (auto& p : ports[0]) {
            if (!std::cin.read(p->host.data(), p->host.size())) return;
            cudaCheck(cudaMemcpyAsync(p->gpu, p->host.data(), p->host.size(), cudaMemcpyHostToDevice, stream));
        }
        check(ctx->enqueueV3(stream), "enqueueV3");
        cudaCheck(cudaStreamSynchronize(stream));
        for (auto& p : ports[1]) {
            p->shape = ctx->getTensorShape(p->name.c_str());
            check(p->bytes() <= p->host.size(), "Output overflow");
            cudaCheck(cudaMemcpy(p->host.data(), p->gpu, p->bytes(), cudaMemcpyDeviceToHost));
        }
        describe(ports[1]);
        for (auto& p : ports[1]) std::cout.write(p->host.data(), p->bytes());
        std::cout.flush();
    }
    cudaCheck(cudaStreamDestroy(stream));
}
int main(int argc, char** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    try {
        if (argc == 2 && std::string(argv[1]) == "--devices") {
            int count = 0;
            auto status = cudaGetDeviceCount(&count);
            if (status == cudaErrorNoDevice) return 0;
            cudaCheck(status);
            for (int i = 0; i < count; ++i) {
                cudaDeviceProp prop{};
                cudaCheck(cudaGetDeviceProperties(&prop, i));
                std::cout << prop.name << '\n';
            }
        } else if (argc == 3) {
            cudaCheck(cudaSetDevice(std::stoi(argv[1])));
            run(argv[2]);
        } else return 2;
    } catch (const std::exception& e) {
        (argc == 3 ? std::cout : std::cerr) << "ERROR " << e.what() << std::endl;
        return 1;
    }
}
