#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace nvinfer1;

struct Logger final : ILogger {
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) std::cerr << message << '\n';
    }
};

template<class T> auto own(T* ptr, const char* message) {
    if (!ptr) throw std::runtime_error(message);
    return std::unique_ptr<T>(ptr);
}

void build(int device, const std::filesystem::path& source, const std::filesystem::path& target) {
    auto status = cudaSetDevice(device);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    Logger logger;
    auto builder = own(createInferBuilder(logger), "Cannot create TensorRT builder");
    auto network = own(builder->createNetworkV2(0), "Cannot create TensorRT network");
    auto parser = own(nvonnxparser::createParser(*network, logger), "Cannot create ONNX parser");
    if (!parser->parseFromFile(source.u8string().c_str(), int(ILogger::Severity::kWARNING)))
        throw std::runtime_error("Cannot parse ONNX graph");
    auto config = own(builder->createBuilderConfig(), "Cannot create TensorRT build config");
    config->clearFlag(BuilderFlag::kTF32);
    auto plan = own(builder->buildSerializedNetwork(*network, *config), "Cannot build TensorRT engine");
    std::ofstream engine(target, std::ios::binary);
    engine.write(static_cast<const char*>(plan->data()), plan->size());
    engine.close();
    if (!engine) throw std::runtime_error("Cannot write TensorRT engine");

    // The Rust acoustic pipeline addresses inputs and outputs by their ONNX positions.
    auto order = target;
    order.replace_extension(".ports");
    std::ofstream ports(order);
    ports << network->getNbInputs() << '\n';
    for (int i = 0; i < network->getNbInputs(); ++i)
        ports << std::quoted(network->getInput(i)->getName()) << '\n';
    ports << network->getNbOutputs() << '\n';
    for (int i = 0; i < network->getNbOutputs(); ++i)
        ports << std::quoted(network->getOutput(i)->getName()) << '\n';
    ports.close();
    if (!ports) throw std::runtime_error("Cannot write TensorRT port order");
}
}

int wmain(int argc, wchar_t** argv) {
    if (argc != 4) {
        std::cerr << "Usage: speech-cuda-prepare DEVICE SOURCE.onnx TARGET.engine\n";
        return 2;
    }
    try {
        build(std::stoi(argv[1]), argv[2], argv[3]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
