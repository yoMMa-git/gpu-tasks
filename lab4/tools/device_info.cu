#include "lab4/gpu.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "Usage: device_info [--arch]\n"
                         "--arch prints the active GPU architecture for CMake.\n";
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--arch") {
            int count = 0;
            auto status = cudaGetDeviceCount(&count);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            if (count == 0) throw std::runtime_error("Для запуска нужен доступный NVIDIA GPU");
            int device = 0;
            status = cudaGetDevice(&device);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            cudaDeviceProp properties{};
            status = cudaGetDeviceProperties(&properties, device);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            std::cout << properties.major << properties.minor << '\n';
            return 0;
        }
        if (argc != 1) throw std::invalid_argument("Usage: device_info [--arch]");
        std::cout << lab4::GpuCase::device_info() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "device_info: " << error.what() << '\n';
        return 1;
    }
}
