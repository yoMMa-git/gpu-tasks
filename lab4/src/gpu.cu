#include "lab4/gpu.hpp"

#include <cudnn.h>

#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#if CUDNN_MAJOR < 8
#error "Lab4 requires cuDNN 8 or newer."
#endif

namespace lab4 {
namespace {

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void cudnn_check(cudnnStatus_t status, const char* operation) {
    if (status != CUDNN_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + cudnnGetErrorString(status));
    }
}

std::size_t float_bytes(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::overflow_error("Размер буфера превышает диапазон size_t");
    }
    return count * sizeof(float);
}

cudaDeviceProp current_device() {
    int count = 0;
    cuda_check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count == 0) {
        throw std::runtime_error("Для запуска нужен доступный NVIDIA GPU");
    }
    int device = 0;
    cuda_check(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    cuda_check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    return properties;
}

class Stream {
public:
    Stream() {
        cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags");
    }
    ~Stream() { if (stream_) cudaStreamDestroy(stream_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t get() const { return stream_; }
private:
    cudaStream_t stream_ = nullptr;
};

class DeviceMemory {
public:
    explicit DeviceMemory(std::size_t bytes = 0) { allocate(bytes); }
    ~DeviceMemory() { if (pointer_) cudaFree(pointer_); }
    DeviceMemory(const DeviceMemory&) = delete;
    DeviceMemory& operator=(const DeviceMemory&) = delete;

    void allocate(std::size_t bytes) {
        if (pointer_) {
            throw std::logic_error("Буфер уже выделен");
        }
        if (bytes != 0) cuda_check(cudaMalloc(&pointer_, bytes), "cudaMalloc");
        bytes_ = bytes;
    }
    void* get() const { return pointer_; }
    float* data() const { return static_cast<float*>(pointer_); }
    std::size_t size_bytes() const { return bytes_; }
private:
    void* pointer_ = nullptr;
    std::size_t bytes_ = 0;
};

template <typename T, auto Create, auto Destroy>
class CudnnObject {
public:
    CudnnObject() {
        const auto status = Create(&object_);
        if (status != CUDNN_STATUS_SUCCESS) {
            if (object_) Destroy(object_);
            object_ = nullptr;
            cudnn_check(status, "Создание объекта cuDNN");
        }
    }
    ~CudnnObject() { if (object_) Destroy(object_); }
    CudnnObject(const CudnnObject&) = delete;
    CudnnObject& operator=(const CudnnObject&) = delete;
    T get() const { return object_; }
private:
    T object_ = nullptr;
};

using Handle = CudnnObject<cudnnHandle_t, cudnnCreate, cudnnDestroy>;
using Tensor = CudnnObject<cudnnTensorDescriptor_t,
                          cudnnCreateTensorDescriptor, cudnnDestroyTensorDescriptor>;
using Filter = CudnnObject<cudnnFilterDescriptor_t,
                          cudnnCreateFilterDescriptor, cudnnDestroyFilterDescriptor>;
using Convolution = CudnnObject<cudnnConvolutionDescriptor_t,
                               cudnnCreateConvolutionDescriptor,
                               cudnnDestroyConvolutionDescriptor>;

class Event {
public:
    Event() { cuda_check(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~Event() { if (event_) cudaEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t get() const { return event_; }
private:
    cudaEvent_t event_ = nullptr;
};

ConvShape checked_shape(const ConvShape& shape, const Inputs& inputs) {
    shape.validate();
    if (inputs.input.size() != shape.input_size() ||
        inputs.filters.size() != shape.filter_size()) {
        throw std::invalid_argument("Размеры входных массивов не соответствуют форме тензоров");
    }
    return shape;
}

std::string cuda_version(int value) {
    return std::to_string(value / 1000) + "." + std::to_string((value % 1000) / 10);
}

std::string cudnn_version(std::size_t value) {
    const std::size_t major_divisor = value >= 90000 ? 10000 : 1000;
    return std::to_string(value / major_divisor) + "." +
           std::to_string((value % major_divisor) / 100) + "." +
           std::to_string(value % 100);
}

} // namespace

struct GpuCase::Impl {
    ConvShape shape;
    cudaDeviceProp device;
    Stream stream;
    Handle handle;
    Tensor input_descriptor;
    Tensor output_descriptor;
    Filter filter_descriptor;
    Convolution convolution_descriptor;
    DeviceMemory input;
    DeviceMemory filters;
    DeviceMemory reference_output;
    DeviceMemory student_output;
    DeviceMemory workspace;

    static constexpr auto algorithm = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;

    Impl(const ConvShape& requested_shape, const Inputs& values)
        : shape(checked_shape(requested_shape, values)),
          device(current_device()),
          input(float_bytes(shape.input_size())),
          filters(float_bytes(shape.filter_size())),
          reference_output(float_bytes(shape.output_size())),
          student_output(float_bytes(shape.output_size())) {
        cudnn_check(cudnnSetStream(handle.get(), stream.get()), "cudnnSetStream");
        cudnn_check(cudnnSetTensor4dDescriptor(input_descriptor.get(),
                                              CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                              shape.n, shape.c, shape.h, shape.w),
                    "cudnnSetTensor4dDescriptor(input)");
        cudnn_check(cudnnSetFilter4dDescriptor(filter_descriptor.get(),
                                              CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
                                              shape.k, shape.c, shape.r, shape.s),
                    "cudnnSetFilter4dDescriptor");
        cudnn_check(cudnnSetConvolution2dDescriptor(convolution_descriptor.get(),
                                                   0, 0, 1, 1, 1, 1,
                                                   CUDNN_CROSS_CORRELATION,
                                                   CUDNN_DATA_FLOAT),
                    "cudnnSetConvolution2dDescriptor");
        cudnn_check(cudnnSetConvolutionGroupCount(convolution_descriptor.get(), 1),
                    "cudnnSetConvolutionGroupCount");
        // FP32 FMA. Понижение точности до TF32 здесь не используется.
        cudnn_check(cudnnSetConvolutionMathType(convolution_descriptor.get(), CUDNN_FMA_MATH),
                    "cudnnSetConvolutionMathType");

        int n = 0, k = 0, p = 0, q = 0;
        cudnn_check(cudnnGetConvolution2dForwardOutputDim(convolution_descriptor.get(),
                                                         input_descriptor.get(),
                                                         filter_descriptor.get(),
                                                         &n, &k, &p, &q),
                    "cudnnGetConvolution2dForwardOutputDim");
        if (n != shape.n || k != shape.k || p != shape.out_h() || q != shape.out_w()) {
            throw std::runtime_error("Размеры выхода cuDNN не совпали с параметрами задачи");
        }
        cudnn_check(cudnnSetTensor4dDescriptor(output_descriptor.get(),
                                              CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                              n, k, p, q),
                    "cudnnSetTensor4dDescriptor(output)");

        std::size_t workspace_bytes = 0;
        cudnn_check(cudnnGetConvolutionForwardWorkspaceSize(handle.get(),
                                                           input_descriptor.get(),
                                                           filter_descriptor.get(),
                                                           convolution_descriptor.get(),
                                                           output_descriptor.get(),
                                                           algorithm, &workspace_bytes),
                    "cudnnGetConvolutionForwardWorkspaceSize");
        workspace.allocate(workspace_bytes);

        cuda_check(cudaMemcpyAsync(input.get(), values.input.data(), input.size_bytes(),
                                   cudaMemcpyHostToDevice, stream.get()),
                   "cudaMemcpyAsync(input)");
        cuda_check(cudaMemcpyAsync(filters.get(), values.filters.data(), filters.size_bytes(),
                                   cudaMemcpyHostToDevice, stream.get()),
                   "cudaMemcpyAsync(filters)");
        poison(reference_output);
        poison(student_output);
        synchronize();
    }

    ~Impl() { cudaStreamSynchronize(stream.get()); }

    void synchronize() const {
        cuda_check(cudaStreamSynchronize(stream.get()), "cudaStreamSynchronize");
    }

    void poison(const DeviceMemory& buffer) {
        // Биты 0xffffffff образуют NaN для float. Так тест обнаружит пропущенные записи.
        cuda_check(cudaMemsetAsync(buffer.get(), 0xff, buffer.size_bytes(), stream.get()),
                   "cudaMemsetAsync(output)");
    }

    void validate_threads(int threads) const {
        if (threads <= 0 || threads > device.maxThreadsPerBlock ||
            threads > device.maxThreadsDim[0]) {
            throw std::invalid_argument("Недопустимое число потоков в блоке: " +
                                        std::to_string(threads));
        }
    }

    void enqueue_reference() {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        cudnn_check(cudnnConvolutionForward(handle.get(), &alpha,
                                            input_descriptor.get(), input.get(),
                                            filter_descriptor.get(), filters.get(),
                                            convolution_descriptor.get(), algorithm,
                                            workspace.get(), workspace.size_bytes(), &beta,
                                            output_descriptor.get(), reference_output.get()),
                    "cudnnConvolutionForward");
    }

    void enqueue_student(int threads) {
        launch_direct(input.data(), filters.data(), student_output.data(), shape,
                      threads, stream.get());
        cuda_check(cudaGetLastError(), "Запуск Direct Convolution");
    }

    std::vector<float> read(const DeviceMemory& buffer) const {
        synchronize();
        std::vector<float> result(shape.output_size());
        cuda_check(cudaMemcpy(result.data(), buffer.get(), buffer.size_bytes(),
                              cudaMemcpyDeviceToHost),
                   "cudaMemcpy(output)");
        return result;
    }

    template <typename Launch>
    std::vector<float> measure(Launch launch, int warmups, int repeats) {
        if (warmups < 0 || repeats <= 0) {
            throw std::invalid_argument("Число прогревов должно быть >= 0, измерений > 0");
        }
        Event start;
        Event stop;
        std::vector<float> samples;
        samples.reserve(static_cast<std::size_t>(repeats));

        for (int i = 0; i < warmups; ++i) launch();
        synchronize();
        for (int i = 0; i < repeats; ++i) {
            cuda_check(cudaEventRecord(start.get(), stream.get()), "cudaEventRecord(start)");
            launch();
            cuda_check(cudaEventRecord(stop.get(), stream.get()), "cudaEventRecord(stop)");
            cuda_check(cudaEventSynchronize(stop.get()), "cudaEventSynchronize(stop)");
            float milliseconds = 0.0f;
            cuda_check(cudaEventElapsedTime(&milliseconds, start.get(), stop.get()),
                       "cudaEventElapsedTime");
            if (!std::isfinite(milliseconds) || milliseconds <= 0.0f) {
                throw std::runtime_error("CUDA Events вернули некорректное время");
            }
            samples.push_back(milliseconds);
        }
        return samples;
    }
};

GpuCase::GpuCase(const ConvShape& shape, const Inputs& inputs)
    : impl_(std::make_unique<Impl>(shape, inputs)) {}

GpuCase::~GpuCase() = default;

void GpuCase::reference() {
    impl_->poison(impl_->reference_output);
    impl_->enqueue_reference();
}

void GpuCase::student(int threads) {
    impl_->validate_threads(threads);
    impl_->poison(impl_->student_output);
    impl_->enqueue_student(threads);
}

void GpuCase::synchronize() const { impl_->synchronize(); }

std::vector<float> GpuCase::reference_result() const {
    return impl_->read(impl_->reference_output);
}

std::vector<float> GpuCase::student_result() const {
    return impl_->read(impl_->student_output);
}

std::vector<float> GpuCase::measure_reference(int warmups, int repeats) {
    impl_->poison(impl_->reference_output);
    return impl_->measure([this] { impl_->enqueue_reference(); }, warmups, repeats);
}

std::vector<float> GpuCase::measure_student(int threads, int warmups, int repeats) {
    impl_->validate_threads(threads);
    impl_->poison(impl_->student_output);
    return impl_->measure([this, threads] { impl_->enqueue_student(threads); }, warmups, repeats);
}

std::string GpuCase::reference_algorithm() const {
    return "CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM / CUDNN_FMA_MATH";
}

std::string GpuCase::device_info() {
    const auto properties = current_device();
    int driver = 0;
    int runtime = 0;
    cuda_check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
    cuda_check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
    std::ostringstream out;
    out << "GPU: " << properties.name << '\n'
        << "Compute capability: " << properties.major << '.' << properties.minor << '\n'
        << "CMake CUDA architecture: " << properties.major << properties.minor << '\n'
        << "CUDA driver API: " << cuda_version(driver) << '\n'
        << "CUDA runtime: " << cuda_version(runtime) << '\n'
        << "cuDNN runtime: " << cudnn_version(cudnnGetVersion()) << '\n'
        << "cuDNN headers: " << CUDNN_MAJOR << '.' << CUDNN_MINOR << '.' << CUDNN_PATCHLEVEL;
    return out.str();
}

} // namespace lab4
