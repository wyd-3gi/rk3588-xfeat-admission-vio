#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace xfeat_online
{

constexpr int kHeight = 480;
constexpr int kWidth = 640;
constexpr int kCellsY = kHeight / 8;
constexpr int kCellsX = kWidth / 8;
constexpr int kCells = kCellsY * kCellsX;

struct ReliabilityTiming
{
    double normalize_ms = 0.0;
    double input_ms = 0.0;
    double inference_ms = 0.0;
    double output_ms = 0.0;
};

// gray uint8 [480*640] -> reliability float32 [60*80]
class ReliabilityBackend
{
public:
    virtual ~ReliabilityBackend() = default;
    virtual void run(const uint8_t *gray, float *reliability, ReliabilityTiming *timing = nullptr) = 0;
    virtual std::string describe() const = 0;
};

// Chooses the backend from the model file extension (.rknn or .onnx); throws if
// this build does not carry that backend.
std::unique_ptr<ReliabilityBackend> makeReliabilityBackend(const std::string &model_path,
                                                           int cpu_threads,
                                                           const std::string &npu_cores);

}  // namespace xfeat_online
