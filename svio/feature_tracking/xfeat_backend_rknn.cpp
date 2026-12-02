// RKNN runtime (librknnrt, C API) reliability backend: the backbone on the RK3588 NPU.

#include "xfeat_reliability_backend.h"

#include <rknn_api.h>

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

extern "C" void xfeat_normalize_gray(const uint8_t *gray, size_t size, float *normalized);
extern "C" void xfeat_normalize_gray_rknn_legacy(const uint8_t *gray, size_t size, float *normalized);
#ifdef __aarch64__
extern "C" void xfeat_normalize_gray_rknn_legacy_fp16(const uint8_t *gray, size_t size, __fp16 *normalized);
#endif

namespace xfeat_online
{
namespace
{
rknn_core_mask parseCores(const std::string &cores)
{
    if (cores.empty() || cores == "0_1_2" || cores == "012")
        return RKNN_NPU_CORE_0_1_2;
    if (cores == "0")
        return RKNN_NPU_CORE_0;
    if (cores == "1")
        return RKNN_NPU_CORE_1;
    if (cores == "2")
        return RKNN_NPU_CORE_2;
    if (cores == "0_1" || cores == "01")
        return RKNN_NPU_CORE_0_1;
    if (cores == "auto")
        return RKNN_NPU_CORE_AUTO;
    throw std::runtime_error("unknown NPU core selection '" + cores + "' (0, 1, 2, 0_1, 0_1_2, auto)");
}

class RknnBackend : public ReliabilityBackend
{
public:
    RknnBackend(const std::string &model_path, const std::string &cores)
    {
        std::ifstream in(model_path.c_str(), std::ios::in | std::ios::binary);
        if (!in)
            throw std::runtime_error("cannot open RKNN model: " + model_path);
        model_.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        check(rknn_init(&ctx_, model_.data(), static_cast<uint32_t>(model_.size()), 0, nullptr), "rknn_init");
        auto destroy_failed = [](rknn_context *ctx) { rknn_destroy(*ctx); };
        std::unique_ptr<rknn_context, decltype(destroy_failed)> guard(&ctx_, destroy_failed);
        check(rknn_set_core_mask(ctx_, parseCores(cores)), "rknn_set_core_mask");

        rknn_input_output_num io{};
        check(rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)), "query io");
        rknn_tensor_attr input{}, output{};
        input.index = 0;
        output.index = 0;
        check(rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input, sizeof(input)), "query input");
        check(rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output, sizeof(output)), "query output");
        if (io.n_input != 1 || io.n_output != 1 || input.n_elems != kHeight * kWidth || output.n_elems != kCells)
            throw std::runtime_error("expected gray[480x640] -> reliability[60x80] RKNN model: " + model_path);
        const std::string input_name(input.name);
        const char *configured = std::getenv("SVIO_XFEAT_ONLINE_R_INPUT");
        const std::string mode = configured ? configured : "raw";
        if (mode == "cpu_normalized")
            normalize_ = xfeat_normalize_gray;
        else if (mode == "cpu_rknn_compatible" || mode == "cpu_rknn_compatible_native_fp16")
            normalize_ = xfeat_normalize_gray_rknn_legacy;
        else if (mode != "raw")
            throw std::runtime_error("unknown SVIO_XFEAT_ONLINE_R_INPUT: " + mode);
        if (input_name != (normalize_ ? "gray_normalized" : "gray") ||
            input.type != RKNN_TENSOR_FLOAT16)
            throw std::runtime_error("RKNN input mismatch for " + mode + ": " + input_name);
        if (normalize_ && mode != "cpu_rknn_compatible_native_fp16")
            normalized_.resize(kHeight * kWidth);
        rknn_sdk_version version{};
        check(rknn_query(ctx_, RKNN_QUERY_SDK_VERSION, &version, sizeof(version)), "query version");
        describe_ = std::string("rknn api=") + version.api_version + " driver=" + version.drv_version +
                    " cores=" + (cores.empty() ? "0_1_2" : cores) + " input=" + mode + " model=" + model_path;
        if (mode == "cpu_rknn_compatible_native_fp16")
            bindNativeInput();
        guard.release();
    }

    ~RknnBackend() override
    {
        if (native_input_)
            rknn_destroy_mem(ctx_, native_input_);
        if (ctx_)
            rknn_destroy(ctx_);
    }

    void run(const uint8_t *gray, float *reliability, ReliabilityTiming *timing) override
    {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        if (native_input_)
        {
#ifdef __aarch64__
            xfeat_normalize_gray_rknn_legacy_fp16(gray, kHeight * kWidth,
                                                static_cast<__fp16 *>(native_input_->virt_addr));
#endif
        }
        else if (normalize_)
            normalize_(gray, normalized_.size(), normalized_.data());
        const auto normalized_at = Clock::now();
        if (native_input_)
        {
            check(rknn_mem_sync(ctx_, native_input_, RKNN_MEMORY_SYNC_TO_DEVICE), "sync native input");
        }
        else
        {
            rknn_input input{};
            input.buf = normalize_ ? static_cast<void *>(normalized_.data()) : const_cast<uint8_t *>(gray);
            input.size = (kHeight * kWidth) * (normalize_ ? sizeof(float) : sizeof(uint8_t));
            input.type = normalize_ ? RKNN_TENSOR_FLOAT32 : RKNN_TENSOR_UINT8;
            input.fmt = RKNN_TENSOR_NHWC;
            check(rknn_inputs_set(ctx_, 1, &input), "rknn_inputs_set");
        }
        const auto submitted = Clock::now();
        check(rknn_run(ctx_, nullptr), "rknn_run");
        const auto ran = Clock::now();
        rknn_output output{};
        output.index = 0;
        output.want_float = 1;
        output.is_prealloc = 1;
        output.buf = reliability;
        output.size = kCells * sizeof(float);
        check(rknn_outputs_get(ctx_, 1, &output, nullptr), "rknn_outputs_get");
        check(rknn_outputs_release(ctx_, 1, &output), "rknn_outputs_release");
        if (timing)
        {
            const auto ms = [](Clock::duration elapsed) {
                return std::chrono::duration<double, std::milli>(elapsed).count();
            };
            timing->normalize_ms = normalize_ ? ms(normalized_at - start) : 0.0;
            timing->input_ms = ms(submitted - normalized_at);
            timing->inference_ms = ms(ran - submitted);
            timing->output_ms = ms(Clock::now() - ran);
        }
    }

    std::string describe() const override { return describe_; }

private:
    void bindNativeInput()
    {
#if defined(__aarch64__)
        rknn_tensor_attr attr{};
        check(rknn_query(ctx_, RKNN_QUERY_NATIVE_INPUT_ATTR, &attr, sizeof(attr)), "query native input");
        const size_t count = kHeight * kWidth;
        if (attr.type != RKNN_TENSOR_FLOAT16 || attr.fmt != RKNN_TENSOR_NHWC ||
            attr.n_elems != count || attr.size_with_stride != count * sizeof(__fp16))
            throw std::runtime_error("RKNN model does not have a contiguous native FP16 gray input");
        auto release = [this](rknn_tensor_mem *buffer) { rknn_destroy_mem(ctx_, buffer); };
        std::unique_ptr<rknn_tensor_mem, decltype(release)> buffer(rknn_create_mem(ctx_, attr.size_with_stride),
                                                                 release);
        if (!buffer || !buffer->virt_addr)
            throw std::runtime_error("failed to allocate RKNN native input buffer");
        attr.pass_through = 1;
        check(rknn_set_io_mem(ctx_, buffer.get(), &attr), "bind native input");
        native_input_ = buffer.release();
#else
        throw std::runtime_error("RKNN native FP16 gray input requires AArch64");
#endif
    }

    static void check(int ret, const char *what)
    {
        if (ret != RKNN_SUCC)
            throw std::runtime_error(std::string("RKNN ") + what + " failed: " + std::to_string(ret));
    }

    std::vector<char> model_;
    std::vector<float> normalized_;
    void (*normalize_)(const uint8_t *, size_t, float *) = nullptr;
    rknn_context ctx_ = 0;
    rknn_tensor_mem *native_input_ = nullptr;
    std::string describe_;
};
}  // namespace

std::unique_ptr<ReliabilityBackend> makeRknnBackend(const std::string &model_path, const std::string &npu_cores)
{
    return std::unique_ptr<ReliabilityBackend>(new RknnBackend(model_path, npu_cores));
}

}  // namespace xfeat_online
