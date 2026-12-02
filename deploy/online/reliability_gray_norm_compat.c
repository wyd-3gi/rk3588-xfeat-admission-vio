/* CPU experiment matching the RK3588 FP16 exNorm path of the original R graph.
 * The reduction order is specific to one 640x480 uint8 input on this model.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum { kPixels = 640 * 480, kTilePixels = 2046 };

static float rounded_half(float value)
{
#ifdef __FLT16_MANT_DIG__
    return (float)(_Float16)value;
#else
    if (!isfinite(value) || value == 0.0f)
        return value;
    const float magnitude = fabsf(value);
    if (magnitude >= 65520.0f)
        return copysignf(INFINITY, value);
    int exponent;
    frexpf(magnitude, &exponent);
    const int quantum = exponent > -13 ? exponent - 11 : -24;
    const float scaled = ldexpf(magnitude, -quantum);
    uint32_t integral = (uint32_t)scaled;
    const float fraction = scaled - (float)integral;
    if (fraction > 0.5f || (fraction == 0.5f && (integral & 1u)))
        ++integral;
    return copysignf(ldexpf((float)integral, quantum), value);
#endif
}

static uint32_t float_bits(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static float from_bfloat16(uint32_t value)
{
    const uint32_t bits = value << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static float rounded_bfloat16(float value)
{
    const uint32_t bits = float_bits(value);
    return from_bfloat16((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static float mean(const uint8_t *gray, float weight)
{
    float result = 0.0f;
    for (size_t offset = 0; offset < kPixels; offset += kTilePixels) {
        size_t end = offset + kTilePixels;
        if (end > kPixels)
            end = kPixels;
        uint32_t partial = 0;
        for (size_t i = offset; i < end; ++i)
            partial += gray[i];
        /* Preserve the two FP32 products and add before the FP16 tile write. */
        const float first = (float)partial * weight;
        const volatile float scaled = first * weight;
        result = rounded_half(scaled + result);
    }
    return result;
}

static void legacy_table(const uint8_t *gray, float table[256])
{
    const float weight = (float)sqrt(1.0 / kPixels);
    const float average = mean(gray, rounded_half(weight));
    float centered[256];
    float squared[256];
    for (int value = 0; value < 256; ++value) {
        centered[value] = rounded_half(value - average);
        squared[value] = rounded_bfloat16(centered[value] * centered[value]);
    }

    const double reduced_weight = from_bfloat16(float_bits(weight) >> 16);
    const double weight_squared = reduced_weight * reduced_weight;
    float variance = 0.0f;
    for (size_t offset = 0; offset < kPixels; offset += kTilePixels) {
        size_t end = offset + kTilePixels;
        if (end > kPixels)
            end = kPixels;
        double partial = offset == 0 ? (double)1e-5f * kPixels : 0.0;
        for (size_t i = offset; i < end; ++i)
            partial += squared[gray[i]];
        variance = rounded_bfloat16((float)(variance + partial * weight_squared));
    }

    /* The RK3588 seed halves the BF16 word with ties rounded to even. */
    const uint32_t variance_bits = float_bits(variance) >> 16;
    const uint32_t half_bits = variance_bits >> 1;
    const uint32_t round_up = variance_bits & half_bits & 1u;
    float inv = from_bfloat16(0x5f37u - half_bits - round_up);
    for (int step = 0; step < 3; ++step) {
        const float first = rounded_half(-0.5f * variance * inv);
        const float second = rounded_half(first * inv);
        inv = rounded_half((1.5f + second) * inv);
    }

    for (int value = 0; value < 256; ++value)
        table[value] = rounded_half(centered[value] * inv);
}

void xfeat_normalize_gray_rknn_legacy(const uint8_t *gray, size_t size, float *normalized)
{
    if (size != kPixels)
        return;
    float table[256];
    legacy_table(gray, table);
    for (size_t i = 0; i < kPixels; ++i)
        normalized[i] = table[gray[i]];
}

#ifdef __aarch64__
void xfeat_normalize_gray_rknn_legacy_fp16(const uint8_t *gray, size_t size, __fp16 *normalized)
{
    if (size != kPixels)
        return;
    float table[256];
    legacy_table(gray, table);
    __fp16 half_table[256];
    for (int value = 0; value < 256; ++value)
        half_table[value] = (__fp16)table[value];
    for (size_t i = 0; i < kPixels; ++i)
        normalized[i] = half_table[gray[i]];
}
#endif
