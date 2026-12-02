#include <math.h>
#include <stddef.h>
#include <stdint.h>

void xfeat_gray_norm_table(const uint8_t *gray, size_t size, float table[256])
{
    uint32_t histogram[256] = {0};
    for (size_t i = 0; i < size; ++i)
        ++histogram[gray[i]];

    double sum = 0.0;
    for (int value = 0; value < 256; ++value)
        sum += (double)value * histogram[value];
    const double mean = sum / size;
    double squares = 0.0;
    for (int value = 0; value < 256; ++value) {
        const double delta = value - mean;
        squares += delta * delta * histogram[value];
    }
    const double inv_std = 1.0 / sqrt(squares / size + (double)1e-5f);
    for (int value = 0; value < 256; ++value)
        table[value] = (float)((value - mean) * inv_std);
}

void xfeat_normalize_gray(const uint8_t *gray, size_t size, float *normalized)
{
    float table[256];
    xfeat_gray_norm_table(gray, size, table);
    for (size_t i = 0; i < size; ++i)
        normalized[i] = table[gray[i]];
}
