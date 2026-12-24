/* vapoursynth-histogram - host-independent check: every kernel of the selected
   SIMD level against the scalar reference loops, bit for bit (including tail
   widths and extreme float inputs). */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "simd.h"

static int gFailures = 0;

static void fail(const char *what, int width, int variant) {
    printf("FAIL: %s (width=%d, variant=%d)\n", what, width, variant);
    ++gFailures;
}

/* Deterministic xorshift RNG so results do not depend on the host libc. */
static uint64_t gRng = 0x9E3779B97F4A7C15ULL;

static uint32_t rng32(void) {
    gRng ^= gRng << 13;
    gRng ^= gRng >> 7;
    gRng ^= gRng << 17;
    return (uint32_t)(gRng >> 16);
}

static void runToU8(const HistKernels *k, int width, int variant) {
    const int bps = 8 + (variant % 9);
    uint16_t *src = (uint16_t *)malloc((size_t)(width > 0 ? width : 1) * sizeof(uint16_t));
    uint8_t *ref = (uint8_t *)malloc((size_t)(width > 0 ? width : 1));
    uint8_t *got = (uint8_t *)malloc((size_t)(width > 0 ? width : 1));
    for (int x = 0; x < width; x++) src[x] = (uint16_t)rng32();
    HistToU8RowScalar(src, ref, width, bps);
    int done = 0;
    if (k->toU8Row) done = k->toU8Row(src, got, width, bps);
    HistToU8RowScalar(src + done, got + done, width - done, bps);
    if (done < 0 || done > width) fail("toU8 count out of range", width, variant);
    else if (memcmp(ref, got, (size_t)width) != 0) fail("toU8", width, variant);
    free(src); free(ref); free(got);
}

/* Extreme float inputs mixed with random ones: NaN, infinities, values around
   the clamp boundaries. */
static const float kSpecials[] = {
    0.0f, -0.0f, 0.5f, -0.5f, 1.0f, -1.0f, 0.4999f, 0.5001f,
    254.99f, 255.0f, 255.01f, -255.9f, 1e30f, -1e30f,
    INFINITY, -INFINITY, NAN, 1.0f / 256.0f, -1.0f / 256.0f
};

static float specialOrRandom(void) {
    if ((rng32() & 3) == 0)
        return kSpecials[rng32() % (sizeof(kSpecials) / sizeof(kSpecials[0]))];
    return (float)(int)(rng32() % 2001) / 500.0f - 2.0f;
}

static void runFloatToU8(const HistKernels *k, int width, int variant) {
    float *src = (float *)malloc((size_t)(width > 0 ? width : 1) * sizeof(float));
    uint8_t *ref = (uint8_t *)malloc((size_t)(width > 0 ? width : 1));
    uint8_t *got = (uint8_t *)malloc((size_t)(width > 0 ? width : 1));
    const float mul = (variant & 1) ? 224.0f : 255.0f;
    const float add = (variant & 2) ? 128.0f : 16.0f;
    for (int x = 0; x < width; x++) src[x] = specialOrRandom();
    HistFloatToU8RowScalar(src, ref, width, mul, add);
    int done = 0;
    if (k->floatToU8Row) done = k->floatToU8Row(src, got, width, mul, add);
    HistFloatToU8RowScalar(src + done, got + done, width - done, mul, add);
    if (done < 0 || done > width) fail("floatToU8 count out of range", width, variant);
    else if (memcmp(ref, got, (size_t)width) != 0) fail("floatToU8", width, variant);
    free(src); free(ref); free(got);
}

static void runScaleU8(const HistKernels *k, int width, int variant) {
    const int bps = 8 + (variant % 9);
    uint8_t *src = (uint8_t *)malloc((size_t)(width > 0 ? width : 1));
    uint16_t *ref = (uint16_t *)malloc((size_t)(width > 0 ? width : 1) * sizeof(uint16_t));
    uint16_t *got = (uint16_t *)malloc((size_t)(width > 0 ? width : 1) * sizeof(uint16_t));
    for (int x = 0; x < width; x++) src[x] = (uint8_t)rng32();
    HistScaleU8RowScalar(src, ref, width, bps);
    int done = 0;
    if (k->scaleU8Row) done = k->scaleU8Row(src, got, width, bps);
    HistScaleU8RowScalar(src + done, got + done, width - done, bps);
    if (done < 0 || done > width) fail("scaleU8 count out of range", width, variant);
    else if (memcmp(ref, got, (size_t)width * sizeof(uint16_t)) != 0) fail("scaleU8", width, variant);
    free(src); free(ref); free(got);
}

static void runU8Affine(const HistKernels *k, int width, int variant) {
    uint8_t *src = (uint8_t *)malloc((size_t)(width > 0 ? width : 1));
    float *ref = (float *)malloc((size_t)(width > 0 ? width : 1) * sizeof(float));
    float *got = (float *)malloc((size_t)(width > 0 ? width : 1) * sizeof(float));
    const float mul = (variant & 1) ? (219.0f / 255.0f) / 256.0f : 1.0f / 255.0f;
    const float add = (variant & 2) ? 16.0f / 256.0f : -128.0f / 256.0f;
    for (int x = 0; x < width; x++) src[x] = (uint8_t)rng32();
    HistU8AffineRowScalar(src, ref, width, mul, add);
    int done = 0;
    if (k->u8AffineRow) done = k->u8AffineRow(src, got, width, mul, add);
    HistU8AffineRowScalar(src + done, got + done, width - done, mul, add);
    if (done < 0 || done > width) fail("u8Affine count out of range", width, variant);
    else if (memcmp(ref, got, (size_t)width * sizeof(float)) != 0) fail("u8Affine", width, variant);
    free(src); free(ref); free(got);
}

static void runLumaU8(const HistKernels *k, int width, int variant) {
    const int shift = variant % 9;
    const int sawtooth = variant & 1;
    uint8_t *src = (uint8_t *)malloc((size_t)(width > 0 ? width : 1));
    uint8_t *ref = (uint8_t *)malloc((size_t)(width > 0 ? width : 1));
    uint8_t *got = (uint8_t *)malloc((size_t)(width > 0 ? width : 1));
    for (int x = 0; x < width; x++) src[x] = (uint8_t)rng32();
    HistLumaU8RowScalar(src, ref, width, shift, 255u, 256u, sawtooth);
    int done = 0;
    if (k->lumaU8Row) done = k->lumaU8Row(src, got, width, shift, 255u, 256u, sawtooth);
    HistLumaU8RowScalar(src + done, got + done, width - done, shift, 255u, 256u, sawtooth);
    if (done < 0 || done > width) fail("lumaU8 count out of range", width, variant);
    else if (memcmp(ref, got, (size_t)width) != 0) fail("lumaU8", width, variant);
    free(src); free(ref); free(got);
}

static void runLumaU16(const HistKernels *k, int width, int variant) {
    const int bps = 9 + (variant % 8);
    const int shift = variant % 9;
    const int sawtooth = variant & 1;
    const uint32_t maxVal = (1u << bps) - 1u;
    uint16_t *src = (uint16_t *)malloc((size_t)(width > 0 ? width : 1) * sizeof(uint16_t));
    uint16_t *ref = (uint16_t *)malloc((size_t)(width > 0 ? width : 1) * sizeof(uint16_t));
    uint16_t *got = (uint16_t *)malloc((size_t)(width > 0 ? width : 1) * sizeof(uint16_t));
    for (int x = 0; x < width; x++) src[x] = (uint16_t)rng32();
    HistLumaU16RowScalar(src, ref, width, shift, maxVal, maxVal + 1u, sawtooth);
    int done = 0;
    if (k->lumaU16Row) done = k->lumaU16Row(src, got, width, shift, maxVal, maxVal + 1u, sawtooth);
    HistLumaU16RowScalar(src + done, got + done, width - done, shift, maxVal, maxVal + 1u, sawtooth);
    if (done < 0 || done > width) fail("lumaU16 count out of range", width, variant);
    else if (memcmp(ref, got, (size_t)width * sizeof(uint16_t)) != 0) fail("lumaU16", width, variant);
    free(src); free(ref); free(got);
}

static void runLumaFloat(const HistKernels *k, int width, int variant) {
    const int shift = variant % 9;
    const int sawtooth = variant & 1;
    const int limited = variant & 2;
    const float scale = limited ? (56064.0f / 65535.0f) : 1.0f;
    const float offset = limited ? (4096.0f / 65535.0f) : 0.0f;
    float *src = (float *)malloc((size_t)(width > 0 ? width : 1) * sizeof(float));
    uint8_t *ref = (uint8_t *)malloc((size_t)(width > 0 ? width : 1));
    uint8_t *got = (uint8_t *)malloc((size_t)(width > 0 ? width : 1));
    for (int x = 0; x < width; x++) src[x] = specialOrRandom();
    HistLumaFloatRowScalar(src, ref, width, scale, offset, shift, sawtooth);
    int done = 0;
    if (k->lumaFloatRow) done = k->lumaFloatRow(src, got, width, scale, offset, shift, sawtooth);
    HistLumaFloatRowScalar(src + done, got + done, width - done, scale, offset, shift, sawtooth);
    if (done < 0 || done > width) fail("lumaFloat count out of range", width, variant);
    else if (memcmp(ref, got, (size_t)width) != 0) fail("lumaFloat", width, variant);
    free(src); free(ref); free(got);
}

static void runLutMax(const HistKernels *k, int width, int variant) {
    const uint8_t bg = (variant & 1) ? 24 : 0;
    const uint32_t maxCount = (uint32_t)width + 8;
    uint32_t *counts = (uint32_t *)malloc((size_t)(width > 0 ? width : 1) * sizeof(uint32_t));
    uint8_t *lut = (uint8_t *)malloc((size_t)maxCount + 4); /* three spare entries for the gather */
    uint8_t *ref = (uint8_t *)malloc((size_t)(width > 0 ? width : 1));
    uint8_t *got = (uint8_t *)malloc((size_t)(width > 0 ? width : 1));
    for (uint32_t c = 0; c <= maxCount; c++) lut[c] = (uint8_t)rng32();
    lut[maxCount + 1] = lut[maxCount + 2] = lut[maxCount + 3] = 0;
    for (int x = 0; x < width; x++) counts[x] = rng32() % (maxCount + 1);
    HistLutMaxRowScalar(counts, lut, ref, width, bg);
    int done = 0;
    if (k->lutMaxRow) done = k->lutMaxRow(counts, lut, got, width, bg);
    HistLutMaxRowScalar(counts + done, lut, got + done, width - done, bg);
    if (done < 0 || done > width) fail("lutMax count out of range", width, variant);
    else if (memcmp(ref, got, (size_t)width) != 0) fail("lutMax", width, variant);
    free(counts); free(lut); free(ref); free(got);
}

static void runAll(const HistKernels *k, int width, int variant) {
    runToU8(k, width, variant);
    runFloatToU8(k, width, variant);
    runScaleU8(k, width, variant);
    runU8Affine(k, width, variant);
    runLumaU8(k, width, variant);
    runLumaU16(k, width, variant);
    runLumaFloat(k, width, variant);
    runLutMax(k, width, variant);
}

static void runTable(const HistKernels *k) {
    printf("kernels: %s\n", k->name);
    for (int width = 0; width <= 200; ++width)
        runAll(k, width, width);
    for (int width = 0; width <= 200; ++width)
        runAll(k, width, width + 1);
    static const int specialWidths[] = {255, 256, 511, 512, 1023, 4095, 4096, 8192};
    for (int i = 0; i < (int)(sizeof(specialWidths) / sizeof(specialWidths[0])); ++i)
        runAll(k, specialWidths[i], i);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    /* Check every level the binary contains and the CPU can execute, not just
       the selected one: an AVX2 host still exercises the SSE2 kernels. */
    const int level = HistCpuLevel();
    const HistKernels *sel = HistSelectKernels();
    runTable(sel);
    if (level >= 1 && sel != HistKernelsSse2())
        runTable(HistKernelsSse2());
    if (level >= 2 && sel != HistKernelsAvx2())
        runTable(HistKernelsAvx2());
#else
    runTable(HistSelectKernels());
#endif

    if (gFailures == 0)
        printf("All kernel checks passed.\n");
    return gFailures == 0 ? 0 : 1;
}
