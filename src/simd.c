/* vapoursynth-histogram - scalar reference kernels, CPU detection and kernel
   selection (see simd.h). The scalar loops mirror the per-sample operations
   of the filters bit for bit; every SIMD level must reproduce them exactly. */

#include <math.h>

#include "common.h"
#include "simd.h"

void HistToU8RowScalar(const uint16_t *src, uint8_t *dst, int width, int bps) {
    for (int x = 0; x < width; x++)
        dst[x] = shift_to_u8(src[x], bps);
}

void HistFloatToU8RowScalar(const float *src, uint8_t *dst, int width, float mul, float add) {
    for (int x = 0; x < width; x++) {
        float mapped = src[x] * mul + add;
        dst[x] = CLAMP((int)lrintf(mapped), 0, 255);
    }
}

void HistScaleU8RowScalar(const uint8_t *src, uint16_t *dst, int width, int bps) {
    for (int x = 0; x < width; x++)
        dst[x] = scale_u8_to_bps(src[x], bps);
}

void HistU8AffineRowScalar(const uint8_t *src, float *dst, int width, float mul, float add) {
    for (int x = 0; x < width; x++)
        dst[x] = (float)src[x] * mul + add;
}

void HistLumaU8RowScalar(const uint8_t *src, uint8_t *dst, int width, int shift,
                         uint32_t maxVal, uint32_t moduloLimit, int sawtooth) {
    /* maxVal is 255 for 8-bit input, so the transform result fits in a byte
       directly — no >> 8 (that shift only applies to the float path). */
    for (int x = 0; x < width; x++)
        dst[x] = (uint8_t)luma_transform(src[x], shift, maxVal, moduloLimit, sawtooth);
}

void HistLumaU16RowScalar(const uint16_t *src, uint16_t *dst, int width, int shift,
                          uint32_t maxVal, uint32_t moduloLimit, int sawtooth) {
    for (int x = 0; x < width; x++)
        dst[x] = (uint16_t)luma_transform(src[x], shift, maxVal, moduloLimit, sawtooth);
}

void HistLumaFloatRowScalar(const float *src, uint8_t *dst, int width, float scale,
                            float offset, int shift, int sawtooth) {
    for (int x = 0; x < width; x++) {
        float fval = (src[x] * scale + offset) * 65535.0f;
        uint32_t p = (uint32_t)CLAMP(lrintf(fval), 0, 65535);
        dst[x] = (uint8_t)(luma_transform(p, shift, 65535u, 65536u, sawtooth) >> 8);
    }
}

void HistLutMaxRowScalar(const uint32_t *counts, const uint8_t *lut, uint8_t *dst,
                         int width, uint8_t bg) {
    for (int x = 0; x < width; x++) {
        uint8_t val = lut[counts[x]];
        dst[x] = (val > bg) ? val : bg;
    }
}

/* ------------------------------------------------------------------------ */

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>

/* Level the CPU and the operating system support: 0 = none, 1 = SSE2, 2 = AVX2. */
static int DetectX86Level(void) {
    int info[4];
    __cpuid(info, 0);
    const int maxLeaf = info[0];
    if (maxLeaf < 1)
        return 0;
    __cpuid(info, 1);
    if (!(info[3] & (1 << 26))) /* SSE2 */
        return 0;
    if (!(info[2] & (1 << 27)) || !(info[2] & (1 << 28))) /* XSAVE + AVX */
        return 1;
    if ((_xgetbv(0) & 0x6) != 0x6) /* XMM and YMM state enabled */
        return 1;
    if (maxLeaf < 7)
        return 1;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) ? 2 : 1; /* AVX2 */
}
#else
static int DetectX86Level(void) {
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        return 2;
    if (__builtin_cpu_supports("sse2"))
        return 1;
    return 0;
}
#endif

static const HistKernels kScalar = {"C", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};
static const HistKernels kSse2 = {"SSE2", HistToU8RowSse2, HistFloatToU8RowSse2,
                                  HistScaleU8RowSse2, HistU8AffineRowSse2,
                                  HistLumaU8RowSse2, HistLumaU16RowSse2,
                                  HistLumaFloatRowSse2, NULL};
static const HistKernels kAvx2 = {"AVX2", HistToU8RowAvx2, HistFloatToU8RowAvx2,
                                  HistScaleU8RowAvx2, HistU8AffineRowAvx2,
                                  HistLumaU8RowAvx2, HistLumaU16RowAvx2,
                                  HistLumaFloatRowAvx2, HistLutMaxRowAvx2};

const HistKernels *HistSelectKernels(void) {
    /* Created on the script thread before any frame runs; the lazy init is
       racy at worst into the same value. */
    int level = HistCpuLevel();
    return level == 2 ? &kAvx2 : level == 1 ? &kSse2 : &kScalar;
}

int HistCpuLevel(void) {
    static int level = -1;
    if (level < 0)
        level = DetectX86Level();
    return level;
}

const HistKernels *HistKernelsSse2(void) { return &kSse2; }
const HistKernels *HistKernelsAvx2(void) { return &kAvx2; }

#elif defined(__aarch64__) || defined(_M_ARM64)

/* NEON is baseline on AArch64: no runtime check needed. */
static const HistKernels kNeon = {"NEON", HistToU8RowNeon, HistFloatToU8RowNeon,
                                  HistScaleU8RowNeon, HistU8AffineRowNeon,
                                  HistLumaU8RowNeon, HistLumaU16RowNeon,
                                  HistLumaFloatRowNeon, NULL};

const HistKernels *HistSelectKernels(void) {
    return &kNeon;
}

#else

static const HistKernels kScalar = {"C", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};

const HistKernels *HistSelectKernels(void) {
    return &kScalar;
}

#endif
