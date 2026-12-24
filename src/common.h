#ifndef COMMON_H
#define COMMON_H

#include <VapourSynth4.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MIN(a, b)  (((a) < (b)) ? (a) : (b))
#define MAX(a, b)  (((a) > (b)) ? (a) : (b))
#define CLAMP(x, lo, hi) (((x) < (lo)) ? (lo) : (((x) > (hi)) ? (hi) : (x)))

enum yuv_planes {
    Y = 0,
    U,
    V
};

/* Rounding right shift for integer samples (bps -> 8 bits). */
static inline int shift_to_u8(int val, int bps) {
    if (bps <= 8)
        return CLAMP(val, 0, 255);
    int shift = bps - 8;
    int rounded = (val + (1 << (shift - 1))) >> shift;
    return CLAMP(rounded, 0, 255);
}

/* Scale an 8-bit value [0, 255] up to target integer bit depth. */
static inline uint16_t scale_u8_to_bps(int val8, int bps) {
    if (bps <= 8)
        return (uint16_t)CLAMP(val8, 0, 255);
    return (uint16_t)(CLAMP(val8, 0, 255) << (bps - 8));
}

/* Map float sample [0.0, 1.0] (or chroma [-0.5, 0.5]) to [0, 255]. */
static inline int float_to_u8(float val, int is_chroma, int is_limited) {
    float mapped;
    if (is_chroma) {
        mapped = is_limited ? (val * 224.0f + 128.0f) : (val * 255.0f + 128.0f);
    } else {
        mapped = is_limited ? (val * 219.0f + 16.0f) : (val * 255.0f);
    }
    return CLAMP((int)lrintf(mapped), 0, 255);
}

/* Read the color range frame property. Note the two properties have
   inverted value semantics:
     _Range      (API 4.2+): 0 = limited, 1 = full
     _ColorRange (legacy)  : 1 = limited, 0 = full
   Returns is_limited. */
static inline int get_color_range(const VSAPI *vsapi, const VSMap *props, int default_limited) {
    int err = 0;
    int64_t r = vsapi->mapGetInt(props, "_Range", 0, &err);
    if (!err)
        return r == 0; /* VSC_RANGE_LIMITED */
    r = vsapi->mapGetInt(props, "_ColorRange", 0, &err);
    if (!err)
        return r == 1; /* VSC_RANGE_LIMITED (legacy numbering) */
    return default_limited;
}

/* Frequency-domain luma transform (Luma filter): shift, then triangle fold
   (sawtooth = 0) or wrap-around sawtooth (sawtooth = 1). Shared by luma.c and
   the scalar reference kernels in simd.c so both stay bit-identical. */
static inline uint32_t luma_transform(uint32_t p, int shift, uint32_t maxVal, uint32_t moduloLimit, int sawtooth) {
    uint32_t p_shifted = p << shift;
    uint32_t p_masked = p_shifted & maxVal;
    if (sawtooth)
        return p_masked;
    return (p_shifted & moduloLimit) ? (maxVal - p_masked) : p_masked;
}

/* Copy a plane row-by-row using exact row width in bytes (avoids src_stride > dst_stride overflow). */
static inline void copy_plane_bytes(uint8_t *dstp, int dst_stride, const uint8_t *srcp, int src_stride, size_t row_bytes, int height) {
    for (int y = 0; y < height; y++) {
        memcpy(dstp + (size_t)dst_stride * (size_t)y,
               srcp + (size_t)src_stride * (size_t)y,
               row_bytes);
    }
}

#endif
