/* vapoursynth-histogram - NEON row kernels (AArch64; NEON is baseline, no
   extra flags needed). See simd.h for the contract. */

#if defined(__aarch64__) || defined(_M_ARM64)

#include <arm_neon.h>

#include "simd.h"

int HistToU8RowNeon(const uint16_t *src, uint8_t *dst, int width, int bps) {
    int x = 0;
    if (bps > 8) {
        const int shift = bps - 8;
        const uint16x8_t rnd = vdupq_n_u16((uint16_t)(1 << (shift - 1)));
        for (; x + 8 <= width; x += 8) {
            /* Saturating add: the overflow case lands on 255 after the shift,
               same as the scalar (val + rnd) >> shift with clamp. */
            uint16x8_t v = vshrq_n_u16(vqaddq_u16(vld1q_u16(src + x), rnd), shift);
            vst1_u8(dst + x, vqmovun_s16(vreinterpretq_s16_u16(v)));
        }
    } else {
        const uint16x8_t lim = vdupq_n_u16(255);
        for (; x + 8 <= width; x += 8) {
            uint16x8_t v = vminq_u16(vld1q_u16(src + x), lim);
            vst1_u8(dst + x, vqmovun_s16(vreinterpretq_s16_u16(v)));
        }
    }
    return x;
}

int HistFloatToU8RowNeon(const float *src, uint8_t *dst, int width, float mul, float add) {
    const float32x4_t vmul = vdupq_n_f32(mul);
    const float32x4_t vadd = vdupq_n_f32(add);
    /* vcvtnq rounds to nearest even like lrintf; inputs outside the int32
       range (inf, huge) are forced to 0, matching the scalar
       CLAMP((int)lrintf(v), 0, 255) whose lrintf overflows to
       LONG_MAX/LONG_MIN and whose (int) cast clamps to 0. NaN converts to 0
       and the range compare is false, so it stays 0 as well. */
    const float32x4_t vlimit = vdupq_n_f32(2147483648.0f); /* 2^31 */
    const int32x4_t zero = vdupq_n_s32(0);
    const int32x4_t v255 = vdupq_n_s32(255);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        float32x4_t v0 = vaddq_f32(vmulq_f32(vld1q_f32(src + x), vmul), vadd);
        float32x4_t v1 = vaddq_f32(vmulq_f32(vld1q_f32(src + x + 4), vmul), vadd);
        int32x4_t e0 = vcvtnq_s32_f32(v0);
        int32x4_t e1 = vcvtnq_s32_f32(v1);
        e0 = vbslq_s32(vcageq_f32(vabsq_f32(v0), vlimit), zero, e0);
        e1 = vbslq_s32(vcageq_f32(vabsq_f32(v1), vlimit), zero, e1);
        e0 = vmaxq_s32(vminq_s32(e0, v255), zero);
        e1 = vmaxq_s32(vminq_s32(e1, v255), zero);
        vst1_u8(dst + x, vqmovun_s16(vcombine_s16(vqmovn_s32(e0), vqmovn_s32(e1))));
    }
    return x;
}

int HistScaleU8RowNeon(const uint8_t *src, uint16_t *dst, int width, int bps) {
    int x = 0;
    if (bps > 8) {
        const uint16x8_t mul = vdupq_n_u16((uint16_t)(1 << (bps - 8)));
        for (; x + 8 <= width; x += 8)
            vst1q_u16(dst + x, vmulq_n_u16(vpaddl_u8(vld1_u8(src + x)), mul));
    } else {
        for (; x + 8 <= width; x += 8)
            vst1q_u16(dst + x, vpaddl_u8(vld1_u8(src + x)));
    }
    return x;
}

int HistU8AffineRowNeon(const uint8_t *src, float *dst, int width, float mul, float add) {
    const float32x4_t vmul = vdupq_n_f32(mul);
    const float32x4_t vadd = vdupq_n_f32(add);
    int x = 0;
    for (; x + 4 <= width; x += 4) {
        uint32x4_t u = vpaddl_u32(vpaddl_u8(vld1_u8(src + x)));
        float32x4_t f = vcvtq_f32_u32(u);
        vst1q_f32(dst + x, vaddq_f32(vmulq_f32(f, vmul), vadd));
    }
    return x;
}

/* u8 row: shifted samples fit in 16-bit lanes (max 255 << 8 = 65280). */
int HistLumaU8RowNeon(const uint8_t *src, uint8_t *dst, int width, int shift,
                      uint32_t maxVal, uint32_t moduloLimit, int sawtooth) {
    const uint16x8_t vmax = vdupq_n_u16((uint16_t)maxVal);
    const uint16x8_t vmod = vdupq_n_u16((uint16_t)moduloLimit);
    const uint16x8_t zero = vdupq_n_u16(0);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        uint16x8_t p = vshlq_n_u16(vpaddl_u8(vld1_u8(src + x)), shift);
        uint16x8_t masked = vandq_u16(p, vmax);
        uint16x8_t out;
        if (sawtooth) {
            out = masked;
        } else {
            uint16x8_t cond = vcgtq_u16(vandq_u16(p, vmod), zero);
            out = vbslq_u16(cond, vsubq_u16(vmax, masked), masked);
        }
        /* Result is <= maxVal = 255 for 8-bit input: narrow straight to bytes,
           no >> 8 (that shift only applies to the float path). */
        vst1_u8(dst + x, vqmovun_s16(out));
    }
    return x;
}

/* 16-bit row: 32-bit lanes (p << shift can exceed 16 bits). */
int HistLumaU16RowNeon(const uint16_t *src, uint16_t *dst, int width, int shift,
                       uint32_t maxVal, uint32_t moduloLimit, int sawtooth) {
    const uint32x4_t vmax = vdupq_n_u32(maxVal);
    const uint32x4_t vmod = vdupq_n_u32(moduloLimit);
    const uint32x4_t zero = vdupq_n_u32(0);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        uint16x8_t s = vld1q_u16(src + x);
        uint32x4_t p0 = vshlq_n_u32(vpaddlq_u16(vget_low_u16(s)), shift);
        uint32x4_t p1 = vshlq_n_u32(vpaddlq_u16(vget_high_u16(s)), shift);
        uint32x4_t out0, out1;
        if (sawtooth) {
            out0 = vandq_u32(p0, vmax);
            out1 = vandq_u32(p1, vmax);
        } else {
            out0 = vbslq_u32(vcgtq_u32(vandq_u32(p0, vmod), zero),
                             vsubq_u32(vmax, vandq_u32(p0, vmax)), vandq_u32(p0, vmax));
            out1 = vbslq_u32(vcgtq_u32(vandq_u32(p1, vmod), zero),
                             vsubq_u32(vmax, vandq_u32(p1, vmax)), vandq_u32(p1, vmax));
        }
        vst1q_u32(dst + x, out0);
        vst1q_u32(dst + x + 4, out1);
    }
    return x;
}

int HistLumaFloatRowNeon(const float *src, uint8_t *dst, int width, float scale,
                         float offset, int shift, int sawtooth) {
    const float32x4_t vscale = vdupq_n_f32(scale);
    const float32x4_t voffset = vdupq_n_f32(offset);
    const float32x4_t v65535 = vdupq_n_f32(65535.0f);
    const float32x4_t vlimit = vdupq_n_f32(2147483648.0f); /* 2^31 */
    const int32x4_t zero_int = vdupq_n_s32(0);
    const uint32x4_t vmax = vdupq_n_u32(65535u);
    const uint32x4_t vmod = vdupq_n_u32(65536u);
    const uint32x4_t zero = vdupq_n_u32(0);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        float32x4_t v0 = vmulq_f32(vaddq_f32(vmulq_f32(vld1q_f32(src + x), vscale), voffset), v65535);
        float32x4_t v1 = vmulq_f32(vaddq_f32(vmulq_f32(vld1q_f32(src + x + 4), vscale), voffset), v65535);
        /* vcvtnq rounds to nearest even like lrintf; inputs outside the int32
           range (inf, huge) are forced to 0, matching the scalar
           CLAMP(lrintf(v), 0, 65535) whose lrintf overflows to
           LONG_MAX/LONG_MIN and whose (int) cast lands outside the range. */
        int32x4_t e0 = vcvtnq_s32_f32(v0);
        int32x4_t e1 = vcvtnq_s32_f32(v1);
        e0 = vbslq_s32(vcageq_f32(vabsq_f32(v0), vlimit), zero_int, e0);
        e1 = vbslq_s32(vcageq_f32(vabsq_f32(v1), vlimit), zero_int, e1);
        uint32x4_t p0 = vshlq_n_u32(vminq_u32(vmaxq_u32((uint32x4_t)e0, zero), vmax), shift);
        uint32x4_t p1 = vshlq_n_u32(vminq_u32(vmaxq_u32((uint32x4_t)e1, zero), vmax), shift);
        uint32x4_t out0, out1;
        if (sawtooth) {
            out0 = vandq_u32(p0, vmax);
            out1 = vandq_u32(p1, vmax);
        } else {
            out0 = vbslq_u32(vcgtq_u32(vandq_u32(p0, vmod), zero),
                             vsubq_u32(vmax, vandq_u32(p0, vmax)), vandq_u32(p0, vmax));
            out1 = vbslq_u32(vcgtq_u32(vandq_u32(p1, vmod), zero),
                             vsubq_u32(vmax, vandq_u32(p1, vmax)), vandq_u32(p1, vmax));
        }
        out0 = vshrq_n_u32(out0, 8);
        out1 = vshrq_n_u32(out1, 8);
        vst1_u8(dst + x, vqmovun_s16(vcombine_s16(vqmovn_s32((int32x4_t)out0), vqmovn_s32((int32x4_t)out1))));
    }
    return x;
}

#endif
