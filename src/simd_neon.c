/* vapoursynth-histogram - NEON row kernels (AArch64; NEON is baseline, no
   extra flags needed). See simd.h for the contract. */

#include "simd.h"

#if defined(__aarch64__) || HIST_HAVE_NEON

#include <arm_neon.h>

int HistToU8RowNeon(const uint16_t *src, uint8_t *dst, int width, int bps) {
    int x = 0;
    if (bps > 8) {
        const int shift = bps - 8;
        const uint16x8_t rnd = vdupq_n_u16((uint16_t)(1 << (shift - 1)));
        /* NEON has no vshrq_u16 register variant; arithmetic/logical right
           shift is vshlq_u16 with a negative signed shift amount. */
        const int16x8_t vnegshift = vdupq_n_s16((int16_t)(-shift));
        for (; x + 8 <= width; x += 8) {
            uint16x8_t v = vshlq_u16(vqaddq_u16(vld1q_u16(src + x), rnd), vnegshift);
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
        for (; x + 8 <= width; x += 8) {
            uint16x8_t w = vmovl_u8(vld1_u8(src + x));
            vst1q_u16(dst + x, vmulq_u16(w, mul));
        }
    } else {
        for (; x + 8 <= width; x += 8) {
            vst1q_u16(dst + x, vmovl_u8(vld1_u8(src + x)));
        }
    }
    return x;
}

int HistU8AffineRowNeon(const uint8_t *src, float *dst, int width, float mul, float add) {
    const float32x4_t vmul = vdupq_n_f32(mul);
    const float32x4_t vadd = vdupq_n_f32(add);
    int x = 0;
    for (; x + 4 <= width; x += 4) {
        uint16x8_t w = vmovl_u8(vld1_u8(src + x));
        uint32x4_t u = vmovl_u16(vget_low_u16(w));
        float32x4_t f = vcvtq_f32_u32(u);
        vst1q_f32(dst + x, vaddq_f32(vmulq_f32(f, vmul), vadd));
    }
    return x;
}

int HistLumaU8RowNeon(const uint8_t *src, uint8_t *dst, int width, int shift,
                      uint32_t maxVal, uint32_t moduloLimit, int sawtooth) {
    const uint16x8_t vmax = vdupq_n_u16((uint16_t)maxVal);
    const uint16x8_t vmod = vdupq_n_u16((uint16_t)moduloLimit);
    const uint16x8_t zero = vdupq_n_u16(0);
    const int16x8_t vshift = vdupq_n_s16((int16_t)shift);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        uint16x8_t p = vshlq_u16(vmovl_u8(vld1_u8(src + x)), vshift);
        uint16x8_t masked = vandq_u16(p, vmax);
        uint16x8_t out;
        if (sawtooth) {
            out = masked;
        } else {
            uint16x8_t cond = vcgtq_u16(vandq_u16(p, vmod), zero);
            out = vbslq_u16(cond, vsubq_u16(vmax, masked), masked);
        }
        vst1_u8(dst + x, vqmovun_s16(vreinterpretq_s16_u16(out)));
    }
    return x;
}

int HistLumaU16RowNeon(const uint16_t *src, uint16_t *dst, int width, int shift,
                       uint32_t maxVal, uint32_t moduloLimit, int sawtooth) {
    const uint32x4_t vmax = vdupq_n_u32(maxVal);
    const uint32x4_t vmod = vdupq_n_u32(moduloLimit);
    const uint32x4_t zero = vdupq_n_u32(0);
    const int32x4_t vshift = vdupq_n_s32(shift);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        uint16x8_t s = vld1q_u16(src + x);
        uint32x4_t p0 = vshlq_u32(vmovl_u16(vget_low_u16(s)), vshift);
        uint32x4_t p1 = vshlq_u32(vmovl_u16(vget_high_u16(s)), vshift);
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
        vst1q_u16(dst + x, vcombine_u16(vqmovn_u32(out0), vqmovn_u32(out1)));
    }
    return x;
}

int HistLumaFloatRowNeon(const float *src, uint8_t *dst, int width, float scale,
                         float offset, int shift, int sawtooth) {
    const float32x4_t vscale = vdupq_n_f32(scale);
    const float32x4_t voffset = vdupq_n_f32(offset);
    const float32x4_t v65535_f = vdupq_n_f32(65535.0f);
    const float32x4_t vlimit = vdupq_n_f32(2147483648.0f); /* 2^31 */
    const int32x4_t zero_int = vdupq_n_s32(0);
    const int32x4_t v65535_s = vdupq_n_s32(65535);
    const uint32x4_t vmax = vdupq_n_u32(65535u);
    const uint32x4_t vmod = vdupq_n_u32(65536u);
    const uint32x4_t zero = vdupq_n_u32(0);
    const int32x4_t vshift = vdupq_n_s32(shift);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        float32x4_t v0 = vmulq_f32(vaddq_f32(vmulq_f32(vld1q_f32(src + x), vscale), voffset), v65535_f);
        float32x4_t v1 = vmulq_f32(vaddq_f32(vmulq_f32(vld1q_f32(src + x + 4), vscale), voffset), v65535_f);
        int32x4_t e0 = vcvtnq_s32_f32(v0);
        int32x4_t e1 = vcvtnq_s32_f32(v1);
        e0 = vbslq_s32(vcageq_f32(vabsq_f32(v0), vlimit), zero_int, e0);
        e1 = vbslq_s32(vcageq_f32(vabsq_f32(v1), vlimit), zero_int, e1);
        /* Signed clamp in int32 space BEFORE reinterpret. Original code used
           unsigned maxq_u32 which misbehaves for negative e0 (e.g. -1 becomes
           0xFFFFFFFF → 65535 instead of 0). */
        e0 = vminq_s32(vmaxq_s32(e0, zero_int), v65535_s);
        e1 = vminq_s32(vmaxq_s32(e1, zero_int), v65535_s);
        uint32x4_t p0 = vshlq_u32(vreinterpretq_u32_s32(e0), vshift);
        uint32x4_t p1 = vshlq_u32(vreinterpretq_u32_s32(e1), vshift);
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
        out0 = vshrq_n_u32(out0, 8);   /* constant 8, _n_ fine on MSVC */
        out1 = vshrq_n_u32(out1, 8);
        vst1_u8(dst + x, vqmovun_s16(vcombine_s16(
            vqmovn_s32(vreinterpretq_s32_u32(out0)),
            vqmovn_s32(vreinterpretq_s32_u32(out1)))));
    }
    return x;
}

#endif