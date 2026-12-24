/* vapoursynth-histogram - SSE2 row kernels.
   SSE2 is baseline on x86-64; on 32-bit x86 this file is compiled with
   -msse2 (GCC/Clang) or /arch:SSE2 (MSVC). See simd.h for the contract. */

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#include <string.h>

#include "simd.h"

#include <emmintrin.h>

/* Fold 16-bit lanes: saturating add + logical shift keeps the result
   identical to the scalar (val + rnd) >> shift with clamp, including the
   overflow case (both saturate to 255). 8 samples per iteration. */
int HistToU8RowSse2(const uint16_t *src, uint8_t *dst, int width, int bps) {
    const __m128i zero = _mm_setzero_si128();
    int x = 0;
    if (bps > 8) {
        const int shift = bps - 8;
        const __m128i rnd = _mm_set1_epi16((short)(1 << (shift - 1)));
        for (; x + 8 <= width; x += 8) {
            __m128i v = _mm_loadu_si128((const __m128i *)(src + x));
            v = _mm_srli_epi16(_mm_adds_epu16(v, rnd), shift);
            v = _mm_packus_epi16(v, zero);
            uint64_t b;
            _mm_storel_epi64((__m128i *)&b, v);
            memcpy(dst + x, &b, 8);
        }
    } else {
        /* Unsigned clamp to 255 with SSE2 only: XOR 0x8000 maps the unsigned
           range monotonically onto signed, so a signed min works. */
        const __m128i sign = _mm_set1_epi16((short)0x8000);
        const __m128i lim = _mm_set1_epi16((short)(255 ^ 0x8000));
        for (; x + 8 <= width; x += 8) {
            __m128i v = _mm_loadu_si128((const __m128i *)(src + x));
            v = _mm_xor_si128(_mm_min_epi16(_mm_xor_si128(v, sign), lim), sign);
            v = _mm_packus_epi16(v, zero);
            uint64_t b;
            _mm_storel_epi64((__m128i *)&b, v);
            memcpy(dst + x, &b, 8);
        }
    }
    return x;
}

int HistFloatToU8RowSse2(const float *src, uint8_t *dst, int width, float mul, float add) {
    const __m128 vmul = _mm_set1_ps(mul);
    const __m128 vadd = _mm_set1_ps(add);
    /* SSE2 has no rounded float->int conversion (cvtps2dq is SSE4.1), so round
       with the 1.5*2^23 magic add/sub trick, which is exact round-to-nearest-
       even for |v| < 2^22. MinGW lrintf overflows to LONG_MIN (-> clamp 0) for
       |v| >= 2^31, inf and NaN; values in [2^22, 2^31) are exact there and
       clamp to the max — handled by the hp override below. */
    const __m128 vmagic = _mm_set1_ps(12582912.0f); /* 1.5 * 2^23 */
    const __m128 vlimit = _mm_set1_ps(4194304.0f);  /* 2^22 */
    const __m128 v2147483648 = _mm_set1_ps(2147483648.0f); /* 2^31 */
    const __m128 vsignbit = _mm_set1_ps(-0.0f);
    const __m128i zero = _mm_setzero_si128();
    const __m128i v255 = _mm_set1_epi32(255);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        __m128 v0 = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(src + x), vmul), vadd);
        __m128 v1 = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(src + x + 4), vmul), vadd);
        __m128 i0 = _mm_cmplt_ps(_mm_andnot_ps(vsignbit, v0), vlimit);
        __m128 i1 = _mm_cmplt_ps(_mm_andnot_ps(vsignbit, v1), vlimit);
        __m128i e0 = _mm_cvttps_epi32(_mm_sub_ps(_mm_add_ps(v0, vmagic), vmagic));
        __m128i e1 = _mm_cvttps_epi32(_mm_sub_ps(_mm_add_ps(v1, vmagic), vmagic));
        e0 = _mm_and_si128(e0, _mm_castps_si128(i0));
        e1 = _mm_and_si128(e1, _mm_castps_si128(i1));
        /* SSE2-only clamp to [0, 255] (min/max_epi32 is SSE4.1). */
        e0 = _mm_andnot_si128(_mm_cmpgt_epi32(zero, e0), e0);
        e1 = _mm_andnot_si128(_mm_cmpgt_epi32(zero, e1), e1);
        __m128i big0 = _mm_cmpgt_epi32(e0, v255);
        __m128i big1 = _mm_cmpgt_epi32(e1, v255);
        e0 = _mm_or_si128(_mm_and_si128(big0, v255), _mm_andnot_si128(big0, e0));
        e1 = _mm_or_si128(_mm_and_si128(big1, v255), _mm_andnot_si128(big1, e1));
        /* [2^22, 2^31) is exact in scalar lrintf and clamps to 255; >= 2^31,
           +-inf and NaN overflow to LONG_MIN, which clamps to 0. */
        __m128 hp0 = _mm_and_ps(_mm_cmple_ps(vlimit, v0), _mm_cmplt_ps(v0, v2147483648));
        __m128 hp1 = _mm_and_ps(_mm_cmple_ps(vlimit, v1), _mm_cmplt_ps(v1, v2147483648));
        e0 = _mm_or_si128(_mm_and_si128(_mm_castps_si128(hp0), v255), _mm_andnot_si128(_mm_castps_si128(hp0), e0));
        e1 = _mm_or_si128(_mm_and_si128(_mm_castps_si128(hp1), v255), _mm_andnot_si128(_mm_castps_si128(hp1), e1));
        __m128i p = _mm_packs_epi32(e0, e1);
        p = _mm_packus_epi16(p, p);
        uint64_t b;
        _mm_storel_epi64((__m128i *)&b, p);
        memcpy(dst + x, &b, 8);
    }
    return x;
}

int HistScaleU8RowSse2(const uint8_t *src, uint16_t *dst, int width, int bps) {
    const __m128i zero = _mm_setzero_si128();
    int x = 0;
    if (bps > 8) {
        const __m128i mul = _mm_set1_epi16((short)(1 << (bps - 8)));
        for (; x + 16 <= width; x += 16) {
            __m128i w0 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(src + x)), zero);
            __m128i w1 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(src + x + 8)), zero);
            _mm_storeu_si128((__m128i *)(dst + x), _mm_mullo_epi16(w0, mul));
            _mm_storeu_si128((__m128i *)(dst + x + 8), _mm_mullo_epi16(w1, mul));
        }
    } else {
        for (; x + 16 <= width; x += 16) {
            __m128i w0 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(src + x)), zero);
            __m128i w1 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(src + x + 8)), zero);
            _mm_storeu_si128((__m128i *)(dst + x), w0);
            _mm_storeu_si128((__m128i *)(dst + x + 8), w1);
        }
    }
    return x;
}

int HistU8AffineRowSse2(const uint8_t *src, float *dst, int width, float mul, float add) {
    const __m128 vmul = _mm_set1_ps(mul);
    const __m128 vadd = _mm_set1_ps(add);
    const __m128i zero = _mm_setzero_si128();
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        __m128i w = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(src + x)), zero);
        __m128 f0 = _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(w, zero)), vmul), vadd);
        __m128 f1 = _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(w, zero)), vmul), vadd);
        _mm_storeu_ps(dst + x, f0);
        _mm_storeu_ps(dst + x + 4, f1);
    }
    return x;
}

/* u8 row: shifted samples fit in 16-bit lanes (max 255 << 8 = 65280). */
int HistLumaU8RowSse2(const uint8_t *src, uint8_t *dst, int width, int shift,
                      uint32_t maxVal, uint32_t moduloLimit, int sawtooth) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i vmax = _mm_set1_epi16((short)maxVal);
    const __m128i vmod = _mm_set1_epi16((short)moduloLimit);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        __m128i p = _mm_slli_epi16(_mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(src + x)), zero), shift);
        __m128i masked = _mm_and_si128(p, vmax);
        __m128i out;
        if (sawtooth) {
            out = masked;
        } else {
            __m128i cond = _mm_cmpgt_epi16(_mm_and_si128(p, vmod), zero);
            out = _mm_or_si128(_mm_and_si128(cond, _mm_sub_epi16(vmax, masked)),
                               _mm_andnot_si128(cond, masked));
        }
        /* Result is <= maxVal = 255 for 8-bit input: pack straight to bytes,
           no >> 8 (that shift only applies to the float path). */
        __m128i b = _mm_packus_epi16(out, zero);
        uint64_t bytes;
        _mm_storel_epi64((__m128i *)&bytes, b);
        memcpy(dst + x, &bytes, 8);
    }
    return x;
}

/* 16-bit row: 32-bit lanes (p << shift can exceed 16 bits); 4 samples per iteration. */
int HistLumaU16RowSse2(const uint16_t *src, uint16_t *dst, int width, int shift,
                       uint32_t maxVal, uint32_t moduloLimit, int sawtooth) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i vmax = _mm_set1_epi32((int)maxVal);
    const __m128i vmod = _mm_set1_epi32((int)moduloLimit);
    const __m128i vbias = _mm_set1_epi32(32768);
    const __m128i vflip = _mm_set1_epi16((short)0x8000);
    int x = 0;
    for (; x + 4 <= width; x += 4) {
        /* Widen 4 u16 samples to 4 dwords: loadl already places the samples
           in words 0-3; unpacklo_epi16 interleaves those words with zero so
           dwords 0-3 hold the samples. */
        __m128i w = _mm_loadl_epi64((const __m128i *)(src + x));
        __m128i p = _mm_slli_epi32(_mm_unpacklo_epi16(w, zero), shift);
        __m128i masked = _mm_and_si128(p, vmax);
        __m128i out;
        if (sawtooth) {
            out = masked;
        } else {
            __m128i cond = _mm_cmpgt_epi32(_mm_and_si128(p, vmod), zero);
            out = _mm_or_si128(_mm_and_si128(cond, _mm_sub_epi32(vmax, masked)),
                               _mm_andnot_si128(cond, masked));
        }
        /* Narrow 4 dwords to 4 words: bias by 32768 so every value lands in
           the signed-word range and packs_epi32 is exact, then flip the sign
           bit back (mod-2^16 add of 32768 == xor 0x8000). */
        __m128i s = _mm_sub_epi32(out, vbias);
        __m128i pk = _mm_packs_epi32(s, zero);
        _mm_storel_epi64((__m128i *)(dst + x), _mm_xor_si128(pk, vflip));
    }
    return x;
}

int HistLumaFloatRowSse2(const float *src, uint8_t *dst, int width, float scale,
                         float offset, int shift, int sawtooth) {
    const __m128 vscale = _mm_set1_ps(scale);
    const __m128 voffset = _mm_set1_ps(offset);
    const __m128 v65535 = _mm_set1_ps(65535.0f);
    /* SSE2-only RNE float->int via the 1.5*2^23 magic add/sub trick (exact
       for |v| < 2^22). MinGW lrintf overflows to LONG_MIN (-> clamp 0) for
       |v| >= 2^31, inf and NaN; values in [2^22, 2^31) are exact there and
       clamp to the max — handled by the hp override below. */
    const __m128 vmagic = _mm_set1_ps(12582912.0f); /* 1.5 * 2^23 */
    const __m128 vlimit = _mm_set1_ps(4194304.0f);  /* 2^22 */
    const __m128 v2147483648 = _mm_set1_ps(2147483648.0f); /* 2^31 */
    const __m128 vsignbit = _mm_set1_ps(-0.0f);
    const __m128i zero = _mm_setzero_si128();
    const __m128i v65535i = _mm_set1_epi32(65535);
    const __m128i vmax = _mm_set1_epi32(65535);
    const __m128i vmod = _mm_set1_epi32(65536);
    int x = 0;
    for (; x + 4 <= width; x += 4) {
        __m128 v = _mm_mul_ps(_mm_add_ps(_mm_mul_ps(_mm_loadu_ps(src + x), vscale), voffset), v65535);
        __m128 inr = _mm_cmplt_ps(_mm_andnot_ps(vsignbit, v), vlimit);
        __m128i e = _mm_cvttps_epi32(_mm_sub_ps(_mm_add_ps(v, vmagic), vmagic));
        e = _mm_and_si128(e, _mm_castps_si128(inr));
        /* SSE2-only clamp to [0, 65535] (min/max_epi32 is SSE4.1). */
        e = _mm_andnot_si128(_mm_cmpgt_epi32(zero, e), e);
        __m128i big = _mm_cmpgt_epi32(e, v65535i);
        e = _mm_or_si128(_mm_and_si128(big, v65535i), _mm_andnot_si128(big, e));
        /* Scalar lrintf is exact in [2^22, 2^31), which clamps to the max;
           >= 2^31, +-inf and NaN overflow to LONG_MIN, which clamps to 0
           (the magic trick and the in-range mask already give 0 there). */
        __m128 hp = _mm_and_ps(_mm_cmple_ps(vlimit, v), _mm_cmplt_ps(v, v2147483648));
        e = _mm_or_si128(_mm_and_si128(_mm_castps_si128(hp), v65535i),
                         _mm_andnot_si128(_mm_castps_si128(hp), e));
        __m128i p = _mm_slli_epi32(e, shift);
        __m128i masked = _mm_and_si128(p, vmax);
        __m128i out;
        if (sawtooth) {
            out = masked;
        } else {
            __m128i cond = _mm_cmpgt_epi32(_mm_and_si128(p, vmod), zero);
            out = _mm_or_si128(_mm_and_si128(cond, _mm_sub_epi32(vmax, masked)),
                               _mm_andnot_si128(cond, masked));
        }
        /* The scalar takes (out >> 8): shift in the dword domain first, since
           packs/packus saturate signed values and 65535 is -1 as a word. */
        out = _mm_srli_epi32(out, 8);
        __m128i bytes8 = _mm_packus_epi16(_mm_packs_epi32(out, zero), zero);
        uint64_t b4;
        _mm_storel_epi64((__m128i *)&b4, bytes8);
        dst[x + 0] = (uint8_t)(b4 & 0xFF);
        dst[x + 1] = (uint8_t)((b4 >> 8) & 0xFF);
        dst[x + 2] = (uint8_t)((b4 >> 16) & 0xFF);
        dst[x + 3] = (uint8_t)(b4 >> 24);
    }
    return x;
}

#endif
