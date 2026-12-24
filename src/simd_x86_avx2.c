/* vapoursynth-histogram - AVX2 row kernels (compiled with -mavx2 or /arch:AVX2).
   See simd.h for the contract. */

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#include <immintrin.h>

#include "simd.h"

/* Fold 16-bit lanes: saturating add + logical shift keeps the result
   identical to the scalar (val + rnd) >> shift with clamp, including the
   overflow case (both saturate to 255). 32 samples per iteration; the 0xD8
   permute undoes the in-lane interleave of packus. */
int HistToU8RowAvx2(const uint16_t *src, uint8_t *dst, int width, int bps) {
    int x = 0;
    if (bps > 8) {
        const int shift = bps - 8;
        const __m256i rnd = _mm256_set1_epi16((short)(1 << (shift - 1)));
        for (; x + 32 <= width; x += 32) {
            __m256i v0 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_loadu_si256((const __m256i *)(src + x)), rnd), shift);
            __m256i v1 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_loadu_si256((const __m256i *)(src + x + 16)), rnd), shift);
            _mm256_storeu_si256((__m256i *)(dst + x),
                                _mm256_permute4x64_epi64(_mm256_packus_epi16(v0, v1), 0xD8));
        }
    } else {
        const __m256i lim = _mm256_set1_epi16(255);
        for (; x + 32 <= width; x += 32) {
            __m256i v0 = _mm256_min_epu16(_mm256_loadu_si256((const __m256i *)(src + x)), lim);
            __m256i v1 = _mm256_min_epu16(_mm256_loadu_si256((const __m256i *)(src + x + 16)), lim);
            _mm256_storeu_si256((__m256i *)(dst + x),
                                _mm256_permute4x64_epi64(_mm256_packus_epi16(v0, v1), 0xD8));
        }
    }
    return x;
}

int HistFloatToU8RowAvx2(const float *src, uint8_t *dst, int width, float mul, float add) {
    const __m256 vmul = _mm256_set1_ps(mul);
    const __m256 vadd = _mm256_set1_ps(add);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i v255i = _mm256_set1_epi32(255);
    int x = 0;
    for (; x + 16 <= width; x += 16) {
        __m256 v0 = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(src + x), vmul), vadd);
        __m256 v1 = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(src + x + 8), vmul), vadd);
        /* Round first, then clamp: the scalar reference is
           CLAMP((int)lrintf(mapped), 0, 255), and the (int) cast of the
           LONG_MAX/LONG_MIN that lrintf yields for +/-inf truncates to -1,
           which clamps to 0. cvtps_epi32 saturates to INT_MIN for those. */
        __m256i e0 = _mm256_cvtps_epi32(v0);
        __m256i e1 = _mm256_cvtps_epi32(v1);
        e0 = _mm256_max_epi32(_mm256_min_epi32(e0, v255i), zero);
        e1 = _mm256_max_epi32(_mm256_min_epi32(e1, v255i), zero);
        /* Pack each half of 8 floats to 8 bytes with 128-bit packs, then
           join the halves: the 256-bit packus lane interleave would need a
           finer permute than qword granularity allows. */
        __m128i h0 = _mm_packus_epi32(_mm256_castsi256_si128(e0), _mm256_extracti128_si256(e0, 1));
        __m128i h1 = _mm_packus_epi32(_mm256_castsi256_si128(e1), _mm256_extracti128_si256(e1, 1));
        h0 = _mm_packus_epi16(h0, h0);
        h1 = _mm_packus_epi16(h1, h1);
        _mm_storeu_si128((__m128i *)(dst + x), _mm_unpacklo_epi64(h0, h1));
    }
    return x;
}

int HistScaleU8RowAvx2(const uint8_t *src, uint16_t *dst, int width, int bps) {
    const __m256i zero = _mm256_setzero_si256();
    int x = 0;
    if (bps > 8) {
        const __m256i mul = _mm256_set1_epi16((short)(1 << (bps - 8)));
        for (; x + 32 <= width; x += 32) {
            __m256i b = _mm256_loadu_si256((const __m256i *)(src + x));
            __m256i w0 = _mm256_unpacklo_epi8(b, zero); /* bytes 0..7, 16..23 */
            __m256i w1 = _mm256_unpackhi_epi8(b, zero); /* bytes 8..15, 24..31 */
            _mm256_storeu_si256((__m256i *)(dst + x),
                                _mm256_mullo_epi16(_mm256_permute2x128_si256(w0, w1, 0x20), mul));
            _mm256_storeu_si256((__m256i *)(dst + x + 16),
                                _mm256_mullo_epi16(_mm256_permute2x128_si256(w0, w1, 0x31), mul));
        }
    } else {
        for (; x + 32 <= width; x += 32) {
            __m256i b = _mm256_loadu_si256((const __m256i *)(src + x));
            __m256i w0 = _mm256_unpacklo_epi8(b, zero);
            __m256i w1 = _mm256_unpackhi_epi8(b, zero);
            _mm256_storeu_si256((__m256i *)(dst + x), _mm256_permute2x128_si256(w0, w1, 0x20));
            _mm256_storeu_si256((__m256i *)(dst + x + 16), _mm256_permute2x128_si256(w0, w1, 0x31));
        }
    }
    return x;
}

int HistU8AffineRowAvx2(const uint8_t *src, float *dst, int width, float mul, float add) {
    const __m256 vmul = _mm256_set1_ps(mul);
    const __m256 vadd = _mm256_set1_ps(add);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(src + x))));
        f = _mm256_add_ps(_mm256_mul_ps(f, vmul), vadd);
        _mm256_storeu_ps(dst + x, f);
    }
    return x;
}

/* u8 row: shifted samples fit in 16-bit lanes (max 255 << 8 = 65280). */
int HistLumaU8RowAvx2(const uint8_t *src, uint8_t *dst, int width, int shift,
                      uint32_t maxVal, uint32_t moduloLimit, int sawtooth) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i vmax = _mm256_set1_epi16((short)maxVal);
    const __m256i vmod = _mm256_set1_epi16((short)moduloLimit);
    int x = 0;
    for (; x + 16 <= width; x += 16) {
        /* 16 bytes -> 16 words: unpack lo/hi per lane, then rejoin in order. */
        __m256i b = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(src + x)));
        __m256i p = _mm256_slli_epi16(_mm256_permute2x128_si256(_mm256_unpacklo_epi8(b, zero),
                                                                _mm256_unpackhi_epi8(b, zero), 0x20), shift);
        __m256i masked = _mm256_and_si256(p, vmax);
        __m256i out;
        if (sawtooth) {
            out = masked;
        } else {
            __m256i cond = _mm256_cmpgt_epi16(_mm256_and_si256(p, vmod), zero);
            out = _mm256_or_si256(_mm256_and_si256(cond, _mm256_sub_epi16(vmax, masked)),
                                  _mm256_andnot_si256(cond, masked));
        }
        /* Result is <= maxVal = 255 for 8-bit input: pack straight to bytes,
           no >> 8 (that shift only applies to the float path). */
        __m256i bytes = _mm256_permute4x64_epi64(_mm256_packus_epi16(out, zero), 0xD8);
        _mm_storeu_si128((__m128i *)(dst + x), _mm256_castsi256_si128(bytes));
    }
    return x;
}

/* 16-bit row: 32-bit lanes (p << shift can exceed 16 bits). */
int HistLumaU16RowAvx2(const uint16_t *src, uint16_t *dst, int width, int shift,
                       uint32_t maxVal, uint32_t moduloLimit, int sawtooth) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i vmax = _mm256_set1_epi32((int)maxVal);
    const __m256i vmod = _mm256_set1_epi32((int)moduloLimit);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        __m256i p = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(src + x))), shift);
        __m256i masked = _mm256_and_si256(p, vmax);
        __m256i out;
        if (sawtooth) {
            out = masked;
        } else {
            __m256i cond = _mm256_cmpgt_epi32(_mm256_and_si256(p, vmod), zero);
            out = _mm256_or_si256(_mm256_and_si256(cond, _mm256_sub_epi32(vmax, masked)),
                                  _mm256_andnot_si256(cond, masked));
        }
        /* 8 dwords (values up to 65535) -> 8 u16: narrow, then rejoin halves. */
        __m256i w = _mm256_packus_epi32(out, zero);
        _mm_storeu_si128((__m128i *)(dst + x),
                         _mm_unpacklo_epi64(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1)));
    }
    return x;
}

int HistLumaFloatRowAvx2(const float *src, uint8_t *dst, int width, float scale,
                         float offset, int shift, int sawtooth) {
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 voffset = _mm256_set1_ps(offset);
    const __m256 v65535 = _mm256_set1_ps(65535.0f);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i v65535i = _mm256_set1_epi32(65535);
    const __m256i vmax = _mm256_set1_epi32(65535);
    const __m256i vmod = _mm256_set1_epi32(65536);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        __m256 v = _mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(src + x), vscale), voffset), v65535);
        /* cvtps rounds to nearest even like lrintf and saturates out-of-range
           inputs (inf, NaN, huge) to INT_MIN; the clamp then maps them to 0,
           matching the scalar CLAMP(lrintf(fval), 0, 65535) whose lrintf
           overflows to LONG_MAX/LONG_MIN and whose (int) cast lands outside
           [0, 65535]. */
        __m256i e = _mm256_cvtps_epi32(v);
        e = _mm256_max_epi32(_mm256_min_epi32(e, v65535i), zero);
        __m256i p = _mm256_slli_epi32(e, shift);
        __m256i masked = _mm256_and_si256(p, vmax);
        __m256i out;
        if (sawtooth) {
            out = masked;
        } else {
            __m256i cond = _mm256_cmpgt_epi32(_mm256_and_si256(p, vmod), zero);
            out = _mm256_or_si256(_mm256_and_si256(cond, _mm256_sub_epi32(vmax, masked)),
                                  _mm256_andnot_si256(cond, masked));
        }
        /* out is 0..65535; the scalar takes (out >> 8), so shift in the dword
           domain first: packus saturates signed words, and a word of 65535 is
           -1 signed, which would saturate to 0 instead of 255. */
        __m256i o8 = _mm256_srli_epi32(out, 8);
        __m128i h = _mm_packus_epi32(_mm256_castsi256_si128(o8), _mm256_extracti128_si256(o8, 1));
        h = _mm_packus_epi16(h, h);
        _mm_storel_epi64((__m128i *)(dst + x), h);
    }
    return x;
}

/* lut[count] raised to bg, 8 samples per iteration: two dword gathers from the
   byte table (scale 1), low bytes extracted with pshufb (the gather dwords
   carry zeros in the upper bytes, which must not be stored); the caller keeps
   three spare zero entries at the end of the table for the over-read. The
   unsigned max uses the sign-flip trick because _mm_max_epi8 is signed. */
int HistLutMaxRowAvx2(const uint32_t *counts, const uint8_t *lut, uint8_t *dst,
                      int width, uint8_t bg) {
    const __m128i sign = _mm_set1_epi8((char)0x80);
    const __m128i bgv = _mm_set1_epi8((char)(bg ^ 0x80));
    const __m128i mff = _mm_set1_epi32(0xFF);
    const __m128i low = _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1,
                                      -1, -1, -1, -1, -1, -1, -1, -1);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        __m128i g0 = _mm_i32gather_epi32((const int *)lut,
                                         _mm_loadu_si128((const __m128i *)(counts + x)), 1);
        __m128i g1 = _mm_i32gather_epi32((const int *)lut,
                                         _mm_loadu_si128((const __m128i *)(counts + x + 4)), 1);
        g0 = _mm_shuffle_epi8(_mm_and_si128(g0, mff), low);
        g1 = _mm_shuffle_epi8(_mm_and_si128(g1, mff), low);
        g0 = _mm_xor_si128(_mm_max_epi8(_mm_xor_si128(g0, sign), bgv), sign);
        g1 = _mm_xor_si128(_mm_max_epi8(_mm_xor_si128(g1, sign), bgv), sign);
        /* Join the two nibble-groups: unpacklo gives [g0.b0-7, g1.b0-7], so
           the eight valid bytes sit at 0-3 and 8-11; compact them. */
        __m128i j = _mm_unpacklo_epi64(g0, g1);
        j = _mm_shuffle_epi8(j, _mm_setr_epi8(0, 1, 2, 3, 8, 9, 10, 11,
                                              -1, -1, -1, -1, -1, -1, -1, -1));
        _mm_storel_epi64((__m128i *)(dst + x), j);
    }
    return x;
}

#endif
