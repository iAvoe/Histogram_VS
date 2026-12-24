// vapoursynth-histogram - SIMD row kernels (x86/x86-64: SSE2, AVX2; AArch64: NEON)
//
// Each kernel reproduces the scalar reference loops bit for bit (no fused
// multiply-add, strict IEEE), so the scalar fallback and every SIMD level
// produce identical output. A kernel processes whole vectors and returns the
// number of samples it produced; the caller finishes the tail with the scalar
// reference.
//
// This header is included by translation units compiled with a fixed ISA
// (-msse2, -mavx2, /arch:AVX2, ...). It must stay free of inline functions:
// the linker would otherwise be free to keep the wide-encoded copy of such a
// function for the whole binary.

#ifndef SIMD_H
#define SIMD_H

#include <stdint.h>
#include <stddef.h>

/* Row kernels: process as many whole vectors as fit into one plane row and
   return how many samples they produced; the caller finishes the row with the
   scalar reference. */

/* Fold a 16-bit row to 8-bit bins: clamp for bps <= 8, round-and-shift above. */
typedef int (*HistToU8RowFn)(const uint16_t *src, uint8_t *dst, int width, int bps);
/* Map a float row to 8-bit bins: clamp(lrintf(src * mul + add), 0, 255). */
typedef int (*HistFloatToU8RowFn)(const float *src, uint8_t *dst, int width, float mul, float add);
/* Scale an 8-bit row up to the target integer bit depth (x << (bps - 8)). */
typedef int (*HistScaleU8RowFn)(const uint8_t *src, uint16_t *dst, int width, int bps);
/* Affine map of an 8-bit row to float: (float)src * mul + add (no clamp). */
typedef int (*HistU8AffineRowFn)(const uint8_t *src, float *dst, int width, float mul, float add);
/* Frequency-domain luma transform on a u8 row (out = transform(p) >> 8). */
typedef int (*HistLumaU8RowFn)(const uint8_t *src, uint8_t *dst, int width, int shift,
                               uint32_t maxVal, uint32_t moduloLimit, int sawtooth);
/* Frequency-domain luma transform on a 16-bit row (out = transform(p)). */
typedef int (*HistLumaU16RowFn)(const uint16_t *src, uint16_t *dst, int width, int shift,
                                uint32_t maxVal, uint32_t moduloLimit, int sawtooth);
/* Float luma row: map to 16-bit with (src * scale + offset) * 65535, transform, >> 8. */
typedef int (*HistLumaFloatRowFn)(const float *src, uint8_t *dst, int width, float scale,
                                  float offset, int shift, int sawtooth);
/* lut[count] raised to bg: max(lut[count], bg) per sample (lut non-null). */
typedef int (*HistLutMaxRowFn)(const uint32_t *counts, const uint8_t *lut, uint8_t *dst,
                               int width, uint8_t bg);

/* The scalar reference implementations, used directly on CPUs without SIMD
   and for the tail of every SIMD row. */
void HistToU8RowScalar(const uint16_t *src, uint8_t *dst, int width, int bps);
void HistFloatToU8RowScalar(const float *src, uint8_t *dst, int width, float mul, float add);
void HistScaleU8RowScalar(const uint8_t *src, uint16_t *dst, int width, int bps);
void HistU8AffineRowScalar(const uint8_t *src, float *dst, int width, float mul, float add);
void HistLumaU8RowScalar(const uint8_t *src, uint8_t *dst, int width, int shift,
                         uint32_t maxVal, uint32_t moduloLimit, int sawtooth);
void HistLumaU16RowScalar(const uint16_t *src, uint16_t *dst, int width, int shift,
                          uint32_t maxVal, uint32_t moduloLimit, int sawtooth);
void HistLumaFloatRowScalar(const float *src, uint8_t *dst, int width, float scale,
                            float offset, int shift, int sawtooth);
void HistLutMaxRowScalar(const uint32_t *counts, const uint8_t *lut, uint8_t *dst,
                         int width, uint8_t bg);

typedef struct HistKernels {
    const char *name;
    HistToU8RowFn toU8Row;             /* may be null: scalar only */
    HistFloatToU8RowFn floatToU8Row;
    HistScaleU8RowFn scaleU8Row;
    HistU8AffineRowFn u8AffineRow;
    HistLumaU8RowFn lumaU8Row;
    HistLumaU16RowFn lumaU16Row;
    HistLumaFloatRowFn lumaFloatRow;
    HistLutMaxRowFn lutMaxRow;         /* may be null: scalar only */
} HistKernels;

/* Kernels for the best level the CPU supports. */
const HistKernels *HistSelectKernels(void);

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
/* Test access: the detected level (0 = scalar, 1 = SSE2, 2 = AVX2) and the
   per-level tables, so a host can verify levels its CPU does not select. */
int HistCpuLevel(void);
const HistKernels *HistKernelsSse2(void);
const HistKernels *HistKernelsAvx2(void);
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
int HistToU8RowSse2(const uint16_t *src, uint8_t *dst, int width, int bps);
int HistFloatToU8RowSse2(const float *src, uint8_t *dst, int width, float mul, float add);
int HistScaleU8RowSse2(const uint8_t *src, uint16_t *dst, int width, int bps);
int HistU8AffineRowSse2(const uint8_t *src, float *dst, int width, float mul, float add);
int HistLumaU8RowSse2(const uint8_t *src, uint8_t *dst, int width, int shift,
                      uint32_t maxVal, uint32_t moduloLimit, int sawtooth);
int HistLumaU16RowSse2(const uint16_t *src, uint16_t *dst, int width, int shift,
                       uint32_t maxVal, uint32_t moduloLimit, int sawtooth);
int HistLumaFloatRowSse2(const float *src, uint8_t *dst, int width, float scale,
                         float offset, int shift, int sawtooth);

int HistToU8RowAvx2(const uint16_t *src, uint8_t *dst, int width, int bps);
int HistFloatToU8RowAvx2(const float *src, uint8_t *dst, int width, float mul, float add);
int HistScaleU8RowAvx2(const uint8_t *src, uint16_t *dst, int width, int bps);
int HistU8AffineRowAvx2(const uint8_t *src, float *dst, int width, float mul, float add);
int HistLumaU8RowAvx2(const uint8_t *src, uint8_t *dst, int width, int shift,
                      uint32_t maxVal, uint32_t moduloLimit, int sawtooth);
int HistLumaU16RowAvx2(const uint16_t *src, uint16_t *dst, int width, int shift,
                       uint32_t maxVal, uint32_t moduloLimit, int sawtooth);
int HistLumaFloatRowAvx2(const float *src, uint8_t *dst, int width, float scale,
                         float offset, int shift, int sawtooth);
int HistLutMaxRowAvx2(const uint32_t *counts, const uint8_t *lut, uint8_t *dst,
                      int width, uint8_t bg);
#endif

/* NEON kernels are enabled on GCC/Clang AArch64 only.
   MSVC ARM64 lacks several register-shift intrinsics (vshrq_u16 etc.),
   so it falls back to the scalar path. */
#if (defined(__aarch64__) || HIST_HAVE_NEON) && !defined(_MSC_VER)
#define HIST_HAVE_NEON 1
#else
#define HIST_HAVE_NEON 0
#endif

#if HIST_HAVE_NEON
int HistToU8RowNeon(const uint16_t *src, uint8_t *dst, int width, int bps);
int HistFloatToU8RowNeon(const float *src, uint8_t *dst, int width, float mul, float add);
int HistScaleU8RowNeon(const uint8_t *src, uint16_t *dst, int width, int bps);
int HistU8AffineRowNeon(const uint8_t *src, float *dst, int width, float mul, float add);
int HistLumaU8RowNeon(const uint8_t *src, uint8_t *dst, int width, int shift,
                      uint32_t maxVal, uint32_t moduloLimit, int sawtooth);
int HistLumaU16RowNeon(const uint16_t *src, uint16_t *dst, int width, int shift,
                       uint32_t maxVal, uint32_t moduloLimit, int sawtooth);
int HistLumaFloatRowNeon(const float *src, uint8_t *dst, int width, float scale,
                         float offset, int shift, int sawtooth);
#endif

#endif /* SIMD_H */
