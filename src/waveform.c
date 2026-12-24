#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <VapourSynth4.h>
#include "VSHelper4.h"

#include "common.h"
#include "simd.h"

#define WAVEFORM_H 256

typedef struct {
    VSNode *node;
    VSVideoInfo vi;
    float gain;
    int dynamic_gain;
    int show_zones;
    int input_float;
    int input_bps;
    int is_yuv;
    const HistKernels *k;
} WaveformData;


static const VSFrame *VS_CC waveformGetFrame(int n, int activationReason, void *instanceData, void **frameData, VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi) {
    WaveformData *d = (WaveformData *)instanceData;

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
    } else if (activationReason == arAllFramesReady) {
        const VSFrame *src = vsapi->getFrameFilter(n, d->node, frameCtx);
        const VSVideoFormat *fi = &d->vi.format;
        int w = vsapi->getFrameWidth(src, 0);
        int h = vsapi->getFrameHeight(src, 0);

        VSFrame *dst = vsapi->newVideoFrame(fi, w, WAVEFORM_H, src, core);

        const uint8_t *srcp = vsapi->getReadPtr(src, 0);
        int src_stride = vsapi->getStride(src, 0);
        uint8_t *dstp = vsapi->getWritePtr(dst, 0);
        int dst_stride = vsapi->getStride(dst, 0);

        const VSMap *props = vsapi->getFramePropertiesRO(src);
        int is_limited = get_color_range(vsapi, props, d->is_yuv);

        /* Row-major accumulation grid [256 * w]: sequential access both while counting and when flipping */
        uint32_t *grid = (uint32_t *)calloc((size_t)WAVEFORM_H * w, sizeof(uint32_t));
        if (!grid) {
            vsapi->setFilterError("Waveform: out of memory", frameCtx);
            vsapi->freeFrame(dst);
            vsapi->freeFrame(src);
            return NULL;
        }

        /* Vectorized binning scratch: convert one row to 8-bit bins, then the
           scattered grid increments stay scalar. */
        uint8_t *bins = (uint8_t *)malloc((size_t)(w > 0 ? w : 1));
        if (!bins) {
            free(grid);
            vsapi->setFilterError("Waveform: out of memory", frameCtx);
            vsapi->freeFrame(dst);
            vsapi->freeFrame(src);
            return NULL;
        }

        uint32_t max_count = 0;
        if (d->input_float) {
            int sstride_f = src_stride / (int)sizeof(float);
            float mul = is_limited ? 219.0f : 255.0f;
            float add = is_limited ? 16.0f : 0.0f;
            for (int y = 0; y < h; y++) {
                const float *row = (const float *)srcp + (size_t)y * (size_t)sstride_f;
                int done = 0;
                if (d->k->floatToU8Row)
                    done = d->k->floatToU8Row(row, bins, w, mul, add);
                HistFloatToU8RowScalar(row + done, bins + done, w - done, mul, add);
                for (int x = 0; x < w; x++) {
                    uint32_t c = ++grid[(size_t)bins[x] * w + x];
                    if (c > max_count)
                        max_count = c;
                }
            }
        } else if (d->input_bps > 8) {
            int sstride_16 = src_stride / 2;
            for (int y = 0; y < h; y++) {
                const uint16_t *row = (const uint16_t *)srcp + (size_t)y * (size_t)sstride_16;
                int done = 0;
                if (d->k->toU8Row)
                    done = d->k->toU8Row(row, bins, w, d->input_bps);
                HistToU8RowScalar(row + done, bins + done, w - done, d->input_bps);
                for (int x = 0; x < w; x++) {
                    uint32_t c = ++grid[(size_t)bins[x] * w + x];
                    if (c > max_count)
                        max_count = c;
                }
            }
        } else {
            for (int y = 0; y < h; y++) {
                const uint8_t *row = srcp + (size_t)y * (size_t)src_stride;
                for (int x = 0; x < w; x++) {
                    uint32_t c = ++grid[(size_t)row[x] * w + x];
                    if (c > max_count)
                        max_count = c;
                }
            }
        }

        /* Precompute logarithmic response LUT: lut[c] = clamp(round(ln1p(c) * scale * gain), 0, 255) */
        uint8_t *lut = NULL;
        if (max_count > 0 && d->gain > 0.0f) {
            float scale = (d->dynamic_gain)
                ? (255.0f / log1pf((float)max_count))
                : (255.0f / log1pf((float)MAX(h, 1)));
            float mult = scale * d->gain;

            /* Three spare zero entries keep the AVX2 gather inside the table. */
            lut = (uint8_t *)malloc((size_t)max_count + 4);
            if (!lut) {
                free(bins);
                free(grid);
                vsapi->setFilterError("Waveform: out of memory", frameCtx);
                vsapi->freeFrame(dst);
                vsapi->freeFrame(src);
                return NULL;
            }
            lut[0] = 0;
            for (uint32_t c = 1; c <= max_count; c++) {
                lut[c] = (uint8_t)CLAMP((int)lrintf(log1pf((float)c) * mult), 0, 255);
            }
            lut[max_count + 1] = lut[max_count + 2] = lut[max_count + 3] = 0;
        }

        /* Flip vertically: bin 255 at top (row 0), bin 0 at bottom (row 255) */
        for (int dst_y = 0; dst_y < WAVEFORM_H; dst_y++) {
            int bin_idx = (WAVEFORM_H - 1) - dst_y;
            uint8_t *drow = dstp + (size_t)dst_y * (size_t)dst_stride;
            const uint32_t *grow = grid + (size_t)bin_idx * w;
            uint8_t bg = 0;
            if (d->show_zones && (bin_idx < 16 || bin_idx > 235))
                bg = 24;

            if (lut && d->k->lutMaxRow) {
                /* lut[0] = 0, so count == 0 samples reduce to bg exactly like
                   the scalar branch below. */
                int done = d->k->lutMaxRow(grow, lut, drow, w, bg);
                HistLutMaxRowScalar(grow + done, lut, drow + done, w - done, bg);
            } else {
                for (int x = 0; x < w; x++) {
                    uint32_t count = grow[x];
                    if (count > 0 && lut) {
                        uint8_t val = lut[count];
                        drow[x] = (val > bg) ? val : bg;
                    } else {
                        drow[x] = bg;
                    }
                }
            }
        }

        /* Subtle 16 and 235 reference lines when zones enabled */
        if (d->show_zones) {
            int line_top = (WAVEFORM_H - 1) - 235;
            int line_bot = (WAVEFORM_H - 1) - 16;
            uint8_t *rtop = dstp + (size_t)line_top * (size_t)dst_stride;
            uint8_t *rbot = dstp + (size_t)line_bot * (size_t)dst_stride;
            for (int x = 0; x < w; x += 2) {
                if (rtop[x] < 96) rtop[x] = 96;
                if (rbot[x] < 96) rbot[x] = 96;
            }
        }

        free(lut);
        free(bins);
        free(grid);
        vsapi->freeFrame(src);
        return dst;
    }

    return NULL;
}


static void VS_CC waveformFree(void *instanceData, VSCore *core, const VSAPI *vsapi) {
    WaveformData *d = (WaveformData *)instanceData;
    vsapi->freeNode(d->node);
    free(d);
}


void VS_CC waveformCreate(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi) {
    WaveformData d;
    WaveformData *data;
    int err;

    d.node = vsapi->mapGetNode(in, "clip", 0, 0);
    d.vi = *vsapi->getVideoInfo(d.node);

    d.gain = (float)vsapi->mapGetFloat(in, "gain", 0, &err);
    if (err)
        d.gain = 1.0f;
    if (!(d.gain >= 0.0f)) { /* rejects NaN as well */
        vsapi->mapSetError(out, "Waveform: gain must be >= 0");
        vsapi->freeNode(d.node);
        return;
    }

    d.dynamic_gain = (int)vsapi->mapGetInt(in, "dynamic", 0, &err);
    if (err)
        d.dynamic_gain = 1;

    d.show_zones = (int)vsapi->mapGetInt(in, "zones", 0, &err);
    if (err)
        d.show_zones = 1;

    int is_int = (d.vi.format.sampleType == stInteger && d.vi.format.bitsPerSample >= 8 && d.vi.format.bitsPerSample <= 16);
    int is_flt = (d.vi.format.sampleType == stFloat && d.vi.format.bitsPerSample == 32);

    if (!vsh_isConstantVideoFormat(&d.vi) || (!is_int && !is_flt)) {
        vsapi->mapSetError(out, "Waveform: only constant format 8 to 16 bit integer or 32 bit float input supported");
        vsapi->freeNode(d.node);
        return;
    }

    d.input_float = is_flt;
    d.input_bps = d.vi.format.bitsPerSample;
    d.is_yuv = (d.vi.format.colorFamily == cfYUV);
    d.k = HistSelectKernels();

    vsapi->queryVideoFormat(&d.vi.format, cfGray, stInteger, 8, 0, 0, core);
    if (d.vi.height)
        d.vi.height = WAVEFORM_H;

    data = (WaveformData *)malloc(sizeof(d));
    if (!data) {
        vsapi->mapSetError(out, "Waveform: out of memory");
        vsapi->freeNode(d.node);
        return;
    }
    *data = d;

    VSFilterDependency deps[] = { {d.node, rpStrictSpatial} };
    vsapi->createVideoFilter(out, "Waveform", &d.vi, waveformGetFrame, waveformFree, fmParallel, deps, 1, data, core);
}
