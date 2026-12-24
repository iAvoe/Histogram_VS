#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <VapourSynth4.h>
#include "VSHelper4.h"

#include "common.h"
#include "simd.h"

typedef struct {
    VSNode *node;
    VSVideoInfo vi;
    uint32_t maxVal;
    uint32_t moduloLimit;
    int shift;
    int sawtooth;
    int input_float;
    int input_bps;
    const HistKernels *k;
} LumaData;


static const VSFrame *VS_CC lumaGetFrame(int n, int activationReason, void *instanceData, void **frameData, VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi) {
    LumaData *d = (LumaData *)instanceData;

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
    } else if (activationReason == arAllFramesReady) {
        const VSFrame *src = vsapi->getFrameFilter(n, d->node, frameCtx);
        const VSVideoFormat *fi = &d->vi.format;
        const int src_height = vsapi->getFrameHeight(src, 0);
        const int src_width = vsapi->getFrameWidth(src, 0);

        VSFrame *dst = vsapi->newVideoFrame(fi, src_width, src_height, src, core);

        int src_stride = vsapi->getStride(src, 0);
        int dst_stride = vsapi->getStride(dst, 0);

        if (d->input_float) {
            /* Directly ported from vsview-histogram/src/rust/luma.rs float path */
            const VSMap *props = vsapi->getFramePropertiesRO(src);
            int is_limited = get_color_range(vsapi, props, 0);

            float scale = is_limited ? (56064.0f / 65535.0f) : 1.0f;
            float offset = is_limited ? (4096.0f / 65535.0f) : 0.0f;

            const float *srcp = (const float *)vsapi->getReadPtr(src, 0);
            uint8_t *dstp = vsapi->getWritePtr(dst, 0);
            src_stride /= (int)sizeof(float);

            for (int y = 0; y < src_height; y++) {
                const float *srow = srcp + (size_t)y * (size_t)src_stride;
                uint8_t *drow = dstp + (size_t)y * (size_t)dst_stride;
                int done = 0;
                if (d->k->lumaFloatRow)
                    done = d->k->lumaFloatRow(srow, drow, src_width, scale, offset, d->shift, d->sawtooth);
                HistLumaFloatRowScalar(srow + done, drow + done, src_width - done, scale, offset, d->shift, d->sawtooth);
            }
        } else if (d->input_bps > 8) {
            const uint16_t *srcp = (const uint16_t *)vsapi->getReadPtr(src, 0);
            uint16_t *dstp = (uint16_t *)vsapi->getWritePtr(dst, 0);
            src_stride /= 2;
            dst_stride /= 2;

            for (int y = 0; y < src_height; y++) {
                const uint16_t *srow = srcp + (size_t)y * (size_t)src_stride;
                uint16_t *drow = dstp + (size_t)y * (size_t)dst_stride;
                int done = 0;
                if (d->k->lumaU16Row)
                    done = d->k->lumaU16Row(srow, drow, src_width, d->shift, d->maxVal, d->moduloLimit, d->sawtooth);
                HistLumaU16RowScalar(srow + done, drow + done, src_width - done, d->shift, d->maxVal, d->moduloLimit, d->sawtooth);
            }
        } else {
            const uint8_t *srcp = vsapi->getReadPtr(src, 0);
            uint8_t *dstp = vsapi->getWritePtr(dst, 0);

            for (int y = 0; y < src_height; y++) {
                const uint8_t *srow = srcp + (size_t)y * (size_t)src_stride;
                uint8_t *drow = dstp + (size_t)y * (size_t)dst_stride;
                int done = 0;
                if (d->k->lumaU8Row)
                    done = d->k->lumaU8Row(srow, drow, src_width, d->shift, d->maxVal, d->moduloLimit, d->sawtooth);
                HistLumaU8RowScalar(srow + done, drow + done, src_width - done, d->shift, d->maxVal, d->moduloLimit, d->sawtooth);
            }
        }

        vsapi->freeFrame(src);
        return dst;
    }

    return NULL;
}


static void VS_CC lumaFree(void *instanceData, VSCore *core, const VSAPI *vsapi) {
    LumaData *d = (LumaData *)instanceData;
    vsapi->freeNode(d->node);
    free(d);
}


void VS_CC lumaCreate(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi) {
    LumaData d;
    LumaData *data;
    int err;

    d.node = vsapi->mapGetNode(in, "clip", 0, 0);
    d.vi = *vsapi->getVideoInfo(d.node);

    d.shift = (int)vsapi->mapGetInt(in, "shift", 0, &err);
    if (err)
        d.shift = 4; /* matches legacy (srcp[x] << 4) */
    if (d.shift < 0 || d.shift > 8) {
        vsapi->mapSetError(out, "Luma: shift must be between 0 and 8");
        vsapi->freeNode(d.node);
        return;
    }

    d.sawtooth = (int)vsapi->mapGetInt(in, "sawtooth", 0, &err);
    if (err)
        d.sawtooth = 0;

    int is_int = (d.vi.format.sampleType == stInteger && d.vi.format.bitsPerSample >= 8 && d.vi.format.bitsPerSample <= 16);
    int is_flt = (d.vi.format.sampleType == stFloat && d.vi.format.bitsPerSample == 32);

    if (!vsh_isConstantVideoFormat(&d.vi) || (!is_int && !is_flt)
        || (d.vi.format.colorFamily != cfYUV && d.vi.format.colorFamily != cfGray)) {
        vsapi->mapSetError(out, "Luma: only constant format 8 to 16 bit integer or 32 bit float YUV/Gray input supported");
        vsapi->freeNode(d.node);
        return;
    }

    d.input_float = is_flt;
    d.input_bps = d.vi.format.bitsPerSample;
    d.k = HistSelectKernels();

    if (is_flt) {
        vsapi->queryVideoFormat(&d.vi.format, cfGray, stInteger, 8, 0, 0, core);
        d.maxVal = 65535u;
        d.moduloLimit = 65536u;
    } else {
        vsapi->queryVideoFormat(&d.vi.format, cfGray, stInteger, d.input_bps, 0, 0, core);
        d.maxVal = (1u << d.input_bps) - 1u;
        d.moduloLimit = d.maxVal + 1u;
    }

    data = (LumaData *)malloc(sizeof(d));
    if (!data) {
        vsapi->mapSetError(out, "Luma: out of memory");
        vsapi->freeNode(d.node);
        return;
    }
    *data = d;

    VSFilterDependency deps[] = { {d.node, rpStrictSpatial} };
    vsapi->createVideoFilter(out, "Luma", &d.vi, lumaGetFrame, lumaFree, fmParallel, deps, 1, data, core);
}
