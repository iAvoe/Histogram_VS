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
    int use_log;
    const HistKernels *k;
} ColorData;


static const VSFrame *VS_CC colorGetFrame(int n, int activationReason, void *instanceData, void **frameData, VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi) {
    ColorData *d = (ColorData *)instanceData;

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
    } else if (activationReason == arAllFramesReady) {
        const VSFrame *src = vsapi->getFrameFilter(n, d->node, frameCtx);
        const VSVideoFormat *fi = &d->vi.format;
        int bps = fi->bitsPerSample;
        int height = MAX(256, vsapi->getFrameHeight(src, 0));
        int width = vsapi->getFrameWidth(src, 0) + 256;

        VSFrame *dst = vsapi->newVideoFrame(fi, width, height, src, core);

        const uint8_t *srcp[3];
        int src_stride[3];
        uint8_t *dstp[3];
        int dst_stride[3];
        int src_height[3];
        int src_width[3];
        int dst_height[3];

        for (int plane = 0; plane < fi->numPlanes; plane++) {
            srcp[plane] = vsapi->getReadPtr(src, plane);
            src_stride[plane] = vsapi->getStride(src, plane);
            dstp[plane] = vsapi->getWritePtr(dst, plane);
            dst_stride[plane] = vsapi->getStride(dst, plane);
            src_height[plane] = vsapi->getFrameHeight(src, plane);
            src_width[plane] = vsapi->getFrameWidth(src, plane);
            dst_height[plane] = vsapi->getFrameHeight(dst, plane);

            size_t row_bytes = (size_t)src_width[plane] * (size_t)fi->bytesPerSample;
            copy_plane_bytes(dstp[plane], dst_stride[plane], srcp[plane], src_stride[plane], row_bytes, src_height[plane]);

            if (src_height[plane] < dst_height[plane]) {
                int fill8 = (plane == 0) ? 16 : 128;
                for (int y = src_height[plane]; y < dst_height[plane]; y++) {
                    if (bps == 8) {
                        memset(dstp[plane] + (size_t)y * (size_t)dst_stride[plane], fill8, (size_t)dst_stride[plane]);
                    } else {
                        uint16_t *row16 = (uint16_t *)(dstp[plane] + (size_t)y * (size_t)dst_stride[plane]);
                        uint16_t fill16 = scale_u8_to_bps(fill8, bps);
                        int sw = dst_stride[plane] / (int)fi->bytesPerSample; /* include stride padding */
                        for (int x = 0; x < sw; x++)
                            row16[x] = fill16;
                    }
                }
            }
        }

        uint32_t *histUV = (uint32_t *)calloc(256 * 256, sizeof(uint32_t));
        if (!histUV) {
            vsapi->setFilterError("Color: out of memory", frameCtx);
            vsapi->freeFrame(dst);
            vsapi->freeFrame(src);
            return NULL;
        }

        uint32_t max_count = 0;
        if (bps == 8) {
            for (int y = 0; y < src_height[U]; y++) {
                const uint8_t *up = srcp[U] + (size_t)y * (size_t)src_stride[U];
                const uint8_t *vp = srcp[V] + (size_t)y * (size_t)src_stride[V];
                for (int x = 0; x < src_width[U]; x++) {
                    uint32_t c = ++histUV[(size_t)vp[x] * 256 + up[x]];
                    if (c > max_count)
                        max_count = c;
                }
            }
        } else {
            /* Vectorized 16-to-8-bit folding of both chroma rows, then the
               scattered pair increments stay scalar. */
            uint8_t *binU = (uint8_t *)malloc((size_t)(src_width[U] > 0 ? src_width[U] : 1));
            uint8_t *binV = (uint8_t *)malloc((size_t)(src_width[U] > 0 ? src_width[U] : 1));
            if (!binU || !binV) {
                free(binU);
                free(binV);
                free(histUV);
                vsapi->setFilterError("Color: out of memory", frameCtx);
                vsapi->freeFrame(dst);
                vsapi->freeFrame(src);
                return NULL;
            }
            for (int y = 0; y < src_height[U]; y++) {
                const uint16_t *up = (const uint16_t *)(srcp[U] + (size_t)y * (size_t)src_stride[U]);
                const uint16_t *vp = (const uint16_t *)(srcp[V] + (size_t)y * (size_t)src_stride[V]);
                int done = 0;
                if (d->k->toU8Row)
                    done = d->k->toU8Row(up, binU, src_width[U], bps);
                HistToU8RowScalar(up + done, binU + done, src_width[U] - done, bps);
                done = 0;
                if (d->k->toU8Row)
                    done = d->k->toU8Row(vp, binV, src_width[U], bps);
                HistToU8RowScalar(vp + done, binV + done, src_width[U] - done, bps);
                for (int x = 0; x < src_width[U]; x++) {
                    uint32_t c = ++histUV[(size_t)binV[x] * 256 + binU[x]];
                    if (c > max_count)
                        max_count = c;
                }
            }
            free(binU);
            free(binV);
        }

        float log_scale = (d->use_log && max_count > 0) ? (219.0f / log1pf((float)max_count)) : 0.0f;

        /* Draw the luma plane */
        for (int y = 0; y < 256; y++) {
            for (int x = 0; x < 256; x++) {
                uint32_t cnt = histUV[(size_t)y * 256 + x];
                int disp_val;
                if (d->use_log) {
                    /* vs-view logarithmic density scaling mapped into [16, 235] */
                    disp_val = (cnt > 0) ? (int)lrintf(log1pf((float)cnt) * log_scale) : 0;
                } else {
                    disp_val = (int)cnt;
                }
                if ((y < 16 || y > 240 || x < 16 || x > 240) && cnt > 0)
                    disp_val -= 16;
                int y8 = CLAMP(16 + disp_val, 0, 235);
                if (bps == 8) {
                    dstp[Y][src_width[Y] + (size_t)y * (size_t)dst_stride[Y] + x] = (uint8_t)y8;
                } else {
                    uint16_t *drow = (uint16_t *)(dstp[Y] + (size_t)y * (size_t)dst_stride[Y]);
                    drow[src_width[Y] + x] = scale_u8_to_bps(y8, bps);
                }
            }
        }

        free(histUV);

        int subW = fi->subSamplingW;
        int subH = fi->subSamplingH;
        int cw = 256 >> subW;
        int ch = 256 >> subH;

        /* Draw the chroma wheel background */
        for (int y = 0; y < ch; y++) {
            if (bps == 8) {
                for (int x = 0; x < cw; x++) {
                    dstp[U][src_width[U] + (size_t)y * (size_t)dst_stride[U] + x] = (uint8_t)(x << subW);
                    dstp[V][src_width[V] + (size_t)y * (size_t)dst_stride[V] + x] = (uint8_t)(y << subH);
                }
            } else {
                uint16_t *urow = (uint16_t *)(dstp[U] + (size_t)y * (size_t)dst_stride[U]);
                uint16_t *vrow = (uint16_t *)(dstp[V] + (size_t)y * (size_t)dst_stride[V]);
                for (int x = 0; x < cw; x++) {
                    urow[src_width[U] + x] = scale_u8_to_bps(x << subW, bps);
                    vrow[src_width[V] + x] = scale_u8_to_bps(y << subH, bps);
                }
            }
        }

        /* Clear area under the histogram */
        for (int y = 256; y < dst_height[Y]; y++) {
            if (bps == 8) {
                memset(dstp[Y] + src_width[Y] + (size_t)y * (size_t)dst_stride[Y], 16, 256);
            } else {
                uint16_t *drow = (uint16_t *)(dstp[Y] + (size_t)y * (size_t)dst_stride[Y]) + src_width[Y];
                uint16_t fill16 = scale_u8_to_bps(16, bps);
                for (int x = 0; x < 256; x++)
                    drow[x] = fill16;
            }
        }

        for (int y = ch; y < dst_height[U]; y++) {
            if (bps == 8) {
                memset(dstp[U] + src_width[U] + (size_t)y * (size_t)dst_stride[U], 128, (size_t)cw);
                memset(dstp[V] + src_width[V] + (size_t)y * (size_t)dst_stride[V], 128, (size_t)cw);
            } else {
                uint16_t *urow = (uint16_t *)(dstp[U] + (size_t)y * (size_t)dst_stride[U]) + src_width[U];
                uint16_t *vrow = (uint16_t *)(dstp[V] + (size_t)y * (size_t)dst_stride[V]) + src_width[V];
                uint16_t fill16 = scale_u8_to_bps(128, bps);
                for (int x = 0; x < cw; x++) {
                    urow[x] = fill16;
                    vrow[x] = fill16;
                }
            }
        }

        vsapi->freeFrame(src);
        return dst;
    }

    return NULL;
}


static void VS_CC colorFree(void *instanceData, VSCore *core, const VSAPI *vsapi) {
    ColorData *d = (ColorData *)instanceData;
    vsapi->freeNode(d->node);
    free(d);
}


void VS_CC colorCreate(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi) {
    ColorData d;
    ColorData *data;
    int err;

    d.node = vsapi->mapGetNode(in, "clip", 0, 0);
    d.vi = *vsapi->getVideoInfo(d.node);

    d.use_log = (int)vsapi->mapGetInt(in, "log", 0, &err);
    if (err)
        d.use_log = 0;

    d.k = HistSelectKernels();

    if (!vsh_isConstantVideoFormat(&d.vi)
        || d.vi.format.sampleType != stInteger
        || d.vi.format.bitsPerSample < 8
        || d.vi.format.bitsPerSample > 16
        || d.vi.format.colorFamily != cfYUV) {
        vsapi->mapSetError(out, "Color: only constant format 8 to 16 bit integer YUV input supported");
        vsapi->freeNode(d.node);
        return;
    }

    if (d.vi.width)
        d.vi.width += 256;
    if (d.vi.height)
        d.vi.height = MAX(256, d.vi.height);

    data = (ColorData *)malloc(sizeof(d));
    if (!data) {
        vsapi->mapSetError(out, "Color: out of memory");
        vsapi->freeNode(d.node);
        return;
    }
    *data = d;

    VSFilterDependency deps[] = { {d.node, rpStrictSpatial} };
    vsapi->createVideoFilter(out, "Color", &d.vi, colorGetFrame, colorFree, fmParallel, deps, 1, data, core);
}
