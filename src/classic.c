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

    int E167;
    uint8_t exptab[256];
    const HistKernels *k;
} ClassicData;


static const VSFrame *VS_CC classicGetFrame(int n, int activationReason, void *instanceData, void **frameData, VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi) {
    ClassicData *d = (ClassicData *)instanceData;

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
    } else if (activationReason == arAllFramesReady) {
        const VSFrame *src = vsapi->getFrameFilter(n, d->node, frameCtx);

        const VSVideoFormat *fi = &d->vi.format;
        int height = vsapi->getFrameHeight(src, 0);
        int width = vsapi->getFrameWidth(src, 0) + 256;

        VSFrame *dst = vsapi->newVideoFrame(fi, width, height, src, core);

        for (int plane = 0; plane < fi->numPlanes; plane++) {
            const uint8_t *srcp = vsapi->getReadPtr(src, plane);
            int src_stride = vsapi->getStride(src, plane);
            uint8_t *dstp = vsapi->getWritePtr(dst, plane);
            int dst_stride = vsapi->getStride(dst, plane);
            int h = vsapi->getFrameHeight(src, plane);
            int w = vsapi->getFrameWidth(src, plane);
            int bps = fi->bitsPerSample;
            size_t row_bytes = (size_t)w * (size_t)fi->bytesPerSample;

            copy_plane_bytes(dstp, dst_stride, srcp, src_stride, row_bytes, h);

            if (bps == 8) {
                if (plane == 0) {
                    for (int y = 0; y < h; y++) {
                        int hist[256] = { 0 };
                        for (int x = 0; x < w; x++) {
                            hist[dstp[x]] += 1;
                        }
                        for (int x = 0; x < 256; x++) {
                            if (x < 16 || x == 124 || x > 235) {
                                dstp[x + w] = d->exptab[MIN(d->E167, hist[x])] + 68;
                            } else {
                                dstp[x + w] = d->exptab[MIN(255, hist[x])];
                            }
                        }
                        dstp += dst_stride;
                    }
                } else {
                    const int subs = fi->subSamplingW;
                    const int factor = 1 << subs;

                    for (int y = 0; y < h; y++) {
                        for (int x = 0; x < 256; x += factor) {
                            if (x < 16 || x > 235) {
                                dstp[(x >> subs) + w] = (plane == 1) ? 200 : 128;
                            } else if (x == 124) {
                                dstp[(x >> subs) + w] = (plane == 1) ? 160 : 16;
                            } else {
                                dstp[(x >> subs) + w] = 128;
                            }
                        }
                        dstp += dst_stride;
                    }
                }
            } else {
                uint16_t *dstp16 = (uint16_t *)dstp;
                if (plane == 0) {
                    /* Vectorized 16-to-8-bit folding, then scalar counting. */
                    uint8_t *bins = (uint8_t *)malloc((size_t)(w > 0 ? w : 1));
                    if (!bins) {
                        vsapi->setFilterError("Classic: out of memory", frameCtx);
                        vsapi->freeFrame(dst);
                        vsapi->freeFrame(src);
                        return NULL;
                    }
                    for (int y = 0; y < h; y++) {
                        int hist[256] = { 0 };
                        int done = 0;
                        if (d->k->toU8Row)
                            done = d->k->toU8Row(dstp16, bins, w, bps);
                        HistToU8RowScalar(dstp16 + done, bins + done, w - done, bps);
                        for (int x = 0; x < w; x++) {
                            hist[bins[x]] += 1;
                        }
                        for (int x = 0; x < 256; x++) {
                            if (x < 16 || x == 124 || x > 235) {
                                dstp16[x + w] = scale_u8_to_bps(d->exptab[MIN(d->E167, hist[x])] + 68, bps);
                            } else {
                                dstp16[x + w] = scale_u8_to_bps(d->exptab[MIN(255, hist[x])], bps);
                            }
                        }
                        dstp16 += dst_stride / 2;
                    }
                    free(bins);
                } else {
                    const int subs = fi->subSamplingW;
                    const int factor = 1 << subs;

                    for (int y = 0; y < h; y++) {
                        for (int x = 0; x < 256; x += factor) {
                            int cval;
                            if (x < 16 || x > 235) {
                                cval = (plane == 1) ? 200 : 128;
                            } else if (x == 124) {
                                cval = (plane == 1) ? 160 : 16;
                            } else {
                                cval = 128;
                            }
                            dstp16[(x >> subs) + w] = scale_u8_to_bps(cval, bps);
                        }
                        dstp16 += dst_stride / 2;
                    }
                }
            }
        }

        vsapi->freeFrame(src);
        return dst;
    }

    return NULL;
}


static void VS_CC classicFree(void *instanceData, VSCore *core, const VSAPI *vsapi) {
    ClassicData *d = (ClassicData *)instanceData;
    vsapi->freeNode(d->node);
    free(d);
}


void VS_CC classicCreate(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi) {
    ClassicData d;
    ClassicData *data;

    const double K = log(0.5 / 219.0) / 255.0;

    d.exptab[0] = 16;
    d.E167 = 0;
    for (int i = 1; i < 255; i++) {
        d.exptab[i] = (uint8_t)(16.5 + 219.0 * (1.0 - exp(i * K)));
        if (d.exptab[i] <= 235 - 68)
            d.E167 = i;
    }
    d.exptab[255] = 235;

    d.k = HistSelectKernels();

    d.node = vsapi->mapGetNode(in, "clip", 0, 0);
    d.vi = *vsapi->getVideoInfo(d.node);

    if (!vsh_isConstantVideoFormat(&d.vi)
        || d.vi.format.sampleType != stInteger
        || d.vi.format.bitsPerSample > 16
        || d.vi.format.colorFamily != cfYUV) {
        vsapi->mapSetError(out, "Classic: only constant format 8 to 16 bit integer YUV input supported");
        vsapi->freeNode(d.node);
        return;
    }

    if (d.vi.width)
        d.vi.width += 256;

    data = (ClassicData *)malloc(sizeof(d));
    if (!data) {
        vsapi->mapSetError(out, "Classic: out of memory");
        vsapi->freeNode(d.node);
        return;
    }
    *data = d;

    VSFilterDependency deps[] = { {d.node, rpStrictSpatial} };
    vsapi->createVideoFilter(out, "Classic", &d.vi, classicGetFrame, classicFree, fmParallel, deps, 1, data, core);
}
