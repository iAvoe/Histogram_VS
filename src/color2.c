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

    int deg15cos[24];
    int deg15sin[24];
    const HistKernels *k;
} Color2Data;


static void drawColor2_u8(uint8_t *gy, int sy, uint8_t *gu, int su, uint8_t *gv, int sv,
                          const int dst_height_y, const int dst_height_u,
                          int subW, int subH, const int deg15cos[24], const int deg15sin[24]) {
    int cw = 256 >> subW;

    for (int y = 0; y < dst_height_y; y++)
        memset(gy + (size_t)y * (size_t)sy, 16, 256);

    for (int y = 0; y < dst_height_u; y++) {
        memset(gu + (size_t)y * (size_t)su, 128, (size_t)cw);
        memset(gv + (size_t)y * (size_t)sv, 128, (size_t)cw);
    }

    /* Gray square border */
    memset(gy + 16 * (size_t)sy + 16, 128, 225);
    memset(gy + 240 * (size_t)sy + 16, 128, 225);
    for (int y = 17; y < 240; y++) {
        gy[(size_t)y * (size_t)sy + 16] = 128;
        gy[(size_t)y * (size_t)sy + 240] = 128;
    }

    int Yrange[8] = { -1, 26, 104, 127, 191, 197, 248, 256 };
    int LC[21] = { 145,54,34, 145,54,34, 210,16,146, 210,16,146, 81,90,240, 81,90,240, 81,90,240 };
    int RC[21] = { 170,166,16, 41,240,110, 41,240,110, 41,240,110, 41,240,110, 106,202,222, 81,90,240 };

    float innerF = 124.9f;
    float thicknessF = 1.5f;
    float oneOverThicknessF = 1.0f / thicknessF;
    float outerF = innerF + thicknessF * 2.0f;
    float centerF = innerF + thicknessF;
    int innerSq = (int)(innerF * innerF);
    int outerSq = (int)(outerF * outerF);
    int activeY = 0;
    int xRounder = (1 << subW) / 2;
    int yRounder = (1 << subH) / 2;

    for (int y = -127; y < 128; y++) {
        if (y + 127 > Yrange[activeY + 1])
            activeY++;
        for (int x = -127; x <= 0; x++) {
            int distSq = x * x + y * y;
            if (distSq <= outerSq && distSq >= innerSq) {
                int interp = (int)(256.0f - (255.9f * (oneOverThicknessF * fabsf(sqrtf((float)distSq) - centerF))));
                int xP = 127 + x;
                int yP = 127 + y;

                gy[xP + (size_t)yP * (size_t)sy] = (uint8_t)((interp * LC[3 * activeY]) >> 8);
                gy[255 - xP + (size_t)yP * (size_t)sy] = (uint8_t)((interp * RC[3 * activeY]) >> 8);

                xP = (xP + xRounder) >> subW;
                yP = (yP + yRounder) >> subH;

                interp = MIN(256, interp);
                int invInt = 256 - interp;

                gu[xP + (size_t)yP * (size_t)su] = (uint8_t)((gu[xP + (size_t)yP * (size_t)su] * invInt + interp * LC[3 * activeY + 1]) >> 8);
                gv[xP + (size_t)yP * (size_t)sv] = (uint8_t)((gv[xP + (size_t)yP * (size_t)sv] * invInt + interp * LC[3 * activeY + 2]) >> 8);

                xP = (255 >> subW) - xP;
                gu[xP + (size_t)yP * (size_t)su] = (uint8_t)((gu[xP + (size_t)yP * (size_t)su] * invInt + interp * RC[3 * activeY + 1]) >> 8);
                gv[xP + (size_t)yP * (size_t)sv] = (uint8_t)((gv[xP + (size_t)yP * (size_t)sv] * invInt + interp * RC[3 * activeY + 2]) >> 8);
            }
        }
    }

    for (int i = 0; i < 24; i++) {
        gy[deg15cos[i] + (size_t)deg15sin[i] * (size_t)sy] = 235;
    }
}


static const VSFrame *VS_CC color2GetFrame(int n, int activationReason, void *instanceData, void **frameData, VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi) {
    Color2Data *d = (Color2Data *)instanceData;

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
    } else if (activationReason == arAllFramesReady) {
        const VSFrame *src = vsapi->getFrameFilter(n, d->node, frameCtx);
        const VSVideoFormat *fi = &d->vi.format;
        int bps = fi->bitsPerSample;
        int subW = fi->subSamplingW;
        int subH = fi->subSamplingH;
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

        int cw = 256 >> subW;
        uint8_t *gy = NULL, *gu = NULL, *gv = NULL;
        int sy = dst_stride[Y], su = dst_stride[U], sv = dst_stride[V];
        int using_scratch = (bps > 8);

        if (using_scratch) {
            sy = 256;
            su = cw;
            sv = cw;
            gy = (uint8_t *)malloc((size_t)sy * (size_t)dst_height[Y]);
            gu = (uint8_t *)malloc((size_t)su * (size_t)dst_height[U]);
            gv = (uint8_t *)malloc((size_t)sv * (size_t)dst_height[V]);
            if (!gy || !gu || !gv) {
                free(gy);
                free(gu);
                free(gv);
                vsapi->setFilterError("Color2: out of memory", frameCtx);
                vsapi->freeFrame(dst);
                vsapi->freeFrame(src);
                return NULL;
            }
        } else {
            gy = dstp[Y] + src_width[Y];
            gu = dstp[U] + src_width[U];
            gv = dstp[V] + src_width[V];
        }

        drawColor2_u8(gy, sy, gu, su, gv, sv, dst_height[Y], dst_height[U], subW, subH, d->deg15cos, d->deg15sin);

        if (d->use_log) {
            /* vs-view inspired logarithmic density chroma wheel mode */
            uint32_t *counts = (uint32_t *)calloc(256 * 256, sizeof(uint32_t));
            if (!counts) {
                if (using_scratch) { free(gy); free(gu); free(gv); }
                vsapi->setFilterError("Color2: out of memory", frameCtx);
                vsapi->freeFrame(dst);
                vsapi->freeFrame(src);
                return NULL;
            }
            uint32_t max_count = 0;
            uint8_t *binU = NULL, *binV = NULL;
            if (bps > 8) {
                /* Vectorized 16-to-8-bit folding of both chroma rows, then the
                   scattered pair increments stay scalar. */
                binU = (uint8_t *)malloc((size_t)(src_width[U] > 0 ? src_width[U] : 1));
                binV = (uint8_t *)malloc((size_t)(src_width[U] > 0 ? src_width[U] : 1));
                if (!binU || !binV) {
                    free(binU);
                    free(binV);
                    free(counts);
                    vsapi->setFilterError("Color2: out of memory", frameCtx);
                    if (using_scratch) { free(gy); free(gu); free(gv); }
                    vsapi->freeFrame(dst);
                    vsapi->freeFrame(src);
                    return NULL;
                }
            }
            if (bps == 8) {
                for (int y = 0; y < src_height[U]; y++) {
                    for (int x = 0; x < src_width[U]; x++) {
                        int u8 = srcp[U][x + (size_t)y * (size_t)src_stride[U]];
                        int v8 = srcp[V][x + (size_t)y * (size_t)src_stride[V]];
                        uint32_t c = ++counts[(size_t)v8 * 256 + u8];
                        if (c > max_count)
                            max_count = c;
                    }
                }
            } else {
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
                        uint32_t c = ++counts[(size_t)binV[x] * 256 + binU[x]];
                        if (c > max_count)
                            max_count = c;
                    }
                }
            }
            free(binU);
            free(binV);
            if (max_count > 0) {
                float inv_log_max = 1.0f / log1pf((float)max_count);
                for (int v8 = 0; v8 < 256; v8++) {
                    for (int u8 = 0; u8 < 256; u8++) {
                        uint32_t cnt = counts[(size_t)v8 * 256 + u8];
                        if (cnt > 0) {
                            float density = log1pf((float)cnt) * inv_log_max;
                            int y8 = CLAMP((int)lrintf(16.0f + 219.0f * density), 16, 235);
                            gy[u8 + (size_t)v8 * (size_t)sy] = (uint8_t)y8;
                            gu[(u8 >> subW) + (size_t)(v8 >> subH) * (size_t)su] = (uint8_t)u8;
                            gv[(u8 >> subW) + (size_t)(v8 >> subH) * (size_t)sv] = (uint8_t)v8;
                        }
                    }
                }
            }
            free(counts);
        } else {
            /* Legacy Color2 pixel-color vectorscope plot */
            for (int y = 0; y < src_height[U]; y++) {
                for (int x = 0; x < src_width[U]; x++) {
                    int y8, u8, v8;
                    if (bps == 8) {
                        u8 = srcp[U][x + (size_t)y * (size_t)src_stride[U]];
                        v8 = srcp[V][x + (size_t)y * (size_t)src_stride[V]];
                        y8 = srcp[Y][(x << subW) + ((size_t)y << subH) * (size_t)src_stride[Y]];
                    } else {
                        u8 = shift_to_u8(((const uint16_t *)(srcp[U] + (size_t)y * (size_t)src_stride[U]))[x], bps);
                        v8 = shift_to_u8(((const uint16_t *)(srcp[V] + (size_t)y * (size_t)src_stride[V]))[x], bps);
                        y8 = shift_to_u8(((const uint16_t *)(srcp[Y] + ((size_t)y << subH) * (size_t)src_stride[Y]))[x << subW], bps);
                    }
                    gy[u8 + (size_t)v8 * (size_t)sy] = (uint8_t)y8;
                    gu[(u8 >> subW) + (size_t)(v8 >> subH) * (size_t)su] = (uint8_t)u8;
                    gv[(u8 >> subW) + (size_t)(v8 >> subH) * (size_t)sv] = (uint8_t)v8;
                }
            }
        }

        if (using_scratch) {
            for (int y = 0; y < dst_height[Y]; y++) {
                uint16_t *dy = (uint16_t *)(dstp[Y] + (size_t)y * (size_t)dst_stride[Y]) + src_width[Y];
                const uint8_t *srow = gy + (size_t)y * (size_t)sy;
                for (int x = 0; x < 256; x++)
                    dy[x] = scale_u8_to_bps(srow[x], bps);
            }
            for (int y = 0; y < dst_height[U]; y++) {
                uint16_t *du = (uint16_t *)(dstp[U] + (size_t)y * (size_t)dst_stride[U]) + src_width[U];
                uint16_t *dv = (uint16_t *)(dstp[V] + (size_t)y * (size_t)dst_stride[V]) + src_width[V];
                const uint8_t *surow = gu + (size_t)y * (size_t)su;
                const uint8_t *svrow = gv + (size_t)y * (size_t)sv;
                for (int x = 0; x < cw; x++) {
                    du[x] = scale_u8_to_bps(surow[x], bps);
                    dv[x] = scale_u8_to_bps(svrow[x], bps);
                }
            }
            free(gy);
            free(gu);
            free(gv);
        }

        vsapi->freeFrame(src);
        return dst;
    }

    return NULL;
}


static void VS_CC color2Free(void *instanceData, VSCore *core, const VSAPI *vsapi) {
    Color2Data *d = (Color2Data *)instanceData;
    vsapi->freeNode(d->node);
    free(d);
}


void VS_CC color2Create(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi) {
    Color2Data d;
    Color2Data *data;
    int err;

    for (int i = 0; i < 24; i++) {
        d.deg15cos[i] = (int)(126.0 * cos(i * M_PI / 12.0) + 0.5) + 127;
        d.deg15sin[i] = (int)(-126.0 * sin(i * M_PI / 12.0) + 0.5) + 127;
    }

    d.k = HistSelectKernels();

    d.node = vsapi->mapGetNode(in, "clip", 0, 0);
    d.vi = *vsapi->getVideoInfo(d.node);

    d.use_log = (int)vsapi->mapGetInt(in, "log", 0, &err);
    if (err)
        d.use_log = 0;

    if (!vsh_isConstantVideoFormat(&d.vi)
        || d.vi.format.sampleType != stInteger
        || d.vi.format.bitsPerSample < 8
        || d.vi.format.bitsPerSample > 16
        || d.vi.format.colorFamily != cfYUV) {
        vsapi->mapSetError(out, "Color2: only constant format 8 to 16 bit integer YUV input supported");
        vsapi->freeNode(d.node);
        return;
    }

    if (d.vi.width)
        d.vi.width += 256;
    if (d.vi.height)
        d.vi.height = MAX(256, d.vi.height);

    data = (Color2Data *)malloc(sizeof(d));
    if (!data) {
        vsapi->mapSetError(out, "Color2: out of memory");
        vsapi->freeNode(d.node);
        return;
    }
    *data = d;

    VSFilterDependency deps[] = { {d.node, rpStrictSpatial} };
    vsapi->createVideoFilter(out, "Color2", &d.vi, color2GetFrame, color2Free, fmParallel, deps, 1, data, core);
}
