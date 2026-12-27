#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "common.h"
#include "simd.h"

typedef struct {
    VSNode *node;
    VSVideoInfo vi;
    double factor;
    int use_log;
    int ticks; /* number of interior grid lines; N lines => N+1 equal divisions; 0 = off */
    int rangebars; /* 0 = off, 1 = draw limited-range distinction bars */
    int scale; /* integer scope magnification (1/2/4/8); scope rendered at 256 then replicated */
    const HistKernels *k;
} LevelsData;


/* Draw interior grid lines: `ticks` lines split the 256px axis into ticks+1 equal
   parts, at x = round(256*k/(ticks+1)) for k=1..ticks. Lines are dashed (2 on /
   2 off) to match the midline rhythm, and drawn over the bars so they stay visible. */
static void draw_ticks(uint8_t *graph, int gstride, int height, int ticks) {
    if (ticks <= 0)
        return;
    int n = ticks + 1;
    for (int y = 0; y < height; y++) {
        if ((y & 3) <= 1) /* dash gap */
            continue;
        uint8_t *row = graph + (size_t)y * (size_t)gstride;
        for (int k = 1; k <= ticks; k++)
            row[(256 * k) / n] = 128;
    }
}


/* Fill a band's out-of-limited-range columns [x0, x1) over rows [y0, y1) with a
   solid YUV distinction color (BT.709 limited-range 8-bit samples). Chroma planes
   are subsampled by (subW, subH); nplanes < 2 skips them (gray input). */
static void fill_rangebar(uint8_t *graph[3], const int gstride[3], int nplanes,
                          int y0, int y1, int x0, int x1,
                          int subW, int subH, int Yv, int Cbv, int Crv) {
    for (int y = y0; y < y1; y++) {
        uint8_t *row = graph[Y] + (size_t)y * (size_t)gstride[Y];
        for (int x = x0; x < x1; x++)
            row[x] = (uint8_t)Yv;
    }
    if (nplanes < 2)
        return;
    int cy0 = y0 >> subH, cy1 = y1 >> subH;
    int cx0 = x0 >> subW, cx1 = x1 >> subW;
    for (int y = cy0; y < cy1; y++) {
        uint8_t *ur = graph[U] + (size_t)y * (size_t)gstride[U];
        uint8_t *vr = graph[V] + (size_t)y * (size_t)gstride[V];
        for (int x = cx0; x < cx1; x++) {
            ur[x] = (uint8_t)Cbv;
            vr[x] = (uint8_t)Crv;
        }
    }
}


static void scale_hist_column(int hist[256], int64_t total_pixels, double factor, int use_log, int out_h[256]) {
    int64_t clampval = (int64_t)((double)total_pixels * factor / 100.0);
    int64_t maxval = 0;

    for (int i = 0; i < 256; i++) {
        int64_t v = hist[i];
        if (v > clampval)
            v = clampval;
        hist[i] = (int)v;
        if (v > maxval)
            maxval = v;
    }

    if (maxval <= 0) {
        memset(out_h, 0, sizeof(int) * 256);
        return;
    }

    if (use_log) {
        /* Matches FFmpeg vf_histogram.c logarithmic scaling: log2(h + 1) / log2(max + 1) */
        double max_log = log2((double)maxval + 1.0);
        for (int i = 0; i < 256; i++) {
            int h = (int)lrint(64.0 * (log2((double)hist[i] + 1.0) / max_log));
            out_h[i] = CLAMP(h, 0, 64);
        }
    } else {
        double scale = 64.0 / (double)maxval;
        for (int i = 0; i < 256; i++) {
            int h = (int)((double)hist[i] * scale);
            out_h[i] = CLAMP(h, 0, 64);
        }
    }
}


static void drawYUV_u8(uint8_t *graph[3], const int gstride[3], const int src_width[3], const int src_height[3], const int dst_height[3], int hist[3][256], double factor, int use_log, int ticks, int rangebars, const VSVideoFormat *fi) {
    int x, y;
    int col_h[256];

    for (y = 0; y < dst_height[Y]; y++) {
        memset(graph[Y] + (size_t)y * (size_t)gstride[Y], 0, 256);
    }

    for (y = 0; y <= 64; y++) {
        for (x = 0; x < 16; x++)
            graph[Y][(size_t)y * (size_t)gstride[Y] + x] = 32;
        for (x = 236; x < 256; x++)
            graph[Y][(size_t)y * (size_t)gstride[Y] + x] = 32;
    }

    for (y = 64 + 16; y <= 128 + 16; y++) {
        for (x = 0; x < 15; x++)
            graph[Y][(size_t)y * (size_t)gstride[Y] + x] = 210 / 2;
        for (; x <= 128; x++)
            graph[Y][(size_t)y * (size_t)gstride[Y] + x] = (uint8_t)(((128 - x) * 15) >> 3);
        for (; x <= 240; x++)
            graph[Y][(size_t)y * (size_t)gstride[Y] + x] = (uint8_t)(((x - 128) * 24001) >> 16);
        for (; x < 256; x++)
            graph[Y][(size_t)y * (size_t)gstride[Y] + x] = 41 / 2;
    }

    for (y = 128 + 32; y <= 128 + 64 + 32; y++) {
        for (x = 0; x < 15; x++)
            graph[Y][(size_t)y * (size_t)gstride[Y] + x] = 170 / 2;
        for (; x <= 128; x++)
            graph[Y][(size_t)y * (size_t)gstride[Y] + x] = (uint8_t)(((128 - x) * 99515) >> 16);
        for (; x <= 240; x++)
            graph[Y][(size_t)y * (size_t)gstride[Y] + x] = (uint8_t)(((x - 128) * 47397) >> 16);
        for (; x < 256; x++)
            graph[Y][(size_t)y * (size_t)gstride[Y] + x] = 81 / 2;
    }

    for (y = 0; y <= 256 - 32; y++) {
        if ((y & 3) > 1)
            graph[Y][(size_t)y * (size_t)gstride[Y] + 128] = 128;
    }

    scale_hist_column(hist[Y], (int64_t)src_width[Y] * (int64_t)src_height[Y], factor, use_log, col_h);
    for (x = 0; x < 256; x++) {
        int h = 64 - col_h[x] + 1;
        for (y = 64 + 1; y > h; y--)
            graph[Y][(size_t)y * (size_t)gstride[Y] + x] = 235;
        graph[Y][(size_t)h * (size_t)gstride[Y] + x] = 16;
    }

    /* Y-band limited-range distinction (luma only; works for gray too). */
    if (rangebars) {
        for (y = 0; y < 65; y++) {
            uint8_t *row = graph[Y] + (size_t)y * (size_t)gstride[Y];
            for (x = 0; x < 16; x++)
                row[x] = 45;
            for (x = 236; x < 256; x++)
                row[x] = 45;
        }
    }

    if (fi->colorFamily == cfGray)
        return;

    int64_t uv_pixels = (int64_t)src_width[U] * (int64_t)src_height[U];

    scale_hist_column(hist[U], uv_pixels, factor, use_log, col_h);
    for (x = 0; x < 256; x++) {
        int h = 128 + 16 - col_h[x] + 1;
        for (y = 128 + 16 + 1; y > h; y--)
            graph[Y][(size_t)y * (size_t)gstride[Y] + x] = 235;
        graph[Y][(size_t)h * (size_t)gstride[Y] + x] = 16;
    }

    scale_hist_column(hist[V], uv_pixels, factor, use_log, col_h);
    for (x = 0; x < 256; x++) {
        int h = 192 + 32 - col_h[x] + 1;
        for (y = 192 + 32 + 1; y > h; y--)
            graph[Y][(size_t)y * (size_t)gstride[Y] + x] = 235;
        graph[Y][(size_t)h * (size_t)gstride[Y] + x] = 16;
    }

    draw_ticks(graph[Y], gstride[Y], dst_height[Y], ticks);

    int subW = fi->subSamplingW;
    int subH = fi->subSamplingH;
    int gw = 256 >> subW;

    for (y = 0; y < dst_height[U]; y++) {
        memset(graph[U] + (size_t)y * (size_t)gstride[U], 128, (size_t)gw);
        memset(graph[V] + (size_t)y * (size_t)gstride[V], 128, (size_t)gw);
    }

    for (y = 0; y <= (64 >> subH); y++) {
        for (x = 0; x < (16 >> subW); x++) {
            graph[U][(size_t)y * (size_t)gstride[U] + x] = 16;
            graph[V][(size_t)y * (size_t)gstride[V] + x] = 160;
        }
        for (x = (236 >> subW); x < gw; x++) {
            graph[U][(size_t)y * (size_t)gstride[U] + x] = 16;
            graph[V][(size_t)y * (size_t)gstride[V] + x] = 160;
        }
    }

    for (y = ((64 + 16) >> subH); y <= ((128 + 16) >> subH); y++) {
        for (x = 0; x < (16 >> subW); x++)
            graph[U][(size_t)y * (size_t)gstride[U] + x] = 16 + 112 / 2;
        for (; x <= (240 >> subW); x++)
            graph[U][(size_t)y * (size_t)gstride[U] + x] = (uint8_t)(x << subW);
        for (; x < gw; x++)
            graph[U][(size_t)y * (size_t)gstride[U] + x] = 240 - 112 / 2;
    }

    for (y = ((128 + 32) >> subH); y <= ((128 + 64 + 32) >> subH); y++) {
        for (x = 0; x < (16 >> subW); x++)
            graph[V][(size_t)y * (size_t)gstride[V] + x] = 16 + 112 / 2;
        for (; x <= (240 >> subW); x++)
            graph[V][(size_t)y * (size_t)gstride[V] + x] = (uint8_t)(x << subW);
        for (; x < gw; x++)
            graph[V][(size_t)y * (size_t)gstride[V] + x] = 240 - 112 / 2;
    }

    /* Limited-range distinction bars (YUV only; gray already returned above).
       Luma limited 16-235, chroma limited 16-240. Colors are BT.709 limited-range
       8-bit YUV samples: Y #4B1900, U #667300<->#03007A, V #006E4F<->#7F001B. */
    if (rangebars) {
        fill_rangebar(graph, gstride, fi->numPlanes, 0, 65, 0, 16, subW, subH, 45, 112, 151);
        fill_rangebar(graph, gstride, fi->numPlanes, 0, 65, 236, 256, subW, subH, 45, 112, 151);
        fill_rangebar(graph, gstride, fi->numPlanes, 80, 145, 0, 16, subW, subH, 105, 79, 127);
        fill_rangebar(graph, gstride, fi->numPlanes, 80, 145, 241, 256, subW, subH, 24, 181, 124);
        fill_rangebar(graph, gstride, fi->numPlanes, 160, 225, 0, 16, subW, subH, 88, 125, 81);
        fill_rangebar(graph, gstride, fi->numPlanes, 160, 225, 241, 256, subW, subH, 41, 127, 183);
    }
}


static void drawRGB_u8(uint8_t *graph[3], const int gstride[3], const int src_width[3], const int src_height[3], const int dst_height[3], int hist[3][256], double factor, int use_log, int ticks, int rangebars, const VSVideoFormat *fi) {
    (void)rangebars; /* limited-range distinction is YUV-only */
    int64_t total_pixels = (int64_t)src_width[0] * (int64_t)src_height[0];
    int col_h[256];

    for (int plane = 0; plane < 3; plane++) {
        for (int y = (64 + 16) * plane; y < (64 + 16) * plane + 64; y++) {
            for (int x = 0; x < 256; x++)
                graph[plane][(size_t)y * (size_t)gstride[plane] + x] = (uint8_t)x;

            for (int i = 0; i < 3; i++)
                if (i != plane)
                    memset(graph[i] + (size_t)y * (size_t)gstride[i], 0, 256);
        }
    }

    for (int plane = 0; plane < 3; plane++) {
        for (int y = 64; y < 64 + 16; y++)
            memset(graph[plane] + (size_t)y * (size_t)gstride[plane], 0, 256);

        for (int y = 64 + 16 + 64; y < 64 + 16 + 64 + 16; y++)
            memset(graph[plane] + (size_t)y * (size_t)gstride[plane], 0, 256);

        for (int y = 0; y < 64 * 3 + 16 * 2; y++)
            if ((y & 3) > 1)
                graph[plane][(size_t)y * (size_t)gstride[plane] + 128] = 255;

        for (int y = 64 * 3 + 16 * 2; y < dst_height[plane]; y++)
            memset(graph[plane] + (size_t)y * (size_t)gstride[plane], 0, 256);
    }

    for (int plane = 0; plane < 3; plane++) {
        scale_hist_column(hist[plane], total_pixels, factor, use_log, col_h);

        for (int x = 0; x < 256; x++) {
            int h = 64 - col_h[x];
            for (int y = (64 + 16) * plane + 64 - 1; y >= (64 + 16) * plane + h; y--)
                for (int i = 0; i < 3; i++)
                    graph[i][(size_t)y * (size_t)gstride[i] + x] = 255;
        }
    }

    for (int plane = 0; plane < 3; plane++)
        draw_ticks(graph[plane], gstride[plane], dst_height[plane], ticks);
}


static const VSFrame *VS_CC levelsGetFrame(int n, int activationReason, void *instanceData, void **frameData, VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi) {
    LevelsData *d = (LevelsData *)instanceData;

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
    } else if (activationReason == arAllFramesReady) {
        const VSFrame *src = vsapi->getFrameFilter(n, d->node, frameCtx);
        const VSVideoFormat *fi = &d->vi.format;
        int scale = d->scale;
        int scope_w = 256 * scale;
        int height = MAX(scope_w, vsapi->getFrameHeight(src, 0));
        int width = vsapi->getFrameWidth(src, 0) + scope_w;

        VSFrame *dst = vsapi->newVideoFrame(fi, width, height, src, core);

        const VSMap *props = vsapi->getFramePropertiesRO(src);
        int is_limited = get_color_range(vsapi, props, fi->colorFamily == cfYUV);

        const uint8_t *srcp[3];
        int src_stride[3];
        uint8_t *dstp[3];
        int dst_stride[3];
        int src_height[3];
        int src_width[3];
        int dst_height[3];
        int hist[3][256] = { { 0 }, { 0 }, { 0 } };

        /* Vectorized binning scratch, sized for the widest plane. src_width is
           not filled in yet, so query the frame directly. */
        int max_width = 1;
        for (int plane = 0; plane < fi->numPlanes; plane++)
            max_width = MAX(max_width, vsapi->getFrameWidth(src, plane));
        uint8_t *bins = (uint8_t *)malloc((size_t)max_width);
        if (!bins) {
            vsapi->setFilterError("Levels: out of memory", frameCtx);
            vsapi->freeFrame(dst);
            vsapi->freeFrame(src);
            return NULL;
        }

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

            /* Fill padding lines below src when src_height < 256 */
            if (src_height[plane] < dst_height[plane]) {
                int is_chroma = (fi->colorFamily == cfYUV && plane > 0);
                for (int y = src_height[plane]; y < dst_height[plane]; y++) {
                    if (fi->sampleType == stInteger && fi->bitsPerSample == 8) {
                        memset(dstp[plane] + (size_t)y * (size_t)dst_stride[plane],
                               is_chroma ? 128 : 0, (size_t)dst_stride[plane]);
                    } else if (fi->sampleType == stInteger) {
                        uint16_t *row16 = (uint16_t *)(dstp[plane] + (size_t)y * (size_t)dst_stride[plane]);
                        uint16_t fill = scale_u8_to_bps(is_chroma ? 128 : 0, fi->bitsPerSample);
                        int sw = dst_stride[plane] / (int)fi->bytesPerSample; /* include stride padding */
                        for (int x = 0; x < sw; x++)
                            row16[x] = fill;
                    } else {
                        float *rowf = (float *)(dstp[plane] + (size_t)y * (size_t)dst_stride[plane]);
                        int sw = dst_stride[plane] / (int)fi->bytesPerSample;
                        for (int x = 0; x < sw; x++)
                            rowf[x] = 0.0f;
                    }
                }
            }

            /* Accumulate 256-bin histogram per plane */
            if (fi->sampleType == stInteger && fi->bitsPerSample == 8) {
                for (int y = 0; y < src_height[plane]; y++) {
                    const uint8_t *row = srcp[plane] + (size_t)y * (size_t)src_stride[plane];
                    for (int x = 0; x < src_width[plane]; x++)
                        hist[plane][row[x]]++;
                }
            } else if (fi->sampleType == stInteger) {
                int bps = fi->bitsPerSample;
                for (int y = 0; y < src_height[plane]; y++) {
                    const uint16_t *row = (const uint16_t *)(srcp[plane] + (size_t)y * (size_t)src_stride[plane]);
                    int done = 0;
                    if (d->k->toU8Row)
                        done = d->k->toU8Row(row, bins, src_width[plane], bps);
                    HistToU8RowScalar(row + done, bins + done, src_width[plane] - done, bps);
                    for (int x = 0; x < src_width[plane]; x++)
                        hist[plane][bins[x]]++;
                }
            } else {
                int is_chroma = (fi->colorFamily == cfYUV && plane > 0);
                float mul = is_chroma ? (is_limited ? 224.0f : 255.0f) : (is_limited ? 219.0f : 255.0f);
                float add = is_chroma ? 128.0f : (is_limited ? 16.0f : 0.0f);
                for (int y = 0; y < src_height[plane]; y++) {
                    const float *row = (const float *)(srcp[plane] + (size_t)y * (size_t)src_stride[plane]);
                    int done = 0;
                    if (d->k->floatToU8Row)
                        done = d->k->floatToU8Row(row, bins, src_width[plane], mul, add);
                    HistFloatToU8RowScalar(row + done, bins + done, src_width[plane] - done, mul, add);
                    for (int x = 0; x < src_width[plane]; x++)
                        hist[plane][bins[x]]++;
                }
            }
        }
        free(bins);

        /* Render the scope at native 256 resolution into compact 8-bit scratch
           buffers, then magnify by `scale` (nearest-neighbour replication) while
           encoding to the target bit depth / float range. */
        uint8_t *graph[3] = { NULL, NULL, NULL };
        int gstride[3] = { 0, 0, 0 };
        int ok = 1;

        for (int p = 0; p < fi->numPlanes; p++) {
            int gw = (fi->colorFamily == cfYUV && p > 0) ? (256 >> fi->subSamplingW) : 256;
            gstride[p] = gw;
            graph[p] = (uint8_t *)malloc((size_t)gw * (size_t)dst_height[p]);
            if (!graph[p])
                ok = 0;
        }

        if (!ok) {
            for (int p = 0; p < fi->numPlanes; p++)
                free(graph[p]);
            vsapi->setFilterError("Levels: out of memory", frameCtx);
            vsapi->freeFrame(dst);
            vsapi->freeFrame(src);
            return NULL;
        }

        (fi->colorFamily == cfRGB ? drawRGB_u8 : drawYUV_u8)(graph, gstride, src_width, src_height, dst_height, hist, d->factor, d->use_log, d->ticks, d->rangebars, fi);

        for (int p = 0; p < fi->numPlanes; p++) {
            int gw = gstride[p];
            int is_chroma = (fi->colorFamily == cfYUV && p > 0);
            if (fi->sampleType == stInteger && fi->bitsPerSample == 8) {
                for (int y = 0; y < dst_height[p]; y++) {
                    const uint8_t *grow = graph[p] + (size_t)y * (size_t)gw;
                    uint8_t *drow = dstp[p] + (size_t)y * (size_t)dst_stride[p] + src_width[p];
                    for (int sx = 0; sx < gw; sx++) {
                        uint8_t v = grow[sx];
                        for (int j = 0; j < scale; j++)
                            drow[sx * scale + j] = v;
                    }
                }
            } else if (fi->sampleType == stInteger) {
                int bps = fi->bitsPerSample;
                for (int y = 0; y < dst_height[p]; y++) {
                    const uint8_t *grow = graph[p] + (size_t)y * (size_t)gw;
                    uint16_t *drow = (uint16_t *)(dstp[p] + (size_t)y * (size_t)dst_stride[p]) + src_width[p];
                    for (int sx = 0; sx < gw; sx++) {
                        uint16_t v = scale_u8_to_bps(grow[sx], bps);
                        for (int j = 0; j < scale; j++)
                            drow[sx * scale + j] = v;
                    }
                }
            } else {
                /* Re-encode into proper float ranges:
                   chroma: [-0.5, 0.5]; luma limited: [16/256, 235/256]; luma full: [0, 1] */
                float mul = is_chroma ? (1.0f / 256.0f)
                          : (is_limited ? (219.0f / 255.0f) / 256.0f : 1.0f / 255.0f);
                float add = is_chroma ? (-128.0f / 256.0f)
                          : (is_limited ? 16.0f / 256.0f : 0.0f);
                for (int y = 0; y < dst_height[p]; y++) {
                    const uint8_t *grow = graph[p] + (size_t)y * (size_t)gw;
                    float *drow = (float *)(dstp[p] + (size_t)y * (size_t)dst_stride[p]) + src_width[p];
                    for (int sx = 0; sx < gw; sx++) {
                        float v = (float)grow[sx] * mul + add;
                        for (int j = 0; j < scale; j++)
                            drow[sx * scale + j] = v;
                    }
                }
            }
            free(graph[p]);
        }

        vsapi->freeFrame(src);
        return dst;
    }

    return NULL;
}


static void VS_CC levelsFree(void *instanceData, VSCore *core, const VSAPI *vsapi) {
    LevelsData *d = (LevelsData *)instanceData;
    vsapi->freeNode(d->node);
    free(d);
}


void VS_CC levelsCreate(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi) {
    LevelsData d;
    LevelsData *data;
    int err;

    d.node = vsapi->mapGetNode(in, "clip", 0, 0);
    d.vi = *vsapi->getVideoInfo(d.node);

    d.factor = vsapi->mapGetFloat(in, "factor", 0, &err);
    if (err)
        d.factor = 100.0;

    if (!(d.factor >= 0.0 && d.factor <= 100.0)) { /* rejects NaN as well */
        vsapi->mapSetError(out, "Levels: factor must be between 0 and 100 (inclusive)");
        vsapi->freeNode(d.node);
        return;
    }

    d.use_log = (int)vsapi->mapGetInt(in, "log", 0, &err);
    if (err)
        d.use_log = 0;

    d.ticks = (int)vsapi->mapGetInt(in, "ticks", 0, &err);
    if (err)
        d.ticks = 0;
    if (d.ticks < 0)
        d.ticks = 0;

    d.rangebars = (int)vsapi->mapGetInt(in, "rangebars", 0, &err);
    if (err)
        d.rangebars = 0;

    d.scale = (int)vsapi->mapGetInt(in, "scale", 0, &err);
    if (err)
        d.scale = 1;
    if (d.scale < 1)
        d.scale = 1;
    if (d.scale > 8)
        d.scale = 8;

    d.k = HistSelectKernels();

    int ok_fmt = vsh_isConstantVideoFormat(&d.vi) && (
        (d.vi.format.sampleType == stInteger && d.vi.format.bitsPerSample >= 8 && d.vi.format.bitsPerSample <= 16) ||
        (d.vi.format.sampleType == stFloat && d.vi.format.bitsPerSample == 32)
    );
    if (!ok_fmt) {
        vsapi->mapSetError(out, "Levels: only constant format 8-16 bit integer or 32 bit float input supported");
        vsapi->freeNode(d.node);
        return;
    }

    if (d.vi.width)
        d.vi.width += 256 * d.scale;
    if (d.vi.height)
        d.vi.height = MAX(256 * d.scale, d.vi.height);

    data = (LevelsData *)malloc(sizeof(d));
    if (!data) {
        vsapi->mapSetError(out, "Levels: out of memory");
        vsapi->freeNode(d.node);
        return;
    }
    *data = d;

    VSFilterDependency deps[] = { {d.node, rpStrictSpatial} };
    vsapi->createVideoFilter(out, "Levels", &d.vi, levelsGetFrame, levelsFree, fmParallel, deps, 1, data, core);
}
