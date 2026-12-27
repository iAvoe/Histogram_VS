import vapoursynth as vs
core = vs.core
import numpy as np

SRC = r"source.mkv"
src = core.lsmas.LWLibavSource(source=SRC)

# ===== Adjustable parameters =====
HIST_W = 300          # Width of the histogram overlay
HIST_H = 1200         # Height of the histogram overlay (about 55% of the frame height at 4K; use 1500 to get closer to the proportion in the figure)
MARGIN = 24           # Margin from the top-right corner (pixels)
FG_OPACITY = 0.75     # Foreground (white bars/colored scale marks) opacity
BG_OPACITY = 0.20     # Black background opacity
HIST_FACTOR = 80.0    # Vertical scale factor for hist.Levels; if the bars overflow, lower it to 50-60

# ===== 1. Scale down to a suitable height, then generate the histogram =====
# Compute the histogram in 444P10 so 420 chroma subsampling doesn't blur the colored scale marks of the Y/U/V graphs
small_w = int(round(HIST_H * src.width / src.height))
small_w = (small_w // 2) * 2
small = core.resize.Point(src, width=small_w, height=HIST_H, format=vs.YUV444P10)

# hist.Levels output width = small_w + 256; the rightmost 256 px hold the Y/U/V histograms, stacked vertically
hist_full = core.hist.Levels(small, factor=HIST_FACTOR)
hist_crop = core.std.CropRel(hist_full, left=small_w, right=0, top=0, bottom=0)  # 256 x HIST_H

# Scale the histogram area to the target size (Point = nearest neighbor: keeps the
# 1px bar edges / cap lines / dashed lines crisp; Bilinear smears them into soft gradients)
hist = core.resize.Point(hist_crop, width=HIST_W, height=HIST_H, format=vs.YUV444P10)

# ===== 2. Convert the source to 444P10 so all three planes are the same size for numpy blending =====
base = core.resize.Point(src, format=vs.YUV444P10)

# ===== 3. Place the histogram at the top right of a full-size canvas =====
left = base.width - HIST_W - MARGIN
right = MARGIN
top = MARGIN
bottom = base.height - HIST_H - MARGIN
hist_fullsize = core.std.AddBorders(hist, left=left, right=right, top=top, bottom=bottom)

# ===== 4. Per-pixel overlay with numpy =====
def blend_hist(n, f):
    b = f[0]  # Full-size source, 444P10
    h = f[1]  # Histogram canvas, 444P10 (histogram at top right, the rest is black border)
    out = b.copy()

    # Take only the actual histogram region
    hy = np.asarray(h.get_read_array(0))[top:top + HIST_H, left:left + HIST_W].astype(np.float32)

    # Note: VapourSynth 10-bit is MSB-aligned in uint16 (shifted left by 6 bits); normalize by 65535, not 1023
    t = np.clip(hy / 65535.0, 0.0, 1.0)
    # Black background -> BG_OPACITY, white bars/bright areas -> FG_OPACITY; equivalent to ffmpeg's bgopacity/fgopacity
    alpha = BG_OPACITY + (FG_OPACITY - BG_OPACITY) * t

    for p in range(3):
        out_arr = np.asarray(out.get_write_array(p))
        hp = np.asarray(h.get_read_array(p))[top:top + HIST_H, left:left + HIST_W].astype(np.float32)
        region = out_arr[top:top + HIST_H, left:left + HIST_W].astype(np.float32)
        blended = region * (1.0 - alpha) + hp * alpha
        out_arr[top:top + HIST_H, left:left + HIST_W] = np.clip(blended, 0, 65535).astype(np.uint16)

    return out

overlay444 = core.std.ModifyFrame(base, [base, hist_fullsize], blend_hist)

# ===== 5. Keep 444P10 for the output: no chroma subsampling, so the scope's colored
#         scale marks stay sharp (B stays 444P10 even if the source is 420) =====
out = overlay444

src.set_output(0)   # A: source
out.set_output(1)   # B: histogram overlaid at top right