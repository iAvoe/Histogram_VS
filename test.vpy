import vapoursynth as vs
core = vs.core
import numpy as np

SRC = r"O:\TestFootage\SolLevante_yuv420p10le_bt709_3840x2160_24fps_yuv420p10le.mkv"
src = core.lsmas.LWLibavSource(source=SRC)

# ===== 可调参数 =====
HIST_W = 300          # 叠加直方图宽度
HIST_H = 1200         # 叠加直方图高度（4K 下约占 55% 画面高；想更接近图中占比可改 1500）
MARGIN = 24           # 距右上角边距（像素）
FG_OPACITY = 0.75     # 前景（白柱/彩色刻度）不透明度
BG_OPACITY = 0.20     # 背景黑底不透明度
HIST_FACTOR = 80.0    # hist.Levels 的垂直缩放因子，柱子溢出可降到 50~60

# ===== 1. 缩到合适高度再生成直方图 =====
# 用 444P10 算直方图，保证 Y/U/V 三张图的彩色刻度不被 420 色度抽样糊掉
small_w = int(round(HIST_H * src.width / src.height))
small_w = (small_w // 2) * 2
small = core.resize.Bilinear(src, width=small_w, height=HIST_H, format=vs.YUV444P10)

# hist.Levels 输出宽度 = small_w + 256，右侧 256px 宽为 Y/U/V 三张垂直堆叠的直方图
hist_full = core.hist.Levels(small, factor=HIST_FACTOR)
hist_crop = core.std.CropRel(hist_full, left=small_w, right=0, top=0, bottom=0)  # 256 x HIST_H

# 缩放直方图区到目标尺寸（宽度 256 -> 300 用 Bilinear 避免振铃）
hist = core.resize.Bilinear(hist_crop, width=HIST_W, height=HIST_H, format=vs.YUV444P10)

# ===== 2. 原片转 444P10，三个平面同尺寸便于 numpy 混合 =====
base = core.resize.Bicubic(src, format=vs.YUV444P10)

# ===== 3. 直方图放到全尺寸画布右上角 =====
left = base.width - HIST_W - MARGIN
right = MARGIN
top = MARGIN
bottom = base.height - HIST_H - MARGIN
hist_fullsize = core.std.AddBorders(hist, left=left, right=right, top=top, bottom=bottom)

# ===== 4. numpy 逐像素叠加 =====
def blend_hist(n, f):
    b = f[0]  # 原片全尺寸 444P10
    h = f[1]  # 直方图画布 444P10（直方图在右上角，其余为黑边）
    out = b.copy()

    # 只取直方图实际区域
    hy = np.asarray(h.get_read_array(0))[top:top + HIST_H, left:left + HIST_W].astype(np.float32)

    # 注意：VapourSynth 10-bit 在 uint16 中是 MSB 对齐（左移 6 位），用 65535 归一化，不要用 1023
    t = np.clip(hy / 65535.0, 0.0, 1.0)
    # 黑底 -> BG_OPACITY，白柱/亮部 -> FG_OPACITY，等效于 ffmpeg 的 bgopacity/fgopacity
    alpha = BG_OPACITY + (FG_OPACITY - BG_OPACITY) * t

    for p in range(3):
        out_arr = np.asarray(out.get_write_array(p))
        hp = np.asarray(h.get_read_array(p))[top:top + HIST_H, left:left + HIST_W].astype(np.float32)
        region = out_arr[top:top + HIST_H, left:left + HIST_W].astype(np.float32)
        blended = region * (1.0 - alpha) + hp * alpha
        out_arr[top:top + HIST_H, left:left + HIST_W] = np.clip(blended, 0, 65535).astype(np.uint16)

    return out

overlay444 = core.std.ModifyFrame(base, [base, hist_fullsize], blend_hist)

# ===== 5. 转回源格式，保持 A/B 两个输出格式一致 =====
out = core.resize.Bicubic(overlay444, format=vs.YUV420P10)

src.set_output(0)   # A：原片
out.set_output(1)   # B：右上角叠加直方图