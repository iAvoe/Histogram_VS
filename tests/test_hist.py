"""Automated tests for the hist.* plugin (vapoursynth-histogram, API v4).

Requirements:
  - A VapourSynth R50+ installation with the Python module importable.
  - build/histogram.dll copied into the runtime plugins directory
    (e.g. C:/Python313/Lib/site-packages/vapoursynth/plugins/ or
     C:/Program Files/VapourSynth/plugins/).

Run:
  python -m unittest discover -s tests -v
  (or: python tests/test_hist.py)
"""

import ctypes
import math
import unittest

import numpy as np
import vapoursynth as vs

core = vs.core

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CTYPES = {np.uint8: ctypes.c_ubyte, np.uint16: ctypes.c_uint16, np.float32: ctypes.c_float}


def _dtype_for(bps):
    if bps == 8:
        return np.uint8
    if bps == 32:
        return np.float32
    return np.uint16  # 9..16 bit samples live in uint16 containers


def _as_array(ptr, count, dtype):
    return np.ctypeslib.as_array(ctypes.cast(ptr, ctypes.POINTER(_CTYPES[dtype])), shape=(count,))


# Format metadata: preset, plane count, chroma subsampling, bits per sample.
FMT = {
    "yuv420p8":   dict(preset=vs.YUV420P8,  planes=3, subw=1, subh=1, bps=8),
    "yuv422p10":  dict(preset=vs.YUV422P10, planes=3, subw=1, subh=0, bps=10),
    "yuv444p16":  dict(preset=vs.YUV444P16, planes=3, subw=0, subh=0, bps=16),
    "yuv420ps":   dict(preset=vs.YUV420PS,  planes=3, subw=1, subh=1, bps=32),
    "gray8":      dict(preset=vs.GRAY8,     planes=1, subw=0, subh=0, bps=8),
    "gray16":     dict(preset=vs.GRAY16,    planes=1, subw=0, subh=0, bps=16),
    "grays":      dict(preset=vs.GRAYS,     planes=1, subw=0, subh=0, bps=32),
    "rgb24":      dict(preset=vs.RGB24,     planes=3, subw=0, subh=0, bps=8),
    "rgbs":       dict(preset=vs.RGBS,      planes=3, subw=0, subh=0, bps=32),
}


def _plane_dims(meta, w, h):
    cw = (w + (1 << meta["subw"]) - 1) >> meta["subw"]
    ch = (h + (1 << meta["subh"]) - 1) >> meta["subh"]
    dims = [(w, h)]
    for _ in range(meta["planes"] - 1):
        dims.append((cw, ch))
    return dims


def make_clip(w, h, fmt_name, plane_values, props=None):
    """Build a length-1 clip from per-plane numpy arrays (broadcast scalars allowed)."""
    meta = FMT[fmt_name]
    dims = _plane_dims(meta, w, h)
    item = _dtype_for(meta["bps"])
    planes = []
    for p in range(meta["planes"]):
        pw, ph = dims[p]
        v = plane_values[p] if p < len(plane_values) else 0
        planes.append(np.full((ph, pw), v, dtype=item))

    blank = core.std.BlankClip(width=w, height=h, format=meta["preset"], length=1)

    def inject(n, f):
        out = blank.get_frame(0).copy()
        itemsize = np.dtype(item).itemsize
        for p in range(meta["planes"]):
            stride = out.get_stride(p)
            row_w = planes[p].shape[1]
            view = _as_array(out.get_write_ptr(p).value, stride * out.height // itemsize, item)
            view = view.reshape(out.height, stride // itemsize)
            view[: planes[p].shape[0], :row_w] = planes[p]
        return out

    clip = core.std.ModifyFrame(blank, [blank], inject)
    if props:
        for k, v in props.items():
            clip = core.std.SetFrameProp(clip, prop=k, intval=v)
    return clip


def read_planes(clip, fmt_name, width=None):
    """Return list of 2D numpy arrays (full stride width) for frame 0."""
    meta = FMT[fmt_name]
    f = clip.get_frame(0)
    item = _dtype_for(meta["bps"])
    itemsize = np.dtype(item).itemsize
    out = []
    for p in range(meta["planes"]):
        stride = f.get_stride(p)
        flat = _as_array(f.get_read_ptr(p).value, stride * f.height // itemsize, item)
        out.append(flat.reshape(f.height, stride // itemsize))
    return out, f.width, f.height


def shift_to_u8(val, bps):
    if bps <= 8:
        return min(255, max(0, val))
    shift = bps - 8
    return min(255, max(0, (val + (1 << (shift - 1))) >> shift))


def ref_luma_transform(val, shift, maxval, sawtooth):
    """Python reference implementation of transform_luma()."""
    ps = val << shift
    pm = ps & maxval
    if sawtooth:
        return pm
    return (maxval - pm) if (ps & (maxval + 1)) else pm


def classic_exptab():
    """Python reference for the Classic exponential table."""
    K = math.log(0.5 / 219.0) / 255.0
    tab = [0] * 256
    tab[0] = 16
    e167 = 0
    for i in range(1, 255):
        tab[i] = int(16.5 + 219.0 * (1.0 - math.exp(i * K)))
        if tab[i] <= 235 - 68:
            e167 = i
    tab[255] = 235
    return tab, e167


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestClassic(unittest.TestCase):
    def test_shape_and_histogram_8bit(self):
        clip = make_clip(64, 64, "yuv420p8", [128, 128, 128])
        out = core.hist.Classic(clip)
        planes, w, h = read_planes(out, "yuv420p8")
        self.assertEqual((w, h), (64 + 256, 64))
        tab, e167 = classic_exptab()
        # Every row: bin 128 holds the whole-frame count (64), everything else 0.
        row = planes[0][0, 64:320]
        self.assertEqual(int(row[0]), tab[0] + 68)   # empty bin in unsafe zone -> exptab[0]+68
        self.assertEqual(int(row[124]), tab[0] + 68) # marker bin, count 0 -> exptab[0]+68
        self.assertEqual(int(row[128]), tab[64])     # plain bin: exptab[count], no offset
        self.assertGreater(int(row[124]), int(row[123]))

    def test_16bit(self):
        # 10-bit mid grey 512 maps to u8 bin 128 via rounding shift.
        clip = make_clip(64, 64, "yuv422p10", [512, 512, 512])
        out = core.hist.Classic(clip)
        planes, w, h = read_planes(out, "yuv422p10")
        self.assertEqual(shift_to_u8(512, 10), 128)
        row = planes[0][0, 64:320]
        # Output is 10-bit: values are u8 results scaled left by (bps-8)=2.
        self.assertEqual(int(row[128]), 187 << 2)
        self.assertEqual(int(row[0]), (16 + 68) << 2)

    def test_float_rejected(self):
        clip = make_clip(32, 32, "yuv420ps", [0.5, 0.5, 0.5])
        with self.assertRaises(vs.Error):
            core.hist.Classic(clip)


class TestLevels(unittest.TestCase):
    def test_shape(self):
        clip = make_clip(64, 64, "yuv420p8", [128, 128, 128])
        out = core.hist.Levels(clip)
        _, w, h = read_planes(out, "yuv420p8")
        self.assertEqual((w, h), (64 + 256, 256))

    def test_nan_factor_rejected(self):
        clip = make_clip(32, 32, "yuv420p8", [128, 128, 128])
        with self.assertRaises(vs.Error):
            core.hist.Levels(clip, factor=float("nan"))

    def test_out_of_range_factor_rejected(self):
        clip = make_clip(32, 32, "yuv420p8", [128, 128, 128])
        with self.assertRaises(vs.Error):
            core.hist.Levels(clip, factor=150.0)
        with self.assertRaises(vs.Error):
            core.hist.Levels(clip, factor=-1.0)

    def test_constant_bar_geometry(self):
        # Constant luma 128: bin 128 gets count 64*64 = 4096 = maxval ->
        # col_h = 64 -> bar cap at y = 64-64+1 = 1, fill 235 for y in 2..64.
        clip = make_clip(64, 64, "yuv420p8", [128, 128, 128])
        out = core.hist.Levels(clip)
        planes, w, h = read_planes(out, "yuv420p8")
        col = planes[0][:, 64 + 128]
        self.assertEqual(int(col[1]), 16)          # cap
        self.assertEqual(int(col[32]), 235)        # fill
        # Empty bin (x=0) stays in the unsafe-zone background (32) down to y=64.
        col0 = planes[0][:, 64 + 0]
        self.assertEqual(int(col0[0]), 32)
        self.assertEqual(int(col0[64]), 32)

    def test_log_mode(self):
        clip = make_clip(64, 64, "yuv420p8", [128, 128, 128])
        out = core.hist.Levels(clip, log=1)
        planes, w, h = read_planes(out, "yuv420p8")
        col = planes[0][:, 64 + 128]
        self.assertEqual(int(col[1]), 16)  # single bin -> log max -> full height

    def test_float_limited_range_output(self):
        # Limited-range float in, float graph out must stay inside
        # luma [16/256, 235/256] and chroma [-0.5, 0.5].
        clip = make_clip(64, 64, "yuv420ps", [0.5, 0.0, 0.0],
                         props={"_Range": 0})  # _Range: 0 = limited
        out = core.hist.Levels(clip)
        planes, w, h = read_planes(out, "yuv420ps")
        region = planes[0][:256, 64:320].astype(np.float64)
        nz = region[region != 0.0]
        self.assertGreater(nz.size, 0)
        self.assertGreaterEqual(nz.min(), 16.0 / 256.0 - 1e-6)
        self.assertLessEqual(nz.max(), 235.0 / 256.0 + 1e-6)

    def test_legacy_color_range_prop(self):
        # Deprecated _ColorRange must still be honored when _Range is absent.
        clip = make_clip(64, 64, "yuv420ps", [0.5, 0.0, 0.0],
                         props={"_ColorRange": 1})
        out = core.hist.Levels(clip)
        planes, w, h = read_planes(out, "yuv420ps")
        region = planes[0][:256, 64:320].astype(np.float64)
        nz = region[region != 0.0]
        self.assertGreater(nz.size, 0)
        self.assertLessEqual(nz.max(), 235.0 / 256.0 + 1e-6)

    def test_all_formats_render(self):
        for name in ("gray8", "gray16", "grays", "rgb24", "rgbs", "yuv444p16"):
            meta = FMT[name]
            vals = [0.5] * meta["planes"] if meta["bps"] == 32 else [100] * meta["planes"]
            clip = make_clip(32, 32, name, vals)
            out = core.hist.Levels(clip)
            _, w, h = read_planes(out, name)
            self.assertEqual(w, 32 + 256)
            self.assertEqual(h, 256)


class TestColor(unittest.TestCase):
    def test_single_uv_pair_log(self):
        # Constant chroma (128,128): one occupied bin at (v=128, u=128).
        clip = make_clip(64, 64, "yuv420p8", [100, 128, 128])
        out = core.hist.Color(clip, log=1)
        planes, w, h = read_planes(out, "yuv420p8")
        yplane = planes[0]
        # Occupied bin -> full density 16 + 219 = 235.
        self.assertEqual(int(yplane[128, 64 + 128]), 235)
        # Empty corner bins must render as 16 (background), not 0 (the old bug).
        self.assertEqual(int(yplane[0, 64]), 16)
        self.assertEqual(int(yplane[0, 64 + 255]), 16)
        self.assertEqual(int(yplane[255, 64 + 255]), 16)

    def test_linear_mode(self):
        clip = make_clip(64, 64, "yuv420p8", [100, 128, 128])
        out = core.hist.Color(clip)
        planes, w, h = read_planes(out, "yuv420p8")
        # Linear: occupied bin count = 32*32 = 1024, saturated at 235.
        self.assertEqual(int(planes[0][128, 64 + 128]), 235)
        self.assertEqual(int(planes[0][0, 64]), 16)

    def test_16bit(self):
        clip = make_clip(64, 64, "yuv444p16", [100, 128 << 8, 128 << 8])
        out = core.hist.Color(clip, log=1)
        planes, w, h = read_planes(out, "yuv444p16")
        self.assertEqual(int(planes[0][128, 64 + 128]), 235 << 8)

    def test_float_rejected(self):
        clip = make_clip(32, 32, "yuv420ps", [0.5, 0.5, 0.5])
        with self.assertRaises(vs.Error):
            core.hist.Color(clip)


class TestColor2(unittest.TestCase):
    def test_log_single_bin(self):
        clip = make_clip(64, 64, "yuv420p8", [100, 128, 128])
        out = core.hist.Color2(clip, log=1)
        planes, w, h = read_planes(out, "yuv420p8")
        # Density 1 -> 16 + 219 clamped to 235 at bin (v=128, u=128).
        self.assertEqual(int(planes[0][128, 64 + 128]), 235)

    def test_legacy_mode_renders(self):
        for name in ("yuv420p8", "yuv444p16"):
            meta = FMT[name]
            mid = 0.5 if meta["bps"] == 32 else (128 << (meta["bps"] - 8))
            clip = make_clip(64, 64, name, [100 if meta["bps"] != 32 else 0.4, mid, mid])
            out = core.hist.Color2(clip)
            planes, w, h = read_planes(out, name)
            self.assertEqual(w, 64 + 256)
            self.assertEqual(h, 256)

    def test_rgb_rejected(self):
        clip = make_clip(32, 32, "rgb24", [10, 20, 30])
        with self.assertRaises(vs.Error):
            core.hist.Color2(clip)


class TestLuma(unittest.TestCase):
    def test_integer_triangle_fold(self):
        # shift=4 default, sawtooth=0 (triangle fold).
        # v=16 -> p=256 -> bit8 set -> 255 - (256 & 255) = 255.
        clip = make_clip(32, 32, "gray8", [16])
        out = core.hist.Luma(clip)
        planes, w, h = read_planes(out, "gray8")
        self.assertTrue(np.all(planes[0][:32, :32] == 255))
        # v=8 -> p=128 -> no fold -> 128.
        clip = make_clip(32, 32, "gray8", [8])
        out = core.hist.Luma(clip)
        planes, _, _ = read_planes(out, "gray8")
        self.assertTrue(np.all(planes[0][:32, :32] == 128))

    def test_shift_zero_identity(self):
        clip = make_clip(32, 32, "gray8", [100])
        out = core.hist.Luma(clip, shift=0)
        planes, _, _ = read_planes(out, "gray8")
        self.assertTrue(np.all(planes[0][:32, :32] == 100))

    def test_sawtooth(self):
        # sawtooth=1: v=16, shift=4 -> p=256 -> p & 255 = 0.
        clip = make_clip(32, 32, "gray8", [16])
        out = core.hist.Luma(clip, sawtooth=1)
        planes, _, _ = read_planes(out, "gray8")
        self.assertTrue(np.all(planes[0][:32, :32] == 0))

    def test_matches_reference_16bit(self):
        # Random-ish 16-bit values must match the Python reference transform.
        vals = np.array([0, 1, 255, 256, 4095, 32768, 65535], dtype=np.uint16)
        vals = np.concatenate([vals, np.zeros(32 - vals.size, np.uint16)])  # pad row to 32
        clip_vals = np.tile(vals, (32, 1))
        blank = core.std.BlankClip(width=32, height=32, format=vs.GRAY16, length=1)

        def inject(n, f):
            out = blank.get_frame(0).copy()
            stride = out.get_stride(0)
            view = _as_array(out.get_write_ptr(0).value, stride * 32 // 2, np.uint16)
            view = view.reshape(32, stride // 2)
            view[:, :32] = clip_vals
            return out

        clip = core.std.ModifyFrame(blank, [blank], inject)
        for shift in (0, 4, 8):
            for saw in (0, 1):
                out = core.hist.Luma(clip, shift=shift, sawtooth=saw)
                planes, _, _ = read_planes(out, "gray16")
                got = planes[0][:32, :32]
                exp = np.vectorize(
                    lambda v: ref_luma_transform(int(v), shift, 65535, saw),
                    otypes=[np.uint16])(clip_vals)
                self.assertTrue(np.array_equal(got, exp),
                                msg=f"mismatch shift={shift} sawtooth={saw}")

    def test_rgb_rejected(self):
        clip = make_clip(32, 32, "rgb24", [10, 20, 30])
        with self.assertRaises(vs.Error):
            core.hist.Luma(clip)

    def test_float_renders(self):
        clip = make_clip(32, 32, "grays", [0.0])
        out = core.hist.Luma(clip)
        planes, w, h = read_planes(out, "gray8")
        self.assertEqual((w, h), (32, 32))
        self.assertTrue(np.all(planes[0][:32, :32] == 0))


class TestWaveform(unittest.TestCase):
    def test_flat_input_dynamic_gain(self):
        # Constant luma 128 -> all energy lands in bin 128 (row 255-128=127);
        # that row saturates the dynamic LUT to 255, zone rows show bg 24.
        clip = make_clip(64, 64, "gray8", [128])
        out = core.hist.Waveform(clip)
        planes, w, h = read_planes(out, "gray8")
        self.assertEqual((w, h), (64, 256))
        arr = planes[0][:, :64]
        self.assertTrue(np.all(arr[127] == 255))   # bin 128
        self.assertTrue(np.all(arr[0] == 24))      # bin 255 -> unsafe zone bg
        self.assertTrue(np.all(arr[255] == 24))    # bin 0 -> unsafe zone bg
        self.assertTrue(np.all(arr[100] == 0))     # empty bin, no zone

    def test_static_gain(self):
        clip = make_clip(64, 64, "gray8", [128])
        out = core.hist.Waveform(clip, dynamic=0)
        planes, _, _ = read_planes(out, "gray8")
        arr = planes[0][:, :64]
        self.assertTrue(np.all(arr[127] == 255))
        self.assertTrue(np.all(arr[100] == 0))

    def test_gain_zero_background(self):
        clip = make_clip(64, 64, "gray8", [128])
        out = core.hist.Waveform(clip, gain=0.0, zones=1)
        planes, _, _ = read_planes(out, "gray8")
        arr = planes[0][:, :64]
        # bin 128 (row 255-128=127) -> background 0; bin 0 (row 255) -> zone bg 24.
        self.assertEqual(int(arr[127, 0]), 0)
        self.assertEqual(int(arr[255, 0]), 24)
        self.assertEqual(int(arr[0, 0]), 24)  # bin 255 also in unsafe zone

    def test_zones_reference_lines(self):
        clip = make_clip(64, 64, "gray8", [128])
        out = core.hist.Waveform(clip, zones=1)
        planes, _, _ = read_planes(out, "gray8")
        arr = planes[0][:, :64]
        # Reference lines at bins 235 and 16 are at least 96.
        self.assertGreaterEqual(int(arr[255 - 235, 0]), 96)
        self.assertGreaterEqual(int(arr[255 - 16, 0]), 96)

    def test_nan_gain_rejected(self):
        clip = make_clip(32, 32, "gray8", [128])
        with self.assertRaises(vs.Error):
            core.hist.Waveform(clip, gain=float("nan"))

    def test_integer_and_float_inputs(self):
        clip16 = make_clip(32, 32, "gray16", [128 << 8])
        out = core.hist.Waveform(clip16)
        planes, _, _ = read_planes(out, "gray8")
        self.assertTrue(np.all(planes[0][127, :32] == 255))

        clipf = make_clip(32, 32, "grays", [0.5])
        out = core.hist.Waveform(clipf)
        planes, w, h = read_planes(out, "gray8")
        self.assertEqual((w, h), (32, 256))
        # 0.5 full-range float -> u8 bin 128 (ties-to-even lrint of 127.5).
        self.assertTrue(np.all(planes[0][127, :32] == 255))

    def test_float_limited_range(self):
        # Limited-range float: value 1.0 maps to u8 235 (top of limited luma).
        clip = make_clip(32, 32, "grays", [1.0], props={"_Range": 0})
        out = core.hist.Waveform(clip)
        planes, _, _ = read_planes(out, "gray8")
        # All energy in bin 235 -> row 255-235 = 20 is bright, others background.
        self.assertGreater(int(planes[0][20, 0]), int(planes[0][100, 0]))


if __name__ == "__main__":
    unittest.main()