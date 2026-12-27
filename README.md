# vapoursynth-histogram (v2.2, VS API4)

A port of the AviSynth `Histogram()` scopes to the VapourSynth v4 API, plus a waveform monitor and logarithmic-density upgrades.
The plugin is a single library (`histogram.dll` / `libhistogram.so`), written in C99 with per-ISA SIMD kernels dispatched at runtime, and no link dependency on the VapourSynth library.
This project is built on top of [dubhatervapoursynth/vapoursynth-histogram](https://github.com/dubhatervapoursynth/vapoursynth-histogram).

**Platform:**
- Windows x64/arm64
- Linux x86_64/aarch64
- macOS arm64

**Build:**
- CMake or Meson, C99
- MSVC, MinGW/GCC or Clang
- headers only, no link dependency on the VapourSynth library

**SIMD:** SSE2/AVX2 on x86, NEON on AArch64, dispatched at runtime — bit-identical to the scalar reference (see Behavior)

## Parameters

```python
core.hist.Classic(clip)
core.hist.Levels(clip, factor=100.0, log=0, ticks=0, rangebars=0, scale=1)
core.hist.Color(clip, log=0)
core.hist.Color2(clip, log=0)
core.hist.Luma(clip, shift=4, sawtooth=0)
core.hist.Waveform(clip, gain=1.0, dynamic=1, zones=1)
```

| Parameter  | Type  | Default | Range | Fit                       |
|------------|-------|---------|-------|---------------------------|
| `clip`     | —     | —       | —     | —                         |
| `factor`   | float | `100.0` | 0–100 | `Levels` only             |
| `log`      | int   | `0`     | 0–1   | `Levels`/`Color`/`Color2` |
| `ticks`    | int   | `0`     | 0–255 | `Levels` only             |
| `rangebars`| int   | `0`     | 0–1   | `Levels` only             |
| `scale`    | int   | `1`     | 1–8   | `Levels` only             |
| `shift`    | int   | `4`     | 0–8   | `Luma` only               |
| `sawtooth` | int   | `0`     | 0–1   | `Luma` only               |
| `gain`     | float | `1.0`   | >=0   | `Waveform` only           |
| `dynamic`  | int   | `1`     | 0–1   | `Waveform` only           |
| `zones`    | int   | `1`     | 0–1   | `Waveform` only           |

### Behavior

#### Input formatting

`Classic`/`Color`/`Color2`
- 8–16bit integer YUV only
- rejects everything else

`Levels`
- 8–16bit integer YUV/RGB/Gray and 32-bit float
- higher bit depths are folded to 8 bits with rounding
- float samples are mapped back to 8-bit bins using the frame's range property

`Luma`
- 8–16bit integer and 32-bit float YUV/Gray
- RGB is rejected
  - The legacy AviSynth filter silently uses the R channel

`Waveform`
- 8–16bit integer and 32-bit float
- only plane 0 (luma) is graphed
- limited-range floats are scaled from the frame property

#### Geometry

`Classic`
- keeps the input height and adds 256px width

`Levels`/`Color`/`Color2`
- add 256px of width and force a minimum height of 256
- `Levels` only: `scale=N` magnifies the scope by an integer factor — width becomes `+256*N`, minimum height `256*N` (default `1` keeps the 256px scope)

`Luma`
- keeps the input size and outputs gray at the input bit depth (float input renders to 8-bit gray)

`Waveform`
- outputs `width x 256` 8-bit gray

#### Parameter validation

- `factor`: `0–100` inclusive, NaN/out-of-range rejected
- `gain`: `>= 0`, NaN rejected; `0` renders a flat background
- `shift`: `0–8`; default `4` matches the legacy AviSynth behavior (`p << 4`)
- `log`, `sawtooth`, `dynamic`, `zones`: `0`/`1` flags
- `ticks`: number of interior grid lines; `N` lines split the 0–255 axis into `N+1` equal parts (e.g. `3` → lines at 64/128/192). Lines are dashed. `0` (default) disables them. Clamped to `0–255`.
- `rangebars`: `0`/`1` flag; `1` fills each band's out-of-limited-range columns with a solid distinction color (YUV only)
- `scale`: integer scope magnification `1–8` (nearest-neighbour); `1` (default) keeps the native 256px scope

#### Levels math

**Per-bin counts**:

- Values are clamped to `pixels * factor / 100`, then scaled into a 64px band linearly
  - or with `log2(h+1)/log2(max+1)`
- Y/U/V get three stacked bands with color rulers
- `ticks=N` overlays `N` dashed grid lines splitting the axis into `N+1` equal parts (off by default)
- `scale=N` magnifies the whole scope by an integer factor for a larger, higher-resolution graph (nearest-neighbour; off/`1` by default)
- `rangebars=1` fills the columns outside limited range (luma 0–15 & 236–255, chroma 0–15 & 241–255) with solid distinction colors: Y `#4B1900`, U `#667300`↔`#03007A`, V `#006E4F`↔`#7F001B` (BT.709 limited-range YUV)
- Float output is re-encoded into proper VS ranges
  - chroma `[-0.5, 0.5]`
  - limited luma `[16/256, 235/256]`
  - full luma `[0, 1]`

#### Color math

- A 256x256 U/V density grid (row = V, column = U) is drawn on the luma strip
- `log=1` maps counts with `ln1p(c)/ln1p(max)` into `[16, 235]` to avoid the linear clipping dead-white of dense regions

#### Color2 math

- Vectorscope wheel with 15-degree tick marks
- `log=1` overwrites the wheel with logarithmic density
- legacy mode paints each pixel's luma at its (U, V) position

#### Luma math

- `p' = (p << shift) & max`, with triangle folding (`sawtooth=0`) or wrap-around (`sawtooth=1`)
- float input is first mapped to 16-bit with limited/full-range scaling from `_Range`/`_ColorRange`

#### Waveform math

- Per-column counts of plane-0 values in 256 bins
- brightness from a precomputed `ln1p(c) * scale * gain` LUT flipped vertically so bin 255 is at the top
    - dynamic: `255/ln1p(max column)`
    - static: `255/ln1p(width)`
- `zones=1`: shades bins outside `16..235` and draws dashed 16/235 reference lines

#### SIMD dispatch

- Per-ISA static libraries (`src/simd_x86_sse2.c`, `src/simd_x86_avx2.c`, `src/simd_neon.c`), each compiled with a fixed ISA (`-msse2`/`-mavx2`/`/arch:AVX2`; NEON is baseline on AArch64)
- `src/simd.c` holds the scalar reference loops, the CPU detection and the dispatch tables; `HistSelectKernels()` picks AVX2 > SSE2 > scalar on x86 and NEON on AArch64
- Kernels process whole vectors and each row is finished with the scalar tail, so every level is bit-identical
- `lutMax` is AVX2-only (gather); scalar everywhere else

#### Range properties

- `_Range` (API 4.2+): `0` = limited, `1` = full
- Legacy `_ColorRange` fallback when `_Range` is absent — note the inverted semantics: `1` = limited, `0` = full
- Drives float input scaling and float output re-encoding (see Levels math)

#### Frame properties

- Copied via `newVideoFrame(..., src, core)`
- Every filter runs under `fmParallel` with `rpStrictSpatial` and its state is read-only after creation.

### Examples

```python
import vapoursynth as vs
core = vs.core
core.std.LoadPlugin(path=r"histogram.dll")   # or drop into the runtime plugins directory

clip = core.lsmas.LWLibavSource(r"input.mkv")

clip = core.hist.Classic(clip)                              # AviSynth-style overlay strip
clip = core.hist.Levels(clip, factor=80.0)                  # Y/U/V bars, 80% vertical scale
clip = core.hist.Levels(clip, log=1)                        # FFmpeg-style logarithmic bars
clip = core.hist.Levels(clip, ticks=3)                       # 3 dashed grid lines (4 equal parts)
clip = core.hist.Levels(clip, rangebars=1)                   # limited-range distinction bars
clip = core.hist.Levels(clip, ticks=4, scale=4)              # larger scope, 4 divisions
clip = core.hist.Color(clip, log=1)                         # U/V density scatter, log mapped
clip = core.hist.Color2(clip, log=1)                        # vectorscope wheel + log density
clip = core.hist.Luma(clip, shift=4, sawtooth=1)            # frequency-domain luma, wrap
clip = core.hist.Waveform(clip, gain=1.5, dynamic=1, zones=1)  # 256px waveform monitor

# Levels/Color/Color2/Classic draw into the rightmost 256px; keep just the scope:
scope = core.std.CropRel(core.hist.Levels(clip), left=clip.width, right=0)
```

## Build

### Option 1: CMake + MSVC (Visual Studio 2022)

```powershell
cmake -B build -G "Visual Studio 17 2022" -A x64 -DVS_INCLUDE_DIR="C:/Program Files/VapourSynth/sdk/include/vapoursynth"
cmake --build build --config Release
```

Output: `build/Release/histogram.dll`

### Option 2: CMake + MinGW-w64 / MSYS2

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVS_INCLUDE_DIR="/path/to/vapoursynth/include"
cmake --build build
```

### Option 3: Meson

```bash
meson setup build --buildtype=release -Dvs_include_dir="C:/Program Files/VapourSynth/sdk/include/vapoursynth"
ninja -C build
```

- `VS_INCLUDE_DIR` / `vs_include_dir` point at the directory containing `VapourSynth4.h` and `VSHelper4.h`; when unset, CMake/Meson fall back to a pkg-config `vapoursynth` lookup on non-Windows setups.
- Only headers are needed — no import library required. CMake installs to `lib`, Meson to the standard prefix; non-MSVC builds use `-fvisibility=hidden` and link `libm`.
- **32-bit x86**: unsupported — current VapourSynth releases are 64-bit only, and CI does not test it.

## Tests

Two suites:

1. `test/test_kernels.c` — all eight row kernels against the scalar reference, on every SIMD level the runner's CPU can execute (host-independent; CI runs it via `meson test`).
2. `tests/test_hist.py` — 31 unittest cases for all six filters (geometry, bar values, log/linear modes, shift/sawtooth, argument rejection, range encoding, `_Range`/`_ColorRange` compatibility). Copy `build/histogram.dll` into the runtime plugins directory first:

```bash
python -m unittest discover -s tests -v
```

GitHub Actions builds and kernel-tests all five platforms, runs the plugin tests where a VapourSynth wheel exists, and uploads per-platform artifacts; `v*` tags publish a release with per-platform zips and pip-installable wheels. A wheel bundles the plugin binary as package data:

```bash
pip install vapoursynth_histogram-<version>-py3-none-<platform>.whl
python -c "import vapoursynth_histogram; vapoursynth_histogram.install()"  # copies the plugin into the vapoursynth package's plugins directory
```

## File description

| File                                                            | Description                                                                                                                    |
|-----------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------|
| `src/histogram.c`                                               | Plugin entry point (`VapourSynthPluginInit2`) and filter registration                                                          |
| `src/classic.c`                                                 | `Classic` filter: AviSynth-style exponential-mapped overlay strip                                                              |
| `src/levels.c`                                                  | `Levels` filter: stacked Y/U/V bars, linear/log scaling, float range re-encoding                                               |
| `src/color.c`                                                   | `Color` filter: 256x256 U/V density scatter, `ln1p` log mode                                                                   |
| `src/color2.c`                                                  | `Color2` filter: vectorscope wheel, log density overlay                                                                        |
| `src/luma.c`                                                    | `Luma` filter: frequency-domain transform with shift/sawtooth                                                                  |
| `src/waveform.c`                                                | `Waveform` filter: 256px waveform monitor with response LUT and zones                                                          |
| `src/common.h`                                                  | Shared helpers: bit-depth folding/scaling, float-to-8-bit mapping, range property read, luma transform, stride-safe plane copy |
| `src/simd.h`, `src/simd.c`                                      | Kernel typedefs/dispatch tables, scalar reference loops, CPU detection and level selection                                     |
| `src/simd_x86_sse2.c`, `src/simd_x86_avx2.c`, `src/simd_neon.c` | Per-ISA SIMD row kernels (SSE2-only intrinsics on x86 baseline; AVX2 gather for `lutMax`; NEON on AArch64)                     |
| `CMakeLists.txt`, `meson.build`, `meson_options.txt`            | Build definitions (CMake, Meson)                                                                                               |
| `python/`                                                      | pip wheel packaging: `pyproject.toml` + `vapoursynth_histogram` package bundling the platform binary (`install()` helper)    |
| `Makefile.am`                                                   | Leftover upstream autotools definition, not usable standalone                                                                  |
| `test/test_kernels.c`                                           | Kernel-vs-scalar bit-identity test for every SIMD level (host independent)                                                     |
| `tests/test_hist.py`                                            | 31-case unittest suite against the installed VapourSynth core                                                                  |
| `.github/workflows/build.yml`                                   | 5-platform CI matrix: build, kernel test, plugin test, wheel + zip artifacts, tagged releases                                  |
| `overlay_example.vpy`                                           | Demo script: resize + overlay a `Levels` scope onto a source clip (edit `SRC`)                                                 |
| `vapoursynth-histogram-master/`                                 | Upstream reference copy, not part of the build                                                                                 |

## Changelog

Compared to upstream `vapoursynth-histogram`:

**Stability**
- fixed out-of-range plane copies: `memcpy` sized by `src_stride` when `src_stride > dst_stride`
- a 32-bit `clampval` overflow in `Levels` at large resolutions
- Changed `3.14159` constant to `M_PI` in `Color2`
- Patched some missing `malloc` null checks

**Format support**
- `Levels` extended from 8-bit only to 8–16-bit integer (YUV/RGB/Gray) and 32-bit float
- `Color`/`Color2` extended to 8–16-bit integer YUV
- `Luma` extended to 32-bit float (range-aware)

**New features**
- `log=1` modes — `Levels` uses FFmpeg `vf_histogram`'s `log2(h+1)/log2(max+1)`
- `Color`/`Color2` use vs-view's `ln1p` density scaling
- `Luma` gained frequency `shift` (0..8) and a `sawtooth`/triangle-fold toggle
- new `Waveform` scope ported from vs-view's Rust waveform

**Other fixes**
- NaN-safe argument bounds
- VS-conventional float range re-encoding in `Levels`
- `Color` edge-cell fix (empty bins render as 16 instead of 0)
- explicit RGB rejection in `Luma`
- stride padding consistency in 16-bit/float paths
- row-major accumulation grid in `Waveform`
- `_Range` (API 4.2+) with legacy `_ColorRange` fallback
- CMake `-fvisibility=hidden` and install rules

**Tests**
- 31-case unittest suite (`tests/test_hist.py`) covering all six filters.

**v2.2 — SIMD and multi-platform support**
- Per-ISA static libraries with runtime dispatch: SSE2/AVX2 on x86, NEON on AArch64; eight row kernels (`toU8`, `floatToU8`, `scaleU8`, `u8Affine`, `lumaU8`, `lumaU16`, `lumaFloat`, `lutMax`), each bit-identical to the scalar reference (SSE2 float rounding reproduces MinGW `lrintf` edge semantics exactly)
- Host-independent kernel test (`test/test_kernels.c`) runs every level the CPU can execute
- GitHub Actions: 5-platform build matrix (Windows x64/arm64, Linux x86_64/aarch64, macOS arm64), plugin tests, zip artifacts, tagged releases
- Version bump to 2.2 (`meson.build`, `CMakeLists.txt`, plugin metadata)

---

## Credit

1. Upstream: [dubhatervapoursynth/vapoursynth-histogram](https://github.com/dubhatervapoursynth/vapoursynth-histogram) (AviSynth `Histogram()` port); logarithmic scaling from FFmpeg `vf_histogram` and [vs-view](https://github.com/Jaded-Encoding-Thaumaturgy/vs-view).
2. I do not consider myself the author of this project. The code for this project was primarily written using the AI model Qwen4-35b-a3b-Ukisai-GSQ-RCO-IQ3_s (vibe coding).
3. I was mainly responsible for planning, documentation, research, and testing; I did not write any code.



