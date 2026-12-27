project('vapoursynth-histogram', 'c',
  version: '2.4',
  default_options: ['buildtype=release', 'b_ndebug=if-release', 'c_std=c99', 'warning_level=2'],
  meson_version: '>=0.60.0'
)

cc = meson.get_compiler('c')
cpu = host_machine.cpu_family()
msvc = cc.get_argument_syntax() == 'msvc'

vapoursynth_dep = dependency('vapoursynth', required: false)
if not vapoursynth_dep.found()
  # Allow manual header lookup on Windows when pkg-config is not configured
  vs_inc = include_directories(get_option('vs_include_dir'))
  vapoursynth_dep = declare_dependency(include_directories: vs_inc)
endif

incs = include_directories('src')

# The float math has to give the same result in the scalar code and in every
# SIMD kernel: no fused multiply-add, strict IEEE.
if msvc
  add_project_arguments('/fp:precise', language: 'c')
else
  add_project_arguments('-ffp-contract=off', language: 'c')
endif

# Each SIMD level is its own static library so that only its kernels are built
# with the wider instruction set; the level is picked at run time.
simd_libs = []

if cpu == 'x86_64' or cpu == 'x86'
  # SSE2 is baseline on x86-64; 32-bit x86 needs the explicit flag.
  sse2_args = []
  if cpu == 'x86'
    sse2_args += msvc ? ['/arch:SSE2'] : ['-msse2']
  endif
  simd_libs += static_library('hist_sse2', 'src/simd_x86_sse2.c',
    include_directories: incs,
    c_args: sse2_args,
    gnu_symbol_visibility: 'hidden')
  simd_libs += static_library('hist_avx2', 'src/simd_x86_avx2.c',
    include_directories: incs,
    c_args: msvc ? ['/arch:AVX2'] : ['-mavx2'],
    gnu_symbol_visibility: 'hidden')
elif cpu == 'aarch64'
  if not msvc
    # NEON is baseline on AArch64: no extra flags needed.
    simd_libs += static_library('hist_neon', 'src/simd_neon.c',
      include_directories: incs,
      gnu_symbol_visibility: 'hidden')
  endif
endif

# src/simd.c pulls in common.h -> VapourSynth4.h, so the core lib needs the
# VapourSynth include path even though the per-level SIMD libs only use simd.h.
core = static_library('hist_core', 'src/simd.c',
  include_directories: incs,
  dependencies: [vapoursynth_dep],
  link_with: simd_libs,
  gnu_symbol_visibility: 'hidden')

# VapourSynth only autoloads *.dylib on macOS, while Meson defaults to *.so for modules.
module_kwargs = {}
if host_machine.system() == 'darwin'
  module_kwargs += {'name_suffix': 'dylib'}
endif

m_dep = cc.find_library('m', required: false)

shared_module('histogram',
  [
    'src/histogram.c',
    'src/classic.c',
    'src/levels.c',
    'src/color.c',
    'src/color2.c',
    'src/luma.c',
    'src/waveform.c',
  ],
  include_directories: incs,
  dependencies: [vapoursynth_dep, m_dep],
  link_with: core,
  install: true,
  gnu_symbol_visibility: 'hidden',
  name_prefix: host_machine.system() == 'windows' ? '' : 'lib',
  kwargs: module_kwargs
)

# Host-independent check: every SIMD kernel against the scalar code.
test_core = executable('test_kernels', 'test/test_kernels.c',
  include_directories: incs,
  link_with: core)
test('kernels', test_core)
