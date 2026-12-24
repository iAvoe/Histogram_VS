cmake_minimum_required(VERSION 3.16)
project(vapoursynth-histogram VERSION 2.2 LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)

# The float math has to give the same result in the scalar code and in every
# SIMD kernel: no fused multiply-add, strict IEEE.
if(MSVC)
    add_compile_options(/fp:precise)
else()
    add_compile_options(-ffp-contract=off)
endif()

include_directories(src)

option(VS_INCLUDE_DIR "Path to directory containing VapourSynth4.h and VSHelper4.h" "")

if(VS_INCLUDE_DIR)
    include_directories("${VS_INCLUDE_DIR}")
else()
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(VAPOURSYNTH vapoursynth)
        if(VAPOURSYNTH_FOUND)
            include_directories(${VAPOURSYNTH_INCLUDE_DIRS})
        endif()
    endif()
endif()

# Each SIMD level is its own static library so that only its kernels are built
# with the wider instruction set; the level is picked at run time.
set(SIMD_LIBS "")

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|i386|i486|i586|i686)$")
    add_library(hist_sse2 STATIC src/simd_x86_sse2.c)
    if(MSVC AND CMAKE_SIZEOF_VOID_P EQUAL 4)
        # SSE2 is baseline on x64; 32-bit MSVC needs the explicit flag.
        target_compile_options(hist_sse2 PRIVATE /arch:SSE2)
    elseif(NOT MSVC AND CMAKE_SIZEOF_VOID_P EQUAL 4)
        target_compile_options(hist_sse2 PRIVATE -msse2)
    endif()
    list(APPEND SIMD_LIBS hist_sse2)

    add_library(hist_avx2 STATIC src/simd_x86_avx2.c)
    if(MSVC)
        target_compile_options(hist_avx2 PRIVATE /arch:AVX2)
    else()
        target_compile_options(hist_avx2 PRIVATE -mavx2)
    endif()
    list(APPEND SIMD_LIBS hist_avx2)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64|AARCH64)$")
    # NEON is baseline on AArch64: no extra flags needed.
    add_library(hist_neon STATIC src/simd_neon.c)
    list(APPEND SIMD_LIBS hist_neon)
endif()

add_library(hist_core STATIC src/simd.c)
target_link_libraries(hist_core PRIVATE ${SIMD_LIBS})

add_library(histogram SHARED
    src/histogram.c
    src/classic.c
    src/levels.c
    src/color.c
    src/color2.c
    src/luma.c
    src/waveform.c
)
target_link_libraries(histogram PRIVATE hist_core)

if(MSVC)
    target_compile_definitions(histogram PRIVATE _CRT_SECURE_NO_WARNINGS _USE_MATH_DEFINES)
    target_compile_options(histogram PRIVATE /W3 /O2)
    set_target_properties(histogram PROPERTIES PREFIX "")
else()
    target_compile_options(histogram PRIVATE -Wall -Wextra -Wno-unused-parameter -O2)
    if(UNIX OR APPLE)
        target_link_libraries(histogram PRIVATE m)
    endif()
    if(WIN32)
        set_target_properties(histogram PROPERTIES PREFIX "")
    endif()
endif()

# Host-independent check: every SIMD kernel against the scalar code.
enable_testing()
add_executable(test_kernels test/test_kernels.c)
target_link_libraries(test_kernels PRIVATE hist_core)
if(UNIX OR APPLE)
    target_link_libraries(test_kernels PRIVATE m)
endif()
add_test(NAME kernels COMMAND test_kernels)

install(TARGETS histogram LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
