cmake_minimum_required(VERSION 3.23)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

include_directories(
    libs/clap/include
    libs/clap-helpers/include
    libs/choc/choc
    libs/sst-basic-blocks/include
    libs/sst-cpputils/include
    libs/fmt/include
    libs/sst-filters/include
    libs/tuning-library/include
    libs/simde
    libs/sst-basic-blocks/libs
    libs/zlib
    libs/libpng
    libs/CImg
    libs/imgui
)

add_subdirectory(libs/fmt ignore EXCLUDE_FROM_ALL)

# it's too complicated to use the provided build systems of zlib
# and especially libpng so we manually add them here and hope
# we get reasonable builds...pnglib might have some SIMD stuff that won't get
# used this way?

add_library(ziblib
    libs/zlib/adler32.c
    libs/zlib/crc32.c
    libs/zlib/deflate.c
    libs/zlib/gzclose.c
    libs/zlib/gzlib.c
    libs/zlib/gzread.c
    libs/zlib/gzwrite.c
    libs/zlib/infback.c
    libs/zlib/inffast.c
    libs/zlib/inflate.c
    libs/zlib/inftrees.c
    libs/zlib/trees.c
    libs/zlib/uncompr.c
    libs/zlib/zutil.c
)

add_library(pnglib 
    libs/libpng/png.c
    libs/libpng/pngerror.c
    libs/libpng/pngget.c
    libs/libpng/pngmem.c
    libs/libpng/pngpread.c
    libs/libpng/pngread.c
    libs/libpng/pngrio.c
    libs/libpng/pngrtran.c
    libs/libpng/pngrutil.c
    libs/libpng/pngset.c
    libs/libpng/pngsimd.c
    libs/libpng/pngtrans.c
    libs/libpng/pngwio.c
    libs/libpng/pngwrite.c
    libs/libpng/pngwtran.c
    libs/libpng/pngwutil.c
)

target_compile_definitions(pnglib PRIVATE PNG_INTEL_SSE_OPT=1)

add_executable(ImageSynth)

target_sources(ImageSynth
    PRIVATE
        src/main.cpp
        src/vcv_wavetable/pffft.c
        )
    
target_compile_definitions(ImageSynth
PRIVATE
    _USE_MATH_DEFINES=1
    )    
    
target_compile_options(ImageSynth PRIVATE -mavx2 -mfma -Rpass=loop-vectorize -Rpass-missed=loop-vectorize)

target_link_libraries(ImageSynth
    PRIVATE
        fmt
        ziblib
        pnglib
    PUBLIC
        
)    

add_executable(MultiWaveTest)

target_sources(MultiWaveTest
    PRIVATE src/multiwave.cpp)
    
target_compile_definitions(MultiWaveTest PRIVATE _USE_MATH_DEFINES=1)    
    
target_compile_options(MultiWaveTest PRIVATE -mavx2 -mfma -Rpass=loop-vectorize -Rpass-missed=loop-vectorize)

target_link_libraries(MultiWaveTest PRIVATE fmt ziblib pnglib)    

include(FetchContent)

FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
)

FetchContent_MakeAvailable(glfw)

add_executable(imguitest)

target_sources(imguitest
    PRIVATE 
    src/imguitest.cpp
    libs/imgui/imgui.cpp
    libs/imgui/imgui_draw.cpp
    libs/imgui/imgui_tables.cpp
    libs/imgui/imgui_widgets.cpp

    # Optional demo window
    # ${IMGUI_DIR}/imgui_demo.cpp

    # GLFW + OpenGL3 backends
    libs/imgui/backends/imgui_impl_glfw.cpp
    libs/imgui/backends/imgui_impl_opengl3.cpp
    )
    
target_compile_definitions(imguitest PRIVATE _USE_MATH_DEFINES=1)    
    
target_compile_options(imguitest PRIVATE -mavx2 -mfma -Rpass=loop-vectorize -Rpass-missed=loop-vectorize)

target_link_libraries(imguitest PRIVATE fmt ziblib pnglib glfw
    opengl32)    
