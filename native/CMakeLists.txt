cmake_minimum_required(VERSION 3.20)
project(any_hair_core LANGUAGES CXX)

if(EMSCRIPTEN)
    message(FATAL_ERROR "This target builds the desktop ABI. Use build_wasm.py for the WASM targets.")
endif()

find_package(Threads REQUIRED)
add_library(any_hair_core SHARED
    src/spatial_and_manifold.cpp
    src/flow_and_features.cpp
    src/geodesic_and_clumps.cpp
    src/strand_root_fitting.cpp
    src/strand_rooting.cpp
    src/precision_edits.cpp
    src/precision_curve_refiner.cpp
    src/precision_postpass.cpp
    src/macro_guides.cpp
    src/gpu_surface_accel_d3d11.cpp
    src/card_geometry.cpp
    src/structural_evidence.cpp
    src/card_v2_common.cpp
    src/card_wlr_field.cpp
    src/card_wlr_fit.cpp
    src/card_wlr_bed.cpp
    src/card_ribbon_locks.cpp
    src/card_anime_v2.cpp
    src/card_vroid_v3.cpp
    src/card_realistic_v2.cpp
    src/card_groom_v2.cpp
    src/facial_hair.cpp
    src/c_api.cpp
)
target_compile_features(any_hair_core PRIVATE cxx_std_20)
target_include_directories(any_hair_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
# Keep the desktop source list in sync with build.py.
target_compile_definitions(any_hair_core PRIVATE MTG_BUILD_DLL MTG_BUILD_CARDS_V2 MTG_WLR_SEPARATE_TU)
target_link_libraries(any_hair_core PRIVATE Threads::Threads)
set_target_properties(any_hair_core PROPERTIES CXX_EXTENSIONS OFF CXX_VISIBILITY_PRESET hidden)
if(APPLE)
    set_target_properties(any_hair_core PROPERTIES
        INSTALL_NAME_DIR "@loader_path"
        BUILD_WITH_INSTALL_NAME_DIR ON
    )
endif()
if(MSVC)
    target_compile_options(any_hair_core PRIVATE /EHsc)
endif()

set(MTG_TBB_ROOT "$ENV{MTG_TBB_ROOT}" CACHE PATH "Optional Windows x64 oneTBB SDK root")
if(MTG_TBB_ROOT)
    if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
        message(FATAL_ERROR "MTG_TBB_ROOT selects the Windows x64 MSVC oneTBB package")
    endif()
    set(tbb_include "${MTG_TBB_ROOT}/include")
    set(tbb_library "${MTG_TBB_ROOT}/lib/intel64/vc14/tbb12.lib")
    set(tbb_runtime "${MTG_TBB_ROOT}/redist/intel64/vc14/tbb12.dll")
    if(NOT EXISTS "${tbb_include}/oneapi/tbb/parallel_for.h" OR
       NOT EXISTS "${tbb_library}" OR NOT EXISTS "${tbb_runtime}")
        message(FATAL_ERROR "MTG_TBB_ROOT has no complete Windows x64 oneTBB SDK")
    endif()
    target_compile_definitions(any_hair_core PRIVATE MTG_USE_TBB)
    target_include_directories(any_hair_core SYSTEM PRIVATE "${tbb_include}")
    target_link_libraries(any_hair_core PRIVATE "${tbb_library}")
    add_custom_command(TARGET any_hair_core POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${tbb_runtime}" "$<TARGET_FILE_DIR:any_hair_core>"
        VERBATIM)
endif()
