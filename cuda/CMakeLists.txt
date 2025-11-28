find_package(CUDAToolkit REQUIRED)

file(GLOB_RECURSE SRC CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/cuda/src/**.cu")
file(GLOB_RECURSE HEAD CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/cuda/include/**.h"
    "${PROJECT_SOURCE_DIR}/cuda/include/**.cuh")
list(FILTER HEAD EXCLUDE REGEX ".*pch.h$")

target_sources(bfp 
    PRIVATE
        ${SRC}
    PUBLIC
        ${HEAD}
)
target_include_directories(bfp PUBLIC "${PROJECT_SOURCE_DIR}/cuda/include/")
target_precompile_headers(bfp PUBLIC "${PROJECT_SOURCE_DIR}/cuda/include/bfp/cu/pch.h")
set_target_properties(bfp PROPERTIES OUTPUT_NAME ${PROJECT_NAME})
target_link_libraries(bfp PUBLIC 
    CUDA::cublas
    CUDA::cudart
)
set_target_properties(bfp PROPERTIES LINKER_LANGUAGE CUDA)
