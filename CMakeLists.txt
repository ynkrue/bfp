cmake_minimum_required(VERSION 3.20)

project(block-float CXX)

set(CMAKE_CXX_STANDARD 23)
# turn off annoying cuda terminate warnings (i dont know if these are reasonable)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-terminate")
# for my beloved arm user
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=core-avx2")
endif()

find_package(BLAS REQUIRED)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found: ${OpenMP_CXX_FLAGS}")
else()
    message(WARNING "OpenMP not found. Parallel code will not be compiled with threading.")
endif()

option(BFP_USE_CUDA "Enable CUDA support" ON)
if (BFP_USE_CUDA)
    enable_language(CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 90)
    endif()
    add_compile_definitions(BFP_CUDA_ENABLED=1)
    set(CMAKE_CUDA_HOST_COMPILER ${CMAKE_CXX_COMPILER})
else()
    add_compile_definitions(BFP_CUDA_ENABLED=0)
endif()

file(GLOB_RECURSE SRC CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/**.cpp")
list(FILTER SRC EXCLUDE REGEX "bench_dot\\.cpp$")
list(FILTER SRC EXCLUDE REGEX "dot_profile\\.cpp$")
file(GLOB_RECURSE HEAD CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/include/**.h")
list(FILTER HEAD EXCLUDE REGEX ".*pch.h$")

add_library(bfp STATIC)
target_sources(bfp 
    PRIVATE
        ${SRC}
    PUBLIC
        ${HEAD}
)
target_include_directories(bfp PUBLIC "${PROJECT_SOURCE_DIR}/include/")
target_precompile_headers(bfp PUBLIC "${PROJECT_SOURCE_DIR}/include/bfp/pch.h")
set_target_properties(bfp PROPERTIES OUTPUT_NAME ${PROJECT_NAME})
target_link_libraries(bfp PUBLIC ${BLAS_LIBRARIES})
if(OpenMP_CXX_FOUND)
    target_link_libraries(bfp PUBLIC OpenMP::OpenMP_CXX)
endif()
set_target_properties(bfp PROPERTIES LINKER_LANGUAGE CXX)

if (BFP_USE_CUDA)
    add_subdirectory(cuda)
endif()

add_subdirectory(test)

option(BFP_DOT_DEBUG "Enable FP8 dot benchmark target with CUDA profiling info" OFF)
if (BFP_DOT_DEBUG)
    add_executable(bench_dot "${PROJECT_SOURCE_DIR}/src/bench_dot.cpp")
    target_link_libraries(bench_dot PRIVATE bfp)
    add_executable(dot_profile "${PROJECT_SOURCE_DIR}/src/dot_profile.cpp")
    target_link_libraries(dot_profile PRIVATE bfp)
    if (BFP_USE_CUDA)
        foreach(target bench_dot dot_profile)
            target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/cuda/include")
        endforeach()
        target_compile_options(bfp PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>)
    endif()
endif()

# --- Doxygen ---
find_package(Doxygen QUIET)

if (DOXYGEN_FOUND)
    message(STATUS "Doxygen found: ${DOXYGEN_EXECUTABLE}")

    set(DOXYGEN_IN ${CMAKE_SOURCE_DIR}/Doxyfile.in)
    set(DOXYGEN_OUT ${CMAKE_BINARY_DIR}/Doxyfile)

    configure_file(${DOXYGEN_IN} ${DOXYGEN_OUT} @ONLY)

    add_custom_target(doxygen
        COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYGEN_OUT}
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
        COMMENT "Generating Doxygen documentation in ${DOXYGEN_OUTPUT_DIR}"
        VERBATIM
    )
else()
    message(STATUS "Doxygen not found — 'doxygen' target will not be available.")
endif()

find_program(PYTHON3 python3)

if(PYTHON3)
    set(VENV_DIR ${CMAKE_BINARY_DIR}/py-env)
    set(VENV_STAMP ${CMAKE_BINARY_DIR}/py-env/.installed)

    add_custom_command(
        OUTPUT ${VENV_STAMP}
        DEPENDS ${CMAKE_SOURCE_DIR}/docs/requirements.txt
        COMMAND ${PYTHON3} -m venv ${VENV_DIR}
        COMMAND ${VENV_DIR}/bin/pip install --upgrade pip
        COMMAND ${VENV_DIR}/bin/pip install -r ${CMAKE_SOURCE_DIR}/docs/requirements.txt
        COMMAND ${CMAKE_COMMAND} -E touch ${VENV_STAMP}
        COMMENT "Creating/updating Python virtual environment"
        VERBATIM
    )

    add_custom_target(venv ALL
        DEPENDS ${VENV_STAMP}
    )

else()
    message(STATUS "Python3 not found — 'venv' target will not be available.")
endif()

if (TARGET venv)
    # --- Sphinx ---
    add_custom_target(readTheDocs
        DEPENDS venv
        COMMAND ${VENV_DIR}/bin/sphinx-build -b html
                ${CMAKE_SOURCE_DIR}/docs/
                ${CMAKE_BINARY_DIR}/docs/readTheDocs
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
        COMMENT "Generating Sphinx (readTheDocs) documentation"
        VERBATIM
    )
else()
    message(STATUS "'venv' target not found — 'readTheDocs' target will not be available.")
endif()
