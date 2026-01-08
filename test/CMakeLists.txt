include(FetchContent)

if (TARGET GTest::gtest_main)
    message(STATUS "Using existing GoogleTest")
else()
    find_package(GTest QUIET)

    if (GTest_FOUND)
        message(STATUS "Using system GoogleTest")
    else ()
        message(STATUS "Downloading GoogleTest")
        FetchContent_Declare(
                GTest
                GIT_REPOSITORY https://github.com/google/googletest.git
                GIT_TAG  v1.15.2
        )

        FetchContent_MakeAvailable(GTest)
    endif()
endif()

if (TARGET benchmark::benchmark)
    message(STATUS "Using existing google benchmark")
else()
    find_package(benchmark QUIET)
    
    if (benchmark_FOUND)
        message(STATUS "Using system google benchmark")
    else ()
        message(STATUS "Downloading google benchmark")
        FetchContent_Declare(
                benchmark
                GIT_REPOSITORY https://github.com/google/benchmark.git
                GIT_TAG  v1.9.0
        )

        FetchContent_MakeAvailable(benchmark)
    endif()
endif()

set(RC_ENABLE_GTEST ON CACHE BOOL "Enable RapidCheck GTest integration" FORCE)

if(TARGET rapidcheck)
    message(STATUS "Using existing rapidcheck target")
else()
    find_package(RapidCheck QUIET)

    if(RapidCheck_FOUND)
        message(STATUS "Using system RapidCheck")
    else()
        message(STATUS "Downloading RapidCheck")
        include(FetchContent)
        FetchContent_Declare(
            rapidcheck
            GIT_REPOSITORY https://github.com/emil-e/rapidcheck.git
            GIT_TAG ff6af6fc683159deb51c543b065eba14dfcf329b
        )


        FetchContent_MakeAvailable(rapidcheck)
    endif()
endif()

if(NOT TARGET rapidcheck)
    message(FATAL_ERROR "Failed to create target 'rapidcheck'")
endif()

# Gather all test and benchmark sources. Interface target shares them with the executables.
# Gather all test and benchmark sources
file(GLOB_RECURSE TEST_CPP_SRC CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/**.cpp")

# Exclude CG error easssurement
list(FILTER TEST_CPP_SRC EXCLUDE REGEX "ConjugateGradientError\\.cpp$")

set(TEST_SRC ${TEST_CPP_SRC})

if (BFP_USE_CUDA)
    file(GLOB_RECURSE TEST_CUDA_SRC CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/**.cu")
    list(APPEND TEST_SRC ${TEST_CUDA_SRC})
endif()
file(GLOB_RECURSE TEST_HEAD CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/**.h")
list(FILTER TEST_HEAD EXCLUDE REGEX ".*pch.h$")

set(TESTS_NAME "lib${PROJECT_NAME}-test")
add_library(${TESTS_NAME} INTERFACE)
set_target_properties(${TESTS_NAME} PROPERTIES OUTPUT_NAME ${TESTS_NAME})
target_sources(${TESTS_NAME}
    INTERFACE
        ${TEST_SRC} 
        ${TEST_HEAD} 
        "${PROJECT_SOURCE_DIR}/include"
)

target_precompile_headers(${TESTS_NAME} INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/pch.h")
target_link_libraries(${TESTS_NAME} INTERFACE 
    bfp
    GTest::gtest_main 
    GTest::gmock
    benchmark::benchmark
    rapidcheck
    rapidcheck_gtest
)
target_include_directories(${TESTS_NAME} INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

add_executable("bfp-test")
target_link_libraries("bfp-test" PUBLIC 
    ${TESTS_NAME}
)
# Ensure the test sees CUDA headers
target_include_directories("bfp-test" PRIVATE
    "${PROJECT_SOURCE_DIR}/cuda/include"
)

add_executable("bfp-bench")
target_link_libraries("bfp-bench" PUBLIC 
    ${TESTS_NAME}
    benchmark::benchmark_main
)

include(GoogleTest)
# Use gtest_add_tests instead of gtest_discover_tests to avoid running
# the executable at build time (which would fail if CUDA driver is incompatible)
gtest_add_tests(TARGET "bfp-test")

enable_testing()

add_executable(bfp-exp-cg
    ConjugateGradientError.cpp
)

target_link_libraries(bfp-exp-cg PRIVATE
    bfp
)

if (BFP_USE_CUDA)
    target_include_directories(bfp-exp-cg PRIVATE
        "${PROJECT_SOURCE_DIR}/cuda/include"
    )
    target_compile_definitions(bfp-exp-cg PRIVATE BFP_CUDA_ENABLED=1)
endif()

add_executable(bfp-exp-err
    TensorError.cpp
)

target_link_libraries(bfp-exp-err PRIVATE
    bfp
)

if (BFP_USE_CUDA)
    target_include_directories(bfp-exp-err PRIVATE
        "${PROJECT_SOURCE_DIR}/cuda/include"
    )
    target_compile_definitions(bfp-exp-err PRIVATE BFP_CUDA_ENABLED=1)
endif()
