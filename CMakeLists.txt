cmake_minimum_required(VERSION 3.20)

project(dphpc-bfp)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED true)

# --- Sphinx ---
find_program(SPHINX_BUILD sphinx-build)

if (SPHINX_BUILD)
    message(STATUS "Sphinx found: ${SPHINX_BUILD}")

    add_custom_target(readTheDocs
        COMMAND ${SPHINX_BUILD} -b html
                ${CMAKE_SOURCE_DIR}/docs/
                ${CMAKE_BINARY_DIR}/docs/readTheDocs
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
        COMMENT "Generating Sphinx (readTheDocs) documentation"
        VERBATIM
    )
else()
    message(STATUS "Sphinx not found — 'readTheDocs' target will not be available.")
endif()
