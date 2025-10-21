cmake_minimum_required(VERSION 3.20)

project(dphpc-bfp)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED true)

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


