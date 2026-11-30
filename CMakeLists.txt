cmake_minimum_required(VERSION 3.16)

project(dune-fem-tutorial CXX)

if(NOT (dune-common_DIR OR dune-common_ROOT OR "${CMAKE_PREFIX_PATH}" MATCHES ".*dune-common.*"))
  string(REPLACE  ${CMAKE_PROJECT_NAME} dune-common dune-common_DIR ${PROJECT_BINARY_DIR})
endif()

find_package(dune-common REQUIRED)
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/modules" ${dune-common_MODULE_PATH})

include(DuneMacros)

dune_project()
dune_enable_all_packages()

set(DUNE_PYTHONBINDINGS_REQUIRED TRUE)

dune_python_configure_bindings(
  PATH "."
)
# include(DuneDoc)

add_subdirectory("doc")

finalize_dune_project()
