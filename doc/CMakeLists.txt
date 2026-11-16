include(DuneSphinxDoc)
add_sphinx_targets(sphinx)

add_subdirectory("_templates")

list(APPEND files
gitlab-formatting.py pandoc-formatting.py svg2pdf.py collapsed_source.py
landlab_descr.rst twophaseflow_descr.rst ddfem_descr.rst
mmesh_descr.rst todo.rst citing.rst index.rst contributions.rst
corepy.rst installation.rst overview.rst parallel.rst
stokes.rst furtherexamples.rst nextsteps.rst furthertopics.rst
inforesources.rst userprojects.rst versions.rst
gridviews_and_adaptivity.rst cpp.rst developers.rst slurmbatchscript.rst
changelog.rst changelog290.rst changelog210.rst changelog212.rst
levelgridview_nb.rst geoview_nb.rst geoview_nb_files scheme_api.rst
.special.rst
dune-python-logo.png _static dune-fempy.bib favicon.ico
)
dune_symlink_to_source_files(FILES ${files})

find_program(TAR_EXECUTABLE tar REQUIRED)

set(DEMO_ARCHIVE "${CMAKE_CURRENT_SOURCE_DIR}/tutorial.tar.gz")
set(DEMO_STAMP "${CMAKE_CURRENT_BINARY_DIR}/.tutorial-extracted")

add_custom_command(
  OUTPUT "${DEMO_STAMP}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory
          "${CMAKE_CURRENT_BINARY_DIR}"
  COMMAND "${TAR_EXECUTABLE}" -xzf "${DEMO_ARCHIVE}" --overwrite
          -C "${CMAKE_CURRENT_BINARY_DIR}"
  COMMAND "${CMAKE_COMMAND}" -E touch "${DEMO_STAMP}"
  DEPENDS "${DEMO_ARCHIVE}"
  VERBATIM
)

add_custom_target(prepare-demo-artifacts
  DEPENDS "${DEMO_STAMP}"
)
add_dependencies(doc prepare-demo-artifacts)


if(NOT DEFINED dune-fem-tutorial_DIR OR
   "${dune-fem-tutorial_DIR}" STREQUAL "")
  message(FATAL_ERROR
    "dune-fem-tutorial_DIR is not set; configure dune-fem-doc with "
    "the dune-fem-tutorial build directory")
endif()

set(MERGE_TUTORIAL_SCRIPT
    "${CMAKE_CURRENT_SOURCE_DIR}/merge-tutorial")

if(NOT EXISTS "${MERGE_TUTORIAL_SCRIPT}")
  message(FATAL_ERROR
    "Cannot find merge-tutorial script: ${MERGE_TUTORIAL_SCRIPT}")
endif()

add_custom_target(merge-tutorial
  COMMAND "${MERGE_TUTORIAL_SCRIPT}" "${dune-fem-tutorial_DIR}"
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  COMMENT "Merging tutorial artifacts into doc/tutorial.tar.gz"
  VERBATIM
)
