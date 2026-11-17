include(DuneSphinxDoc)
add_sphinx_targets(sphinx)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_subdirectory("_templates")

list(APPEND files
gitlab-formatting.py pandoc-formatting.py svg2pdf.py collapsed_source.py
landlab_descr.rst twophaseflow_descr.rst ddfem_descr.rst
mmesh_descr.rst todo.rst citing.rst index.rst contributions.rst
corepy.rst installation.rst overview.rst parallel.rst
stokes.rst furtherexamples.rst nextsteps.rst furthertopics.rst
inforesources.rst userprojects.rst versions.rst scheme_api.rst .special.rst
gridviews_and_adaptivity.rst cpp.rst developers.rst slurmbatchscript.rst
changelog.rst changelog290.rst changelog210.rst changelog212.rst
dune-python-logo.png dune-fempy.bib favicon.ico mcf.gif
)
dune_symlink_to_source_files(FILES ${files})
file(COPY _static DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")

set(TUTORIAL_ARTIFACTS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/artifacts")

add_custom_target(stage-tutorial-artifacts
  COMMAND "${CMAKE_COMMAND}" -E copy_directory
          "${TUTORIAL_ARTIFACTS_DIR}"
          "${CMAKE_CURRENT_BINARY_DIR}"
  VERBATIM
)

if(NOT DEFINED dune-fem-tutorial_DIR OR
   "${dune-fem-tutorial_DIR}" STREQUAL "")
   set(HAVE_tutorial FALSE)
  message(WARNING
    "dune-fem-tutorial_DIR is not set; configure dune-fem-doc with "
    "the dune-fem-tutorial build directory")
else()
   set(HAVE_tutorial TRUE)
endif()

if(HAVE_tutorial)

  set(TUTORIAL_ARTIFACTS_FILE "${dune-fem-tutorial_DIR}/tutorial-artifacts.txt")
  if(NOT EXISTS "${TUTORIAL_ARTIFACTS_FILE}")
    message(FATAL_ERROR
      "Tutorial artifact manifest not found: ${TUTORIAL_ARTIFACTS_FILE}. "
      "Configure dune-fem-tutorial first.")
  endif()

  file(STRINGS "${TUTORIAL_ARTIFACTS_FILE}" TUTORIAL_ARTIFACTS)

  # check for unintended duplicates
  foreach(artifact IN LISTS TUTORIAL_ARTIFACTS)
    list(FIND files "${artifact}" index)
    if(NOT index EQUAL -1)
      message(FATAL_ERROR
        "Tutorial artifact '${artifact}' is also listed in doc files")
    endif()
  endforeach()

  set(COPY_TUTORIAL_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/copy_tutorial_artifacts.py")
  if(NOT EXISTS "${COPY_TUTORIAL_SCRIPT}")
    message(FATAL_ERROR
      "Cannot find copy tutorial artifacts script: ${COPY_TUTORIAL_SCRIPT}")
  endif()

  set(TUTORIAL_ARTIFACTS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/artifacts")

  add_custom_target(merge-tutorial
    COMMAND "${Python3_EXECUTABLE}"
            "${COPY_TUTORIAL_SCRIPT}"
            --source "${dune-fem-tutorial_DIR}/demos"
            --destination "${TUTORIAL_ARTIFACTS_DIR}"
            ${TUTORIAL_ARTIFACTS}
    VERBATIM
  )

  # Populate doc/artifacts before staging its contents into bdir/doc
  # So with this line `make doc` automatically updates the artifacts from
  # dune-fem-tutorial
  add_dependencies(stage-tutorial-artifacts merge-tutorial)

endif()

# Stage the artifacts before Sphinx reads the documentation.
add_dependencies(sphinx_doc_html stage-tutorial-artifacts)
