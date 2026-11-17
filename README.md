# dune-fem-doc

Repositroy to generate the tutorial webpages. The required notebooks and
scripts are stored in `doc/artifacts`. Those files should not be edited
here but generated in the `dune-fem-tutorial` repository. Details of the
workflow are given there. High level rst files and setup options for
sphinx are stored in `doc` directly and can be edited here.

This module only depends on `dune-common` directly. After configuration
`make doc` will generate the html pages. `dune-fem-tutorial` is a suggested
dependency and must be found during configuration if new tutorial artifacts
are to be used. If `dune-fem-tutorial` was found the additional target
`copy-tutorial-artifacts` is available.
