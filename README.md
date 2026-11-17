# dune-fem-doc

Repository to generate the tutorial webpages. The required notebooks and
scripts are stored in `doc/artifacts`. Those files should not be edited
here but generated in the `dune-fem-tutorial` repository. Details of the
workflow are given there. High level `rst` files and setup options for
sphinx are stored in `doc` directly and can be edited here.

This module only depends on `dune-common` directly. After configuration
`make doc` will generate the html pages. `dune-fem-tutorial` is a suggested
dependency and must be found during configuration if new tutorial artifacts
are to be used. If `dune-fem-tutorial` was found the additional target
`merge-tutorial` is available. This will be called automatically when
invoking `make doc`. So if `dune-fem-tutorial` is found `make doc` will
automatically first merge the artifacts found there with the existing ones
and build the webpages.

**Note**: metadata is stripped after copying the artifacts from
`dune-fem-tutorial` to `dune-fem-doc` to reduce differences between newly
gnerated notebooks and their stored versions. This requires `nbstripout` to
be available.

## Required Python Packages
Check `dune.modules` for updates but at the time of writing the following
packages were needed:

```
sphinx nbsphinx sphinx-autobuild sphinx_rtd_theme sphinxcontrib-bibtex nbstripout
```
