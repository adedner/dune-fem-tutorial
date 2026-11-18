# dune-fem-doc

This repository generates the tutorial webpages. The required notebooks and
scripts are stored in `doc/artifacts`; they should be generated in the
`dune-fem-tutorial` repository rather than edited here. See that repository
for details of the workflow.

The high-level reStructuredText (`.rst`) files and Sphinx configuration are
stored directly in `doc` and can be edited here.

This module directly depends only on `dune-common`. After configuration,
`make doc` generates the HTML pages. `dune-fem-tutorial` is an optional
dependency, but it must be found during configuration to use new tutorial
artifacts. If it is found, the `merge-tutorial` target is available and is
run automatically when building `doc`. It merges the artifacts found in
`dune-fem-tutorial` with the existing artifacts before building the webpages.

**Note:** Metadata is stripped after artifacts are copied from
`dune-fem-tutorial` to `dune-fem-doc`, to reduce differences between newly
generated notebooks and their stored versions. This requires `nbstripout`
to be available.

## Updating the artifacts on the remote repository

Start a new pipeline from the GitLab web interface:

<https://gitlab.dune-project.org/dune-fem/dune-fem-doc/-/pipelines/new>

By default, the pipeline builds the full tutorial by running:

```sh
cmake --build dune-fem-tutorial/build-cmake --target tutorial
```

It then collects the generated artifacts and pushes them to a new branch.
A merge request targeting the branch that started the pipeline is created
and configured to auto-merge when the project’s merge requirements are met.

To build only specific targets, set the TARGETS pipeline variable. For
example:

```
TARGETS=crystal dune-corepy
```

**Note**: Generating artifacts through the pipeline helps keep the notebooks
and figures consistent between runs by using a fixed environment. This can
reduce differences caused by settings such as fonts or the Matplotlib
version.

## Required Python Packages
Check `dune.modules` for updates but at the time of writing the following
packages were required:

```
sphinx nbsphinx sphinx-autobuild sphinx_rtd_theme sphinxcontrib-bibtex nbstripout
```
