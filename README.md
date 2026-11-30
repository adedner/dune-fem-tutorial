# dune-fem-tutorial

This repository generates the tutorial webpages. The required notebooks and
scripts are stored in `doc/artifacts`; they should be generated in the
`dune-fem-examples` repository rather than edited here. See that repository
for details of the workflow.

The high-level reStructuredText (`.rst`) files and Sphinx configuration are
stored directly in `doc` and can be edited here.

This module directly depends only on `dune-common`. After configuration,
`make doc` generates the HTML pages. `dune-fem-examples` is an optional
dependency, but it must be found during configuration to use new tutorial
artifacts. If it is found, the `merge-tutorial` target is available and is
run automatically when building `doc`. It merges the artifacts found in
`dune-fem-examples` with the existing artifacts before building the webpages.

**Note:** Metadata is stripped after artifacts are copied from
`dune-fem-examples` to `dune-fem-tutorial`, to reduce differences between newly
generated notebooks and their stored versions. This requires `nbstripout`
to be available.

## Automatic CI pipelines

A push to `main` will trigger a pipeline that does spell checking and runs `make doc`
in a minimal environment. Sphinx warnings are collected and reported on using junit.
A daily scheduled pipeline is run generating the tutorial artifacts for a number of notebooks
so that each week all notebooks are rebuild once.

## Updating the artifacts on the remote repository

Start a new pipeline from the GitLab web interface:

<https://gitlab.dune-project.org/dune-fem/dune-fem-tutorial/-/pipelines/new>

By default, the pipeline builds the full tutorial by running:

```sh
cmake --build dune-fem-examples/build-cmake --target tutorial
```

It then collects the generated artifacts and pushes them to a new branch.
A merge request targeting the branch that started the pipeline is created
and configured to auto-merge when the project’s merge requirements are met.

To build only specific targets there is a `manual-targets` drop down menu
that allows to select multiple targets to build. This list is maintained
separately from the `tutorial-targets.txt` list in `dune-fem-examples` and
does not contain all targets. To test targets added to
`tutorial-targets.txt` but not available in the `manual-targets` drop down
one can add additional targets as a space separated list by setting the
`TARGETS` pipeline variable. For example:

```
TARGETS=crystal dune-corepy
```

**Note**: Generating artifacts through the pipeline helps keep the notebooks
and figures consistent between runs by using a fixed environment. This can
reduce differences caused by settings such as fonts or the `Matplotlib`
version. There are still some non deterministic inlined plots but mostly
the current setup generates reproducible notebooks.

## Verifying notebooks

In the CI output cells in notebook artifacts are checked against output
form previous runs. This is explained in some detail in `dune-fem-examples`.
A failed check will lead to a failure of the pipeline and if new artifacts
were generated the resulting merge request will remain open for inspection.
If the new output is to new ground truth, then the json files used to store
the last run output need to be updated. This can either be done by removing
the json file of the notebook in `doc/checks` or by locally running the
`verify_notebooks.py` script in the checked out MR. For example to update the
check data for the notebooks `concepts_nb.ipynb` and `dune-fempy.ipynb` run
```
python ci/verify_notebooks.py update --targets concepts dune-fempy
```
**Note:** update works with the files under `doc/artifacts` so does not
reproduce any artifacts. Make sure you are working with the correct version
of the notebooks!


To locally check that notebooks are still accurate run
```
python ci/verify_notebooks.py check --targets concepts dune-fempy
```
**Note:** check adds new entries and removes unused ones - it does not
  change existing ones. So it can change the existing json files, e.g.,
  `doc/checks/concepts_check.json`.

**Note:** if no target is provided all notebooks in `doc/artifcts` with be
  checked/updated.

## Generating artifacts in CI environment locally

There are two scripts provided that make is possible to generate tutorial
artifacts locally within the CI container environment. To setup everything
run
```
IMAGE=ubuntu:26.04 ./setupCI.sh
```
This will setup up a docker container and install the relevant Dune and
Python packages using the gitlab registry (see the Section at the end of
this document). This step should only be required once as long as the
underlying packages do not change.

To now construct new artifacts for the `crystal` section run
```
IMAGE=ubuntu:26.04 TARGETS=crystal ./runCI.sh
```
within the root of your local cloned `dune-fem-tutorial` repository.  This will

1. copy the current state of the local `dune-fem-tutorial` repository (without the build directory)
2. call pull in the container local `dune-fem-examples`
3. repository (the other modules are not updated)
4. build the artifacts for the targets provided (default is all artifacts if no TARGETS is set)
5. generated artifacts are copied into `doc/artifacts` on the host

## Python Packages needed in the CI pipeline

The Python packages needed to run the tutorial scripts and the webpages have to be
uploaded to the package registry of this project. The current list used is stored in
`ci/reqCI.txt`. Currently versions used for the two ubuntu images (24.04 and 26.04) have
been uploaded. Upload packages packages for a container available on the
Dune gitlab server can be uploaded using the `rebuild-packages.sh` script.
For example packages for the `ubuntu 26.04` image were uploaded using:

```
IMAGE=ubuntu:26.04 GITLAB_TOKEN=... ./rebuild-packages.sh
```

The token should at least have registry write access. This will download a
compatible set of Python packages suitable for the Python version from the
`ubuntu 26.04` container and upload those to the registry using the provided
token.

**Note:** the script uploads wheels for the source packages, e.g., petsc.
This speeds up pipeline deployment considerably (but `rebuild-packages`
runs slower). A consequence of this could be that using another container
with the same Python version could lead to problems since the wheel could
not distinguish these cases. So one should be a bit careful which
containers are used.

## Required Python Packages

Check `dune.modules` for updates but at the time of writing the following
packages were required to build the webpages and handle the artifacts:

```
sphinx nbsphinx sphinx-autobuild sphinx_rtd_theme sphinxcontrib-bibtex nbstripout
```
