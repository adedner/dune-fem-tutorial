#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

pushd "$REPO_ROOT"

IMAGE="${IMAGE:-ubuntu:26.04}"
DOCKER_IMAGE="registry.dune-project.org/docker/ci/${IMAGE}"
CONTAINER_NAME="dune-fem-doc-ci"

TARGETS="${TARGETS:-tutorial}"
PARALLEL="${DUNECI_PARALLEL:-6}"

# This should normally point to the artifact produced by the scheduled
# generate-artifacts-and-cache job.
#
# Override it when testing a different artifact, e.g.
#
#   DOC_ARTIFACT_URL=... ./runCI.sh
#
DOC_ARTIFACT_URL="${DOC_ARTIFACT_URL:-https://gitlab.dune-project.org/api/v4/projects/1259/jobs/artifacts/main/download?job=generate-artifacts-and-cache}"

WORKSPACE="/tmp/dune-fem-tutorial"

echo "=========================================="
echo "Running DUNE tutorial build"
echo "Image: ${DOCKER_IMAGE}"
echo "Targets: ${TARGETS}"
echo "Parallel jobs: ${PARALLEL}"
echo "Cached artifact: ${DOC_ARTIFACT_URL}"
echo "=========================================="


# ----------------------------------------------------------------------
# Start a clean/lightweight CI container
# ----------------------------------------------------------------------

if docker inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
    if [[ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}")" != "true" ]]; then
        echo "Container exists but is not running."
        echo "Start it with:"
        echo "  docker start ${CONTAINER_NAME}"
        exit 1
    fi

    EXISTING_IMAGE=$(docker inspect --format='{{.Config.Image}}' "${CONTAINER_NAME}")

    if [[ "${EXISTING_IMAGE}" != "${DOCKER_IMAGE}" ]]; then
        echo "ERROR: Container uses a different image:"
        echo "  Existing: ${EXISTING_IMAGE}"
        echo "  Requested: ${DOCKER_IMAGE}"
        echo
        echo "Remove the existing container with:"
        echo "  docker rm -f ${CONTAINER_NAME}"
        exit 1
    fi

    echo "Reusing existing container: ${CONTAINER_NAME}"
else
    echo "Creating container..."

    docker run \
        --detach \
        --name "${CONTAINER_NAME}" \
        --entrypoint /bin/bash \
        "${DOCKER_IMAGE}" \
        -c "sleep infinity"
fi


# ----------------------------------------------------------------------
# Make sure the container is cleaned up after the run
# ----------------------------------------------------------------------

cleanup()
{
    echo
    echo "Cleaning cached DUNE environment..."
    docker exec "${CONTAINER_NAME}" rm -rf /duneci/modules || true
}

trap cleanup EXIT


# ----------------------------------------------------------------------
# Synchronize local checkout into the container
# ----------------------------------------------------------------------

echo
echo "=========================================="
echo "Synchronizing checkout"
echo "=========================================="

docker exec "${CONTAINER_NAME}" rm -rf "${WORKSPACE}"
docker exec "${CONTAINER_NAME}" mkdir -p "${WORKSPACE}"

tar -cf - . | \
    docker exec -i "${CONTAINER_NAME}" \
    tar -C "${WORKSPACE}" -xf -


# ----------------------------------------------------------------------
# Download and extract cached DUNE environment
# ----------------------------------------------------------------------

echo
echo "=========================================="
echo "Downloading cached DUNE environment"
echo "=========================================="

docker exec \
    -i \
    -e DOC_ARTIFACT_URL="${DOC_ARTIFACT_URL}" \
    "${CONTAINER_NAME}" \
    bash -s <<'REMOTE'
set -euo pipefail

echo "Artifact URL:"
echo "  ${DOC_ARTIFACT_URL}"

rm -rf /tmp/dune-cached-artifacts.zip
rm -rf /duneci/modules

echo "Downloading artifact..."

curl --location --fail \
    --output /tmp/dune-cached-artifacts.zip \
    "${DOC_ARTIFACT_URL}"

echo "Checking artifact..."

unzip -t /tmp/dune-cached-artifacts.zip >/dev/null

echo "Extracting modules..."

unzip -q /tmp/dune-cached-artifacts.zip -d /duneci

echo "Validating cached environment..."

test -x /duneci/modules/dune-env/bin/python

source /duneci/modules/dune-env/bin/activate

python -c "import dune.fem"

DUNECONTROL=/duneci/bin/dunecontrol
test -x "${DUNECONTROL}"

export DUNECONTROL

export PETSC_DIR="$(python -c 'import petsc4py; print(petsc4py.get_config()["PETSC_DIR"])')"
test -f "${PETSC_DIR}/include/petsc.h"

echo "Cached DUNE environment is valid."
echo "DUNECONTROL=${DUNECONTROL}"
echo "PETSC_DIR=${PETSC_DIR}"
REMOTE


# ----------------------------------------------------------------------
# Run artifact generation
# ----------------------------------------------------------------------

echo
echo "=========================================="
echo "Running DUNE tutorial build"
echo "=========================================="

set +e

docker exec \
    -i \
    -e TARGETS="${TARGETS}" \
    -e PARALLEL="${PARALLEL}" \
    "${CONTAINER_NAME}" \
    bash -s <<'REMOTE'

set -euo pipefail

cd /tmp/dune-fem-tutorial

source /duneci/modules/dune-env/bin/activate

DUNECONTROL=/duneci/bin/dunecontrol

export PETSC_DIR="$(python -c 'import petsc4py; print(petsc4py.get_config()["PETSC_DIR"])')"
test -f "${PETSC_DIR}/include/petsc.h"
echo "PETSc headers found."

pip list

python -c 'import dune.common ; print(f"RANK: {dune.common.comm.rank}")'

python -m ipykernel install \
    --user \
    --name python3 \
    --display-name "Python 3"

jupyter kernelspec list

export DUNE_CONTROL_PATH="/duneci/modules:/tmp/dune-fem-tutorial"
export DUNECI_PARALLEL="${PARALLEL}"

export DUNE_CMAKE_FLAGS="-DCMAKE_CXX_FLAGS='-Wall -DNDEBUG -O3' -DCMAKE_VERBOSE_MAKEFILE:BOOL=ON -DDUNE_MAX_TEST_CORES=6 -DCMAKE_DISABLE_FIND_PACKAGE_LATEX=TRUE -DCMAKE_DISABLE_FIND_PACKAGE_Alberta=TRUE -DCMAKE_DISABLE_FIND_PACKAGE_Vc=TRUE -DCMAKE_DISABLE_DOCUMENTATION=TRUE"
export DUNECI_CMAKE_FLAGS="${DUNE_CMAKE_FLAGS}"

export OMPI_MCA_rmaps_base_oversubscribe=1
export OMPI_MCA_mpi_yield_when_idle=1
export OMPI_MCA_btl_base_warn_component_unused=0

echo
echo "==================================================="
echo "Configuring dune-fem-examples and dune-fem-tutorial"
echo "==================================================="

opts="/duneci/dune.opts"

# The cached modules contain the previous build tree.  Rebuild
# dune-fem-examples from its current sources.
rm -rf /duneci/modules/dune-fem-examples/build-cmake

"${DUNECONTROL}" \
    --opts="${opts}" \
    --only=dune-fem-examples \
    git pull

"${DUNECONTROL}" \
    --opts="${opts}" \
    --only=dune-fem-examples \
    all

# dune-fem-tutorial itself is the checkout copied from the host.
rm -rf build-cmake

"${DUNECONTROL}" \
    --opts="${opts}" \
    --current all


# ----------------------------------------------------------------------
# Parse requested targets
# ----------------------------------------------------------------------

read -r -a targets <<< "${TARGETS}"

if [[ ${#targets[@]} -eq 0 ]]; then
    echo "ERROR: No targets specified."
    exit 1
fi

STATUS_DIR="/duneci/modules/dune-fem-examples/build-cmake/demos/status"

mkdir -p "${STATUS_DIR}"

echo
echo "=========================================="
echo "Building tutorial targets"
echo "=========================================="

set +e

# cmake --build \
#       /duneci/modules/dune-fem-examples/build-cmake \
#       --parallel "${PARALLEL}" \
#       --target "${targets[@]}" -- -k

pushd /duneci/modules/dune-fem-examples/build-cmake
./buildTargets.sh \
    --parallel "${PARALLEL}" \
    --extra-makeflags="-k" \
    "${targets[@]}"
build_status=$?
popd

set -e

echo
echo "Build exit status: ${build_status}"


# ----------------------------------------------------------------------
# Determine failed tutorial targets
# ----------------------------------------------------------------------

failed_targets=()

if [[ "${targets[0]}" == "tutorial" ]]; then

    while IFS= read -r tutorial_target || [[ -n "$tutorial_target" ]]; do

        [[ -z "$tutorial_target" ||
           "$tutorial_target" =~ ^[[:space:]]*# ]] && continue

        if [[ ! -f \
            "/duneci/modules/dune-fem-examples/build-cmake/demos/status/${tutorial_target}.done" ]]
        then
            failed_targets+=("${tutorial_target}")
        fi

    done < /duneci/modules/dune-fem-examples/demos/tutorial-targets.txt

else

    for target in "${targets[@]}"; do
        if [[ ! -f "${STATUS_DIR}/${target}.done" ]]; then
            failed_targets+=("${target}")
        fi
    done

fi


# ----------------------------------------------------------------------
# Merge artifacts
# ----------------------------------------------------------------------

echo
echo "=========================================="
echo "Merging tutorial artifacts"
echo "=========================================="

set +e

cmake --build \
    /tmp/dune-fem-tutorial/build-cmake \
    --target merge-tutorial

merge_status=$?

set -e


# ----------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------

echo
echo "=========================================="
echo "Tutorial build summary"
echo "=========================================="

echo "Requested targets:"
printf '  %s\n' "${targets[@]}"

echo
echo "Failed targets:"

if [[ ${#failed_targets[@]} -eq 0 ]]; then
    echo "  None"
else
    printf '  %s\n' "${failed_targets[@]}"
fi

echo
echo "Build exit status: ${build_status}"
echo "Merge exit status: ${merge_status}"

echo
echo "Artifacts available in:"
echo "/tmp/dune-fem-tutorial/doc/artifacts"


if [[ ${build_status} -ne 0 ||
      ${merge_status} -ne 0 ||
      ${#failed_targets[@]} -gt 0 ]]
then
    exit 1
fi

echo
echo "All requested targets completed successfully."

REMOTE

build_exit=$?

set -e


# ----------------------------------------------------------------------
# Copy generated artifacts back to local checkout
# ----------------------------------------------------------------------

echo
echo "=========================================="
echo "Copying artifacts back to local checkout"
echo "=========================================="

mkdir -p doc

if docker exec "${CONTAINER_NAME}" \
       test -d /tmp/dune-fem-tutorial/doc/artifacts
then

    docker exec "${CONTAINER_NAME}" \
        tar -C /tmp/dune-fem-tutorial -cf - doc/artifacts \
        | tar -C . -xf -

    echo "Artifacts copied to ./doc/artifacts"

else

    echo "WARNING: No artifact directory found."

fi


echo
echo "=========================================="
echo "Local CI run finished"
echo "=========================================="

if [[ ${build_exit} -ne 0 ]]; then
    echo "WARNING: Some tutorial targets failed."
    echo "Check the build output above."
    exit "${build_exit}"
fi

echo "All targets completed successfully."
echo "New artifacts stored in $REPO_ROOT."

popd
