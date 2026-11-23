#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-ubuntu:26.04}"
CONTAINER_NAME="dune-fem-doc-ci"
TARGETS="${TARGETS:-tutorial}"
PARALLEL="${DUNECI_PARALLEL:-6}"

if docker inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
    # Check that the existing container is running.
    if [[ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}")" != "true" ]]; then
        echo "Container exists but is not running."
        echo "Start it with:"
        echo "  docker start ${CONTAINER_NAME}"
        exit 1
    fi
fi
echo "=========================================="
echo "Running DUNE tutorial build"
echo "Image: ${IMAGE}"
echo "Targets: ${TARGETS}"
echo "Parallel jobs: ${PARALLEL}"
echo "=========================================="

if ! docker inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
    echo "ERROR: Container not found."
    echo "Run ./setupCI.sh first."
    exit 1
fi

# Synchronize the current local checkout with the container.
echo "Synchronizing checkout..."

tar -cf - . | docker exec -i "${CONTAINER_NAME}" tar -C /tmp/dune-fem-doc -xf -

# Run the tutorial build.
set +e

# remove old dune-py
# docker exec dune-fem-doc-ci rm -rf /duneci/modules/dune-env/.cache/dune-py
# open a shell into the docker container
# docker exec -it dune-fem-doc-ci bash
# kill running python jobs in container
# sudo killall python

docker exec \
    -i \
    -e TARGETS="${TARGETS}" \
    -e PARALLEL="${PARALLEL}" \
    "${CONTAINER_NAME}" \
    bash -s <<'REMOTE'

set -euo pipefail

cd /tmp/dune-fem-doc

source /duneci/modules/dune-env/bin/activate
export PETSC_DIR="$(python -c 'import petsc4py; print(petsc4py.get_config()["PETSC_DIR"])')"
test -f "${PETSC_DIR}/include/petsc.h"
echo "PETSc headers found."

pip list

python -c 'import dune.common ; print(f"RANK: {dune.common.comm.rank}")'

python -m ipykernel install --user --name python3 --display-name "Python 3"
jupyter kernelspec list

export DUNE_CONTROL_PATH="/duneci/modules:/tmp/dune-fem-doc"
export DUNECI_PARALLEL="${PARALLEL}"

export DUNE_CMAKE_FLAGS="-DCMAKE_CXX_FLAGS='-Wall -DNDEBUG -O3' -DCMAKE_VERBOSE_MAKEFILE:BOOL=ON -DDUNE_MAX_TEST_CORES=6 -DCMAKE_DISABLE_FIND_PACKAGE_LATEX=TRUE -DCMAKE_DISABLE_FIND_PACKAGE_Alberta=TRUE -DCMAKE_DISABLE_FIND_PACKAGE_Vc=TRUE -DCMAKE_DISABLE_DOCUMENTATION=TRUE"
export DUNECI_CMAKE_FLAGS="${DUNE_CMAKE_FLAGS}"

export OMPI_MCA_rmaps_base_oversubscribe=1
export OMPI_MCA_mpi_yield_when_idle=1
export OMPI_MCA_btl_base_warn_component_unused=0

# Configure dune-fem-doc and its dependencies.
DUNECONTROL=dunecontrol

if [[ -x bin/dunecontrol ]]; then
    DUNECONTROL=bin/dunecontrol
elif [[ -x /duneci/modules/bin/dunecontrol ]]; then
    DUNECONTROL=/duneci/modules/bin/dunecontrol
fi

echo
echo "=============================================="
echo "Configuring dune-fem-tutorial and dune-fem-doc"
echo "=============================================="

opts="/duneci/dune.opts"

# rm -rf /duneci/modules/dune-fem-tutorial/build-cmake                     #!
# "${DUNECONTROL}" --opts="${opts}" --only=dune-fem-tutorial git pull
# "${DUNECONTROL}" --opts="${opts}" --only=dune-fem-tutorial all

rm -rf build-cmake
# no need to pull - the dune-fem-doc is a copy of the host version
"${DUNECONTROL}" --opts="${opts}" --current all

# Parse requested targets.
read -r -a targets <<< "${TARGETS}"

if [[ ${#targets[@]} -eq 0 ]]; then
    echo "ERROR: No targets specified."
    exit 1
fi

STATUS_DIR="/duneci/modules/dune-fem-tutorial/build-cmake/demos/status"

mkdir -p "${STATUS_DIR}"

echo
echo "=========================================="
echo "Building tutorial targets"
echo "=========================================="

set +e
# cmake --build \
#     /duneci/modules/dune-fem-tutorial/build-cmake \
#     --parallel "${PARALLEL}" \
#     --target "${targets[@]}" -- -k

build_status=$?

set -e

echo
echo "Build exit status: ${build_status}"

# Determine which individual demos completed successfully.
failed_targets=()

if [[ "${targets[0]}" == "tutorial" ]]; then
    # Expand tutorial into the targets listed in tutorial-targets.txt
    while IFS= read -r tutorial_target || [[ -n "$tutorial_target" ]]; do
        # skip empty lines
        [[ -z "$tutorial_target" || "$tutorial_target" =~ ^[[:space:]]*# ]] && continue
        # check if this target failed
        if [[ ! -f "/duneci/modules/dune-fem-tutorial/build-cmake/demos/status/${tutorial_target}.done" ]]; then
          failed_targets+=("$tutorial_target")
        fi
    done < /duneci/modules/dune-fem-tutorial/demos/tutorial-targets.txt
else
    for target in "${targets[@]}"; do
        if [[ ! -f "${STATUS_DIR}/${target}.done" ]]; then
            failed_targets+=("${target}")
        fi
    done
fi

# Collect artifacts even if individual targets failed.
echo
echo "=========================================="
echo "Merging tutorial artifacts"
echo "=========================================="

set +e

cmake --build /tmp/dune-fem-doc/build-cmake --target merge-tutorial

merge_status=$?

set -e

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
echo "/tmp/dune-fem-doc/doc/artifacts"

# Return failure if either building or merging failed.
if [[ ${build_status} -ne 0 || ${merge_status} -ne 0 || ${#failed_targets[@]} -gt 0 ]]; then
    exit 1
fi

echo
echo "All requested targets completed successfully."

REMOTE

build_exit=$?

set -e

# Always attempt to copy generated artifacts back,
# even when the tutorial build failed.
echo
echo "=========================================="
echo "Copying artifacts back to local checkout"
echo "=========================================="

mkdir -p doc

if docker exec "${CONTAINER_NAME}" test -d /tmp/dune-fem-doc/doc/artifacts; then
    docker exec "${CONTAINER_NAME}" \
        tar -C /tmp/dune-fem-doc -cf - doc/artifacts \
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
