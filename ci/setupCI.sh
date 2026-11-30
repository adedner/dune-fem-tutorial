#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

pushd "$REPO_ROOT"

IMAGE="${IMAGE:-ubuntu:26.04}"
DOCKER_IMAGE="registry.dune-project.org/docker/ci/${IMAGE}"
CONTAINER_NAME="dune-fem-doc-ci"

echo "=========================================="
echo "Setting up DUNE CI environment"
echo "Image: ${DOCKER_IMAGE}"
echo "=========================================="

if docker inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
    # Check that the existing container is running.
    if [[ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}")" != "true" ]]; then
        echo "Container exists but is not running."
        echo "Start it with:"
        echo "  docker start ${CONTAINER_NAME}"
        exit 1
    fi

    EXISTING_IMAGE=$(docker inspect --format='{{.Config.Image}}' "${CONTAINER_NAME}")

    if [[ "${EXISTING_IMAGE}" != "${DOCKER_IMAGE}" ]]; then
        echo "Image changed: ${EXISTING_IMAGE} -> ${DOCKER_IMAGE}"
        echo "Existing container cannot be reused."
        echo "You can either remove it:"
        echo "  docker rm -f ${CONTAINER_NAME}"
        echo "Or rename it to preserve it:"
        echo "  docker rename ${CONTAINER_NAME} ${CONTAINER_NAME}-old"
        exit 1
    else
        echo "Reusing existing container: ${CONTAINER_NAME}"
        docker exec "${CONTAINER_NAME}" rm -rf /duneci/modules
        docker exec "${CONTAINER_NAME}" rm -rf /duneci/install/log
        docker exec "${CONTAINER_NAME}" rm -rf /tmp/dune-fem-tutorial
    fi
else
    echo "Creating new container..."
    docker run \
        --detach \
        --name "${CONTAINER_NAME}" \
        --entrypoint /bin/bash \
        "${DOCKER_IMAGE}" \
        -c "sleep infinity"
fi

# Create workspace as the container's default user.
WORKSPACE="/tmp/dune-fem-tutorial"
docker exec "${CONTAINER_NAME}" mkdir -p "${WORKSPACE}"

# Copy the local checkout into the container.
echo "Copying dune-fem-tutorial checkout..."

tar -cf - . | docker exec -i "${CONTAINER_NAME}" tar -C /tmp/dune-fem-tutorial -xf -

# Initialize the environment and install Python requirements.
docker exec -i "${CONTAINER_NAME}" bash -s <<'REMOTE' 2>&1 | tee setupCI.log
set -euo pipefail
trap 'echo "ERROR: Setup failed at line ${LINENO}"' ERR

cd /tmp/dune-fem-tutorial

echo "Initializing DUNE CI environment..."
source /duneci/bin/duneci-init-job

mkdir -p /duneci/modules

python3 -m venv --system-site-packages /duneci/modules/dune-env
source /duneci/modules/dune-env/bin/activate

echo "Installing Python requirements..."

python -m pip install -vv \
    --index-url "https://gitlab.dune-project.org/api/v4/projects/1259/packages/pypi/simple" \
    --no-build-isolation --upgrade -r reqCI.txt

# Determine PETSc installation from petsc4py's PETSc dependency.
export PETSC_DIR="$(python -c 'import petsc4py; print(petsc4py.get_config()["PETSC_DIR"])')"
test -f "${PETSC_DIR}/include/petsc.h"
echo "PETSc headers found."

export DUNE_CONTROL_PATH="/duneci/modules:/tmp/dune-fem-tutorial"
export DUNECI_TEST_INSTALL=1

export DUNE_CMAKE_FLAGS="-DCMAKE_CXX_FLAGS='-Wall -DNDEBUG -O3' -DCMAKE_VERBOSE_MAKEFILE:BOOL=ON -DDUNE_MAX_TEST_CORES=6 -DCMAKE_DISABLE_FIND_PACKAGE_LATEX=TRUE -DCMAKE_DISABLE_FIND_PACKAGE_Alberta=TRUE -DCMAKE_DISABLE_FIND_PACKAGE_Vc=TRUE -DCMAKE_DISABLE_DOCUMENTATION=TRUE"
export DUNECI_CMAKE_FLAGS="${DUNE_CMAKE_FLAGS}"

echo
echo "Installing DUNE modules..."

duneci-install-module https://gitlab.dune-project.org/core/dune-common.git
duneci-install-module https://gitlab.dune-project.org/core/dune-geometry.git
duneci-install-module https://gitlab.dune-project.org/core/dune-grid.git
duneci-install-module https://gitlab.dune-project.org/core/dune-istl.git
duneci-install-module https://gitlab.dune-project.org/core/dune-localfunctions.git
duneci-install-module https://gitlab.dune-project.org/extensions/dune-alugrid.git
duneci-install-module https://gitlab.dune-project.org/extensions/dune-polygongrid.git
duneci-install-module https://gitlab.dune-project.org/extensions/dune-mmesh.git
duneci-install-module https://gitlab.dune-project.org/dune-fem/dune-fem.git
duneci-install-module https://gitlab.dune-project.org/dune-fem/dune-fem-dg.git
duneci-install-module https://gitlab.dune-project.org/dune-fem/dune-vem.git
duneci-install-module https://gitlab.dune-project.org/dune-fem/dune-fem-examples.git

echo
echo "Python environment:"
python --version
pip list

echo
echo "DUNE CI environment setup complete."
REMOTE

echo
echo "=========================================="
echo "Setup complete!"
echo "Container: ${CONTAINER_NAME}"
echo "=========================================="
echo
echo "You can now run:"
echo "IMAGE=${IMAGE} TARGETS=tutorial $REPO_ROOT/ci/runCI.sh"

popd
