#!/usr/bin/env bash
set -Eeuo pipefail

GITLAB_URL="${GITLAB_URL:-https://gitlab.dune-project.org}"
PROJECT_ID="${PROJECT_ID:-1259}"
DELETE_EXISTING_PYPI="${DELETE_EXISTING_PYPI:-0}"
IMAGE="${IMAGE:-ubuntu:24.04}"

# On the host, rerun this script inside the selected DUNE CI image.
if [[ "${IN_REBUILD_CONTAINER:-0}" != "1" ]]; then
  : "${GITLAB_TOKEN:?Set GITLAB_TOKEN to a GitLab API token}"
  command -v docker >/dev/null || {
    echo "Docker is required to run this script in an image." >&2
    exit 1
  }

  project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  docker_image="registry.dune-project.org/docker/ci/${IMAGE}"

  exec docker run --rm \
    --volume "$project_dir:/work" \
    --workdir /work \
    --env IN_REBUILD_CONTAINER=1 \
    --env GITLAB_TOKEN \
    --env "GITLAB_URL=$GITLAB_URL" \
    --env "PROJECT_ID=$PROJECT_ID" \
    --env "DELETE_EXISTING_PYPI=$DELETE_EXISTING_PYPI" \
    --env "REQ_FILE=${REQ_FILE:-/work/reqCI.txt}" \
    "$docker_image" \
    bash "/work/$(basename "${BASH_SOURCE[0]}")"
fi

# The rest of the script runs inside the container.
: "${GITLAB_TOKEN:?Set GITLAB_TOKEN to a GitLab API token}"

PYTHON_COMMANDS=(python3)

REQ_FILE="${REQ_FILE:-$PWD/ci/reqCI.txt}"
if [[ ! -f "$REQ_FILE" ]]; then
  echo "Requirements file not found: $REQ_FILE" >&2
  exit 1
fi

json_length() {
  python3 -c 'import json, sys; print(len(json.load(sys.stdin)))'
}
json_values() {
  local key="$1"
  python3 -c \
    'import json, sys; key=sys.argv[1]; data=json.load(sys.stdin); print("\n".join(str(item[key]) for item in data))' \
    "$key"
}

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

mkdir -p "$tmpdir/downloads"

# Download once per target interpreter. Using each real interpreter avoids
# cross-version wheel-tag assumptions and allows pip to resolve dependencies
# for that Python version.
for py in "${PYTHON_COMMANDS[@]}"; do
  command -v "$py" >/dev/null || {
    echo "Python interpreter not found: $py" >&2
    exit 1
  }

  rm -rf "$tmpdir/venv"
  "$py" -m venv "$tmpdir/venv"
  "$tmpdir/venv/bin/python" -m pip install --upgrade pip
  # patchelf is needed to build the petsc wheel and is missing from the container
  "$tmpdir/venv/bin/python" -m pip install patchelf

  if [[ ! -x "$tmpdir/venv/bin/patchelf" ]]; then
    echo "patchelf executable not found in the virtual environment" >&2
    exit 1
  fi

  PATH="$tmpdir/venv/bin:$PATH" \
    "$tmpdir/venv/bin/python" -m pip wheel \
      --extra-index-url "$GITLAB_URL/api/v4/projects/$PROJECT_ID/packages/pypi/simple" \
      --wheel-dir "$tmpdir/downloads" \
      -r "$REQ_FILE"
done


###############################################

shopt -s nullglob
files=("$tmpdir"/downloads/*)
if ((${#files[@]} == 0)); then
  echo "No packages were downloaded." >&2
  exit 1
fi

if [[ "$DELETE_EXISTING_PYPI" == "1" ]]; then
  echo "Deleting all PyPI packages in project $PROJECT_ID..." >&2
  page=1

  while :; do
    response="$(
      curl --fail --silent --show-error \
        --header "PRIVATE-TOKEN: $GITLAB_TOKEN" \
        "$GITLAB_URL/api/v4/projects/$PROJECT_ID/packages?package_type=pypi&per_page=100&page=$page"
    )"

    count="$(json_length <<<"$response")"
    (( count == 0 )) && break

    while IFS= read -r package_id; do
      curl --fail --silent --show-error \
        --request DELETE \
        --header "PRIVATE-TOKEN: $GITLAB_TOKEN" \
        "$GITLAB_URL/api/v4/projects/$PROJECT_ID/packages/$package_id" \
        >/dev/null
      echo "Deleted package ID $package_id" >&2
    done < <(json_values id <<<"$response")

    ((page += 1))
  done
fi

export TWINE_USERNAME="__token__"
export TWINE_PASSWORD="$GITLAB_TOKEN"

python3 -m venv "$tmpdir/upload-venv"

"$tmpdir/upload-venv/bin/python" -m pip install --upgrade pip
"$tmpdir/upload-venv/bin/python" -m pip install --upgrade 'twine>=7.0.0'


check_files=()
for file in "${files[@]}"; do
  # case "$(basename "$file")" in
  #   ply-3.11-*) continue ;;
  # esac
  check_files+=("$file")
done

echo "CHECKING FILE LIST (without ply)"
"$tmpdir/upload-venv/bin/python" -m twine check "${check_files[@]}"

echo "UPLOADING...."
# avoid duplicate file upload which leads to issue with newer version of twine
api="$GITLAB_URL/api/v4/projects/$PROJECT_ID"
existing_file_names="$tmpdir/existing-file-names.txt"
: > "$existing_file_names"

page=1
while :; do
  packages="$(
    curl --fail --silent --show-error \
      --header "PRIVATE-TOKEN: $GITLAB_TOKEN" \
      "$api/packages?package_type=pypi&per_page=100&page=$page"
  )"

  count="$(json_length <<<"$packages")"
  (( count == 0 )) && break

  while IFS= read -r package_id; do
    files_page=1
    while :; do
      package_files="$(
        curl --fail --silent --show-error \
          --header "PRIVATE-TOKEN: $GITLAB_TOKEN" \
          "$api/packages/$package_id/package_files?per_page=100&page=$files_page"
      )"

      file_count="$(json_length <<<"$package_files")"
      (( file_count == 0 )) && break

      json_values file_name <<<"$package_files" >> "$existing_file_names"
      ((files_page += 1))
    done
  done < <(json_values id <<<"$packages")

  ((page += 1))
done

to_upload=()
for file in "${files[@]}"; do
  if grep -Fqx -- "$(basename "$file")" "$existing_file_names"; then
    echo "Already uploaded; skipping: $(basename "$file")" >&2
  else
    to_upload+=("$file")
  fi
done

if ((${#to_upload[@]})); then
  "$tmpdir/upload-venv/bin/python" -m twine upload \
    --repository-url "$GITLAB_URL/api/v4/projects/$PROJECT_ID/packages/pypi" \
    "${to_upload[@]}"
else
  echo "No new package files to upload."
fi
