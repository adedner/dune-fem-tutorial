#!/usr/bin/env bash
set -Eeuo pipefail

# Configure these for your GitLab instance/project.
GITLAB_URL="${GITLAB_URL:-https://gitlab.dune-project.org}"
PROJECT_ID="${PROJECT_ID:-1259}"

# Required: GitLab API token with permission to delete packages and
# write to the PyPI registry.
: "${GITLAB_TOKEN:?Set GITLAB_TOKEN to a GitLab API token}"

# Set DELETE_EXISTING_PYPI=1 only if this project’s PyPI registry contains
# packages you are willing to delete and republish.
DELETE_EXISTING_PYPI="${DELETE_EXISTING_PYPI:-0}"

# These commands must point to the actual target interpreters.
# PYTHON_COMMANDS=(python3.12 python3.13)
PYTHON_COMMANDS=(python3.12) # is python3.12.3

REQ_FILE="${REQ_FILE:-$PWD/reqCI.txt}"
if [[ ! -f "$REQ_FILE" ]]; then
  echo "Requirements file not found: $REQ_FILE" >&2
  exit 1
fi


# jupyter sphinx nbsphinx sphinx-autobuild sphinx_rtd_theme sphinxcontrib-bibtex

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

  "$py" -m venv "$tmpdir/venv"
  "$tmpdir/venv/bin/python" -m pip install --upgrade pip
  "$tmpdir/venv/bin/python" -m pip download \
    --dest "$tmpdir/downloads" \
    -r "$REQ_FILE"
  rm -rf "$tmpdir/venv"
done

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

    count="$(jq 'length' <<<"$response")"
    (( count == 0 )) && break

    while IFS= read -r package_id; do
      curl --fail --silent --show-error \
        --request DELETE \
        --header "PRIVATE-TOKEN: $GITLAB_TOKEN" \
        "$GITLAB_URL/api/v4/projects/$PROJECT_ID/packages/$package_id" \
        >/dev/null
      echo "Deleted package ID $package_id" >&2
    done < <(jq -r '.[].id' <<<"$response")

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
"$tmpdir/upload-venv/bin/python" -m twine upload \
  --repository-url "$GITLAB_URL/api/v4/projects/$PROJECT_ID/packages/pypi" \
  "${files[@]}"
