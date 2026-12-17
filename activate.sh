# Source from Bash after activating the Python environment.
_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$_root:$_root/submodules/simple-knn${PYTHONPATH:+:$PYTHONPATH}"
unset _root
