"""Load the repository's versioned rasterizer without replacing installed packages."""
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def load_backend():
    root = Path(__file__).resolve().parents[1] / 'submodules/diff-gabor-rasterization/diff_gabor_rasterization'
    name = '_project_gabor_rasterization'
    spec = importlib.util.spec_from_file_location(name, root / '__init__.py', submodule_search_locations=[str(root)])
    if spec is None:
        raise RuntimeError('Repository rasterizer source is missing')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except (ImportError, OSError) as exc:
        sys.modules.pop(name, None)
        raise RuntimeError(
            'Build submodules/diff-gabor-rasterization with the current Python: '
            'python setup.py build_ext --inplace (frequency contract v2 required)'
        ) from exc
    return module
