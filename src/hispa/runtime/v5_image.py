"""Standard-library-only V5 interpreter preflight, embedded before notebook setup."""


def require_v5_python():
    import sys

    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(
            'V5 requires a Python 3.12 Kaggle image; detected ' + sys.version.split()[0]
            + '. The reviewed numba==0.60.0/llvmlite==0.43.0 stack cannot run on Python 3.13. '
            'Select a compatible original Notebook Image in Kaggle and start a fresh session. '
            'Do not upgrade the locked dependencies or change notebook metadata to disguise the interpreter.'
        )
