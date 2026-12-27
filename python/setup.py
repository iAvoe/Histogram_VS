from setuptools import setup

# Metadata lives in pyproject.toml; this shim exists so the CI can pass
# bdist_wheel options (--platform) that `python -m build` cannot forward.
setup()