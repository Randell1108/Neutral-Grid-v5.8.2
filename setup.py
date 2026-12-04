"""Package the single regular engine without scanning the repository's data trees."""
from __future__ import annotations

from setuptools import find_namespace_packages, setup


setup(packages=[*find_namespace_packages(where="src", include=["neutralgrid*"]), "backtest"])
