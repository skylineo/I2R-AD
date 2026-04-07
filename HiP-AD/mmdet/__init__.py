"""Compatibility layer mapping HiP-AD's MMDet imports to local mmcv code."""

__version__ = "2.28.2"

from . import apis, core, datasets, models, utils

__all__ = ["__version__", "apis", "core", "datasets", "models", "utils"]
