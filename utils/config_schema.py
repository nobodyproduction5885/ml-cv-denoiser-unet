"""Compatibility shim for configuration schema imports.

The project has been reorganised under the ``denoisy_image`` package to follow
clean architecture layering.  Modules should import from
``denoisy_image.domain.config`` going forward, but this shim keeps third-party
code and existing tests functional.
"""

from denoisy_image.domain.config import *  # noqa: F401,F403
