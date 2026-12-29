# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.

"""Describe the configuration methods attached at runtime by alive-progress."""

from typing import TextIO

from .core.configuration import Config as _Config
from .core.progress import alive_bar as alive_bar, alive_it as alive_it


class _ConfigHandler:
    """Callable configuration factory with process-wide defaults."""

    def __call__(
            self,
            theme: str | None = ...,
            **options: object) -> _Config:
        """Return a snapshot with local overrides."""
        ...

    def set_global(
            self,
            theme: str | None = ...,
            *,
            disable: bool = ...,
            file: TextIO = ...,
            **options: object) -> None:
        """Update defaults for subsequent progress bars."""
        ...

    def reset(self) -> None:
        """Restore the library defaults."""
        ...


# Shared configuration factory created by create_config().
config_handler: _ConfigHandler
