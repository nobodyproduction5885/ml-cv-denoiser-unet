"""Domain layer exposing entities and core abstractions."""

from .config import Config
from .interfaces import TrainingSummary

__all__ = ["Config", "TrainingSummary"]
