"""Extension loading and built-in utilities."""

from denoisy_image.extensions.base import Extension, ExtensionContext
from denoisy_image.extensions.audit_extension import TrainingAuditExtension
from denoisy_image.extensions.metrics_extension import TrainingMetricsExtension
from denoisy_image.extensions.telemetry_extension import TelemetryHeartbeatExtension
from denoisy_image.extensions.registry import ExtensionRegistry

__all__ = [
    "Extension",
    "ExtensionContext",
    "ExtensionRegistry",
    "TrainingAuditExtension",
    "TrainingMetricsExtension",
    "TelemetryHeartbeatExtension",
]
