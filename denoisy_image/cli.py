"""Command line interface exposing training and health tooling."""

from __future__ import annotations

import argparse
import logging
import json
import textwrap
import time
from pathlib import Path
from typing import Mapping, Sequence

from denoisy_image.application import TrainingDependencies, TrainingService
from denoisy_image.domain.events import NullTrainingEventPublisher
from denoisy_image.extensions import ExtensionContext, ExtensionRegistry
from denoisy_image.infrastructure import (
    FileCheckpointService,
    FilesystemDatasetSummaryService,
    ConfigurationAuditService,
    JsonConfigProvider,
    MatplotlibMetricsPlotter,
    ObservabilityServer,
    TorchDataLoaderFactory,
    TorchLossFactory,
    TorchOptimizerFactory,
    TorchReproducibilityService,
    TorchTestLoop,
    TorchTrainingLoop,
    UNetFactory,
)
from denoisy_image.infrastructure.config_audit import AuditTelemetry
from denoisy_image.infrastructure.events import SynchronousTrainingEventPublisher
from denoisy_image.infrastructure.health import run_health_checks
from denoisy_image.infrastructure.monitoring import TrainingMonitor
from denoisy_image.observability import (
    InMemorySpanExporter,
    MetricsRegistry,
    RunContext,
    Tracer,
    TelemetryRouter,
    get_logger,
    setup_logging,
)


def _build_dependencies(
    *,
    config_provider: JsonConfigProvider | None = None,
    event_publisher=None,
    logger=None,
    metrics_registry: MetricsRegistry | None = None,
    tracer: Tracer | None = None,
    model_size: str = "default",
) -> TrainingDependencies:
    provider = config_provider or JsonConfigProvider()
    return TrainingDependencies(
        config_provider=provider,
        data_factory=TorchDataLoaderFactory(),
        model_factory=UNetFactory(model_size=model_size),
        optimizer_factory=TorchOptimizerFactory(),
        loss_factory=TorchLossFactory(),
        checkpoint_service=FileCheckpointService(),
        training_loop=TorchTrainingLoop(),
        test_loop=TorchTestLoop(),
        metrics_plotter=MatplotlibMetricsPlotter(),
        reproducibility_service=TorchReproducibilityService(),
        event_publisher=event_publisher,
        logger=logger,
        metrics_registry=metrics_registry,
        tracer=tracer,
    )


def _prepare_context(
    command: str, *, log_level: str = "INFO", tags: Mapping[str, str] | None = None
) -> tuple[RunContext, logging.LoggerAdapter]:
    """Configure logging and generate a correlation context for CLI invocations."""

    setup_logging(log_level)
    context = RunContext.for_cli(command)
    if tags:
        context = context.with_tags(**tags)
    component = f"cli.{command.replace('-', '_')}"
    logger = context.bind_logger(get_logger(component), component=component)
    return context, logger


def _train(args: argparse.Namespace) -> int:
    # agent-safe-task: orchestrates a full training run with built-in observability.
    context, logger = _prepare_context("train", log_level=args.log_level, tags={"mode": "training"})
    publisher = SynchronousTrainingEventPublisher()
    monitor = TrainingMonitor()
    publisher.subscribe(monitor)

    metrics_registry = MetricsRegistry()
    span_exporter = InMemorySpanExporter(capacity=args.trace_buffer)
    tracer = Tracer("denoisy_image.training", exporter=span_exporter)
    config_provider = JsonConfigProvider()
    config = config_provider.load()

    service = TrainingService(
        _build_dependencies(
            config_provider=config_provider,
            event_publisher=publisher,
            logger=context.bind_logger(get_logger("training"), component="training"),
            metrics_registry=metrics_registry,
            tracer=tracer,
            model_size=args.model_size,
        )
    )

    extensions = ExtensionRegistry()
    context = ExtensionContext(
        config=config,
        publisher=publisher,
        metrics=metrics_registry,
        tracer=tracer,
    )
    extensions.load(config.extensions, context)
    for ext in extensions.active:
        logger.info(
            "Extension active",
            extra={"extension": ext.name, "version": ext.version, "options": dict(ext.options)},
        )

    observability_server = None
    if args.observability_port or config.observability.enabled:
        port = args.observability_port or config.observability.port
        observability_server = ObservabilityServer(
            metrics_registry,
            lambda: run_health_checks(config),
            host=config.observability.host,
            port=port,
            traces_provider=span_exporter.as_dicts,
        )
        observability_server.start()

    try:
        summary = service.run(config=config)
    finally:
        if observability_server is not None:
            observability_server.stop()

    if args.summary:
        Path(args.summary).write_text(json.dumps(summary.as_dict(), indent=2))
        logger.info("Wrote training summary", extra={"path": args.summary})

    if args.monitor:
        Path(args.monitor).write_text(json.dumps(monitor.summary(), indent=2, default=str))
        logger.info("Wrote telemetry", extra={"path": args.monitor})

    return 0


def _health(args: argparse.Namespace) -> int:
    context, logger = _prepare_context(
        "health", log_level=getattr(args, "log_level", "INFO"), tags={"mode": "health"}
    )
    dependencies = _build_dependencies(
        event_publisher=NullTrainingEventPublisher(),
        logger=context.bind_logger(get_logger("health"), component="health"),
    )
    config = dependencies.config_provider.load()
    report = run_health_checks(config)
    for status, message in report.as_rows():
        logger.info("Health check", extra={"status": status, "detail": message})
    return 0 if report.passed else 2


def _summarize_data(args: argparse.Namespace) -> int:
    context, logger = _prepare_context(
        "summarize-data",
        log_level=args.log_level,
        tags={"mode": "dataset"},
    )
    provider = JsonConfigProvider()
    summary_service = FilesystemDatasetSummaryService()
    config = provider.load()
    summary = summary_service.summarize(config)

    for split in summary.splits:
        logger.info(
            "Dataset split",
            extra={
                "name": split.name,
                "directory": str(split.directory),
                "total_pairs": split.total_pairs,
                "sample_shape": split.sample_shape,
            },
        )

    if args.output:
        Path(args.output).write_text(json.dumps(summary.as_dict(), indent=2))
        logger.info("Wrote dataset summary", extra={"path": args.output})

    logger.info("Dataset overview", extra={"total_pairs": summary.total_pairs})
    return 0


def _audit_config(args: argparse.Namespace) -> int:
    context, logger = _prepare_context(
        "config-audit", log_level=args.log_level, tags={"mode": "audit"}
    )
    provider = JsonConfigProvider()
    config = provider.load()
    metrics_registry = MetricsRegistry()
    tracer = Tracer("denoisy_image.config_audit")
    router = TelemetryRouter(
        component="config.audit",
        metrics=metrics_registry,
        tracer=tracer,
        context=context,
    )
    audit_service = ConfigurationAuditService(
        telemetry=AuditTelemetry(router=router),
        logger=router.bind_logger(get_logger("config.audit")),
    )
    with router.span("config.audit.run"):
        report = audit_service.audit(config)

    for item in report.items:
        logger.info(
            "Config audit item",
            extra={
                "check": item.name,
                "passed": item.passed,
                "severity": item.severity,
                "detail": item.message,
                "suggestion": item.suggestion,
            },
        )

    summary_payload = {
        "passed": report.passed,
        "errors": report.error_count,
        "warnings": report.warning_count,
    }
    logger.info("Config audit summary", extra=summary_payload)
    logger.debug(
        "Config audit metrics snapshot",
        extra={"metrics": metrics_registry.export_prometheus()},
    )

    if args.output:
        Path(args.output).write_text(json.dumps(report.as_dict(), indent=2))
        logger.info("Wrote audit report", extra={"path": args.output})

    return 0 if report.passed else 2


def _observability(args: argparse.Namespace) -> int:
    context, logger = _prepare_context(
        "observability", log_level=args.log_level, tags={"mode": "observability"}
    )
    provider = JsonConfigProvider()
    config = provider.load()

    metrics_registry = MetricsRegistry()
    span_exporter = InMemorySpanExporter(capacity=args.trace_buffer)
    tracer = Tracer("denoisy_image.observability", exporter=span_exporter)

    port = args.port or config.observability.port
    server = ObservabilityServer(
        metrics_registry,
        lambda: run_health_checks(config),
        host=config.observability.host,
        port=port,
        traces_provider=span_exporter.as_dicts,
    )
    server.start()

    host, bound_port = server.address
    logger.info("Observability server running", extra={"host": host, "port": bound_port})

    heartbeat_counter = metrics_registry.counter(
        "observability_heartbeats_total",
        description="Number of heartbeat cycles executed by the observability CLI",
    )

    try:
        cycles = args.cycles
        executed = 0
        while cycles is None or executed < cycles:
            with tracer.span("observability.heartbeat"):
                heartbeat_counter.inc()
                time.sleep(max(args.heartbeat_interval, 0.0))
            executed += 1
    except KeyboardInterrupt:  # pragma: no cover - manual interruption path
        logger.info("Observability server interrupted")
    finally:
        server.stop()
    return 0


def _list_extensions(args: argparse.Namespace) -> int:
    action = "validate" if getattr(args, "validate", False) else "list"
    _run_context, logger = _prepare_context(
        f"extensions-{action}",
        log_level=args.log_level,
        tags={"mode": "extensions", "action": action},
    )
    provider = JsonConfigProvider()
    config = provider.load()

    if getattr(args, "validate", False):
        registry = ExtensionRegistry()
        extension_context = ExtensionContext(
            config=config,
            publisher=NullTrainingEventPublisher(),
            metrics=MetricsRegistry(),
            tracer=Tracer(
                "denoisy_image.extensions",
                exporter=InMemorySpanExporter(capacity=32),
            ),
        )
        registry.load(config.extensions, extension_context)
        for ext in registry.active:
            logger.info(
                "Extension ready",
                extra={"extension": ext.name, "version": ext.version, "options": dict(ext.options)},
            )
    else:
        for extension in config.extensions:
            logger.info(
                "Extension configured",
                extra={
                    "path": extension.path,
                    "enabled": extension.enabled,
                    "options": dict(extension.options),
                },
            )
    return 0


def _scaffold_extension(args: argparse.Namespace) -> int:
    _context, logger = _prepare_context(
        "extensions-scaffold",
        log_level=args.log_level,
        tags={"mode": "extensions", "action": "scaffold"},
    )
    directory = Path(args.directory)
    directory.mkdir(parents=True, exist_ok=True)
    module_name = args.name
    class_name = args.class_name or "".join(part.title() for part in module_name.split("_"))
    if not class_name.endswith("Extension"):
        class_name = f"{class_name}Extension"
    path = directory / f"{module_name}.py"
    if path.exists() and not args.force:
        logger.error("Extension file already exists", extra={"path": str(path)})
        return 1

    template = textwrap.dedent(
        f'''"""Custom extension scaffold generated by the CLI."""

from __future__ import annotations

from typing import Mapping

from denoisy_image.domain.events import TrainingEvent, TrainingEventListener
from denoisy_image.extensions.base import Extension, ExtensionContext
from denoisy_image.observability.logging import get_logger


class _Listener(TrainingEventListener):
    def __init__(self, context: ExtensionContext) -> None:
        self._logger = get_logger("extensions.{module_name}")
        self._metrics = context.metrics

    def handle(self, event: TrainingEvent) -> None:
        if event.name == "training_finished":
            self._logger.info("Training finished", extra=dict(event.payload))
            if self._metrics is not None:
                self._metrics.counter("custom_extension_runs").inc()


class {class_name}(Extension):
    """Starter extension that reacts to training completion."""

    name = "{module_name}"
    version = "0.1.0"

    def register(self, context: ExtensionContext, options: Mapping[str, object]) -> None:
        listener = _Listener(context)
        context.publisher.subscribe(listener)


__all__ = ["{class_name}"]
'''
    )
    path.write_text(template)
    logger.info(
        "Extension scaffold created",
        extra={"path": str(path), "class_name": class_name},
    )
    return 0


def _diagnostics(args: argparse.Namespace) -> int:
    context, logger = _prepare_context(
        "diagnostics",
        log_level=args.log_level,
        tags={"mode": "diagnostics"},
    )
    provider = JsonConfigProvider()
    config = provider.load()

    metrics_registry = MetricsRegistry()
    span_exporter = InMemorySpanExporter(capacity=args.trace_buffer)
    tracer = Tracer("denoisy_image.diagnostics", exporter=span_exporter)
    router = TelemetryRouter(
        component="diagnostics",
        metrics=metrics_registry,
        tracer=tracer,
        context=context,
    )
    audit_service = ConfigurationAuditService(
        telemetry=AuditTelemetry(router=router),
        logger=router.bind_logger(get_logger("config.audit")),
    )
    summary_service = FilesystemDatasetSummaryService()

    with router.span("diagnostics.run"):
        audit_report = audit_service.audit(config)
        dataset_summary = summary_service.summarize(config)
        health_report = run_health_checks(config)

    payload = {
        "run": {
            "id": context.run_id,
            "command": context.command,
            "started_at": context.started_at.isoformat(),
        },
        "audit": audit_report.as_dict(),
        "health": {
            "passed": health_report.passed,
            "checks": [
                {
                    "name": check.name,
                    "passed": check.passed,
                    "message": check.message,
                }
                for check in health_report.checks
            ],
        },
        "dataset": dataset_summary.as_dict(),
        "metrics": metrics_registry.export_prometheus(),
        "traces": span_exporter.as_dicts(),
    }

    if args.output:
        Path(args.output).write_text(json.dumps(payload, indent=2))
        logger.info("Wrote diagnostics bundle", extra={"path": args.output})

    logger.info(
        "Diagnostics summary",
        extra={
            "audit_errors": audit_report.error_count,
            "audit_warnings": audit_report.warning_count,
            "health_passed": health_report.passed,
            "total_pairs": dataset_summary.total_pairs,
        },
    )
    return 0 if audit_report.passed and health_report.passed else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="De-Noisy Image Project CLI")
    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="Run the training pipeline")
    train_parser.set_defaults(func=_train)
    train_parser.add_argument(
        "--log-level", default="INFO", help="Logging verbosity (default: INFO)"
    )
    train_parser.add_argument(
        "--model-size",
        choices=["default", "small", "xs"],
        default="default",
        help="Model size: default, small, or xs (extra-small)"
    )
    train_parser.add_argument(
        "--summary", help="Optional path to persist the training summary JSON"
    )
    train_parser.add_argument(
        "--monitor", help="Optional path to persist telemetry gathered from the monitor"
    )
    train_parser.add_argument(
        "--observability-port",
        type=int,
        help="Port to expose /metrics and /health during the run (overrides config)",
    )
    train_parser.add_argument(
        "--trace-buffer",
        type=int,
        default=256,
        help="Number of spans retained for /traces diagnostics (default: 256)",
    )

    health_parser = subparsers.add_parser("health", help="Run environment health checks")
    health_parser.set_defaults(func=_health)
    health_parser.add_argument(
        "--log-level", default="INFO", help="Logging verbosity (default: INFO)"
    )

    summarize_parser = subparsers.add_parser(
        "summarize-data", help="Summarize configured dataset splits"
    )
    summarize_parser.set_defaults(func=_summarize_data)
    summarize_parser.add_argument(
        "--log-level", default="INFO", help="Logging verbosity (default: INFO)"
    )
    summarize_parser.add_argument(
        "--output", help="Optional path to persist the dataset summary JSON"
    )

    audit_parser = subparsers.add_parser(
        "config-audit", help="Validate configuration paths, datasets, and extensions"
    )
    audit_parser.set_defaults(func=_audit_config)
    audit_parser.add_argument(
        "--log-level", default="INFO", help="Logging verbosity (default: INFO)"
    )
    audit_parser.add_argument(
        "--output",
        help="Optional path to persist the configuration audit report JSON",
    )
    extensions_parser = subparsers.add_parser(
        "extensions", help="Manage extension scaffolds and configuration"
    )
    extensions_sub = extensions_parser.add_subparsers(dest="extensions_command")

    extensions_parser.set_defaults(func=_list_extensions, validate=False, log_level="INFO")

    list_parser = extensions_sub.add_parser("list", help="List configured extensions")
    list_parser.set_defaults(func=_list_extensions)
    list_parser.add_argument(
        "--log-level", default="INFO", help="Logging verbosity (default: INFO)"
    )
    list_parser.add_argument(
        "--validate",
        action="store_true",
        help="Import and register extensions to validate configuration",
    )

    scaffold_parser = extensions_sub.add_parser(
        "scaffold", help="Generate a new extension template"
    )
    scaffold_parser.set_defaults(func=_scaffold_extension)
    scaffold_parser.add_argument("name", help="Snake_case module name for the extension")
    scaffold_parser.add_argument(
        "--directory",
        default="denoisy_image/extensions/custom",
        help="Directory to create the extension module in",
    )
    scaffold_parser.add_argument(
        "--class-name",
        help="Override the generated class name",
    )
    scaffold_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing files when scaffolding",
    )
    scaffold_parser.add_argument(
        "--log-level", default="INFO", help="Logging verbosity (default: INFO)"
    )

    observability_parser = subparsers.add_parser(
        "observability", help="Run an observability server without starting training"
    )
    observability_parser.set_defaults(func=_observability)
    observability_parser.add_argument(
        "--log-level", default="INFO", help="Logging verbosity (default: INFO)"
    )
    observability_parser.add_argument(
        "--port",
        type=int,
        help="Override the configured port for the observability server",
    )
    observability_parser.add_argument(
        "--trace-buffer",
        type=int,
        default=256,
        help="Number of spans retained for /traces diagnostics (default: 256)",
    )
    observability_parser.add_argument(
        "--heartbeat-interval",
        type=float,
        default=5.0,
        help="Seconds to wait between heartbeat spans (default: 5.0)",
    )
    observability_parser.add_argument(
        "--cycles",
        type=int,
        help="Optional number of heartbeat cycles to execute before exiting",
    )

    diagnostics_parser = subparsers.add_parser(
        "diagnostics",
        help="Aggregate health checks, configuration audits, and dataset summaries",
    )
    diagnostics_parser.set_defaults(func=_diagnostics)
    diagnostics_parser.add_argument(
        "--log-level", default="INFO", help="Logging verbosity (default: INFO)"
    )
    diagnostics_parser.add_argument(
        "--output",
        help="Optional path to persist the combined diagnostics JSON bundle",
    )
    diagnostics_parser.add_argument(
        "--trace-buffer",
        type=int,
        default=64,
        help="Number of spans retained in the diagnostics payload (default: 64)",
    )

    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    # agent-entrypoint: safe invocation surface for automation and agents.
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        args = parser.parse_args(["train"] + (list(argv) if argv else []))
    return args.func(args)


__all__ = ["run_cli", "build_parser"]
