"""Rehearse a bad deployment end to end: promote a degraded model, watch, decide, roll back.

Usage:
    python -m modelwatch.tools.rollback_simulation --url http://127.0.0.1:8000 --duration 60

Steps (each one is what an operator would do by hand; see docs/runbooks/rollback.md):

1. Record the current champion version from ``GET /model``.
2. Train a deliberately degraded model (``--label-noise``, default 0.8) and register it.
3. Point the champion alias at it and ``POST /model/reload`` -- the bad deploy.
4. Send labelled traffic for ``--duration`` seconds so accuracy, confidence and drift signals fill.
5. Read ``GET /metrics/summary?model_version=<degraded>`` and ``GET /drift``; apply the
   rollback policy (``should_rollback``).
6. Re-point the alias at the previous version, reload, and verify it is serving again.

The previous champion is always restored, even if a step fails or the policy does not fire;
the exit code says whether the policy caught the degradation (0) or missed it (1).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from mlflow.tracking import MlflowClient

from modelwatch.config import Settings, configure_logging, get_settings
from modelwatch.tools.simulate_traffic import SimulationConfig, TrafficSimulator
from modelwatch.training.train import TrainConfig, train

logger = logging.getLogger(__name__)


class SimulationError(RuntimeError):
    """A step of the rehearsal could not be completed (the API or registry disagreed with us)."""


@dataclass(frozen=True)
class RollbackThresholds:
    """The rollback policy. Any single breached signal is enough."""

    min_labeled: int = 20  # need this many graded predictions before trusting accuracy
    min_accuracy: float = 0.85  # roll back below this
    min_confidence: float = 0.6  # roll back when mean confidence drops below this
    max_error_rate: float = 0.5  # roll back when more than half the requests fail
    drift_triggers: bool = True  # treat dataset drift as a rollback signal


@dataclass
class RollbackDecision:
    rollback: bool
    reasons: list[str] = field(default_factory=list)
    signals: dict[str, Any] = field(default_factory=dict)


def should_rollback(
    summary: dict[str, Any],
    drift: dict[str, Any] | None,
    thresholds: RollbackThresholds = RollbackThresholds(),
) -> RollbackDecision:
    """Apply the policy to a ``/metrics/summary`` body and an optional ``/drift`` body.

    Pure and side-effect free so the policy can be unit-tested and reused by an alerting job.
    """
    reasons: list[str] = []
    performance = summary.get("performance") or {}
    labeled = int(performance.get("labeled_count") or 0)
    accuracy = performance.get("accuracy")
    mean_confidence = summary.get("mean_confidence")
    error_rate = float(summary.get("error_rate") or 0.0)
    drift_status = (drift or {}).get("status")
    dataset_drift = bool((drift or {}).get("dataset_drift"))

    if (
        accuracy is not None
        and labeled >= thresholds.min_labeled
        and accuracy < thresholds.min_accuracy
    ):
        reasons.append(
            f"accuracy {accuracy:.3f} < {thresholds.min_accuracy} over {labeled} labelled"
        )
    if mean_confidence is not None and mean_confidence < thresholds.min_confidence:
        reasons.append(f"mean confidence {mean_confidence:.3f} < {thresholds.min_confidence}")
    if summary.get("inference_count") and error_rate > thresholds.max_error_rate:
        reasons.append(f"error rate {error_rate:.3f} > {thresholds.max_error_rate}")
    if thresholds.drift_triggers and dataset_drift:
        drifted = ", ".join((drift or {}).get("drifted_features") or []) or "n/a"
        reasons.append(f"dataset drift detected (features: {drifted})")

    return RollbackDecision(
        rollback=bool(reasons),
        reasons=reasons,
        signals={
            "inference_count": summary.get("inference_count"),
            "labeled_count": labeled,
            "accuracy": accuracy,
            "challenger_accuracy": performance.get("challenger_accuracy"),
            "mean_confidence": mean_confidence,
            "error_rate": error_rate,
            "drift_status": drift_status,
            "dataset_drift": dataset_drift,
        },
    )


@dataclass(frozen=True)
class RollbackSimulationConfig:
    url: str = "http://127.0.0.1:8000"
    duration: float = 60.0  # seconds of traffic against the degraded model
    rate: float = 5.0
    label_noise: float = 0.8
    seed: int = 1337
    window_minutes: int = 60
    thresholds: RollbackThresholds = RollbackThresholds()
    report_path: Path | None = None


@dataclass
class StepLog:
    steps: list[dict[str, Any]] = field(default_factory=list)

    def add(self, name: str, **details: Any) -> None:
        entry = {"step": name, "at": datetime.now(timezone.utc).isoformat(), **details}
        self.steps.append(entry)
        logger.info("%s %s", name, json.dumps(details, default=str))


@dataclass
class SimulationResult:
    previous_version: str
    degraded_version: str
    restored_version: str | None
    decision: RollbackDecision
    steps: list[dict[str, Any]]

    @property
    def caught(self) -> bool:
        return self.decision.rollback

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_version": self.previous_version,
            "degraded_version": self.degraded_version,
            "restored_version": self.restored_version,
            "caught": self.caught,
            "decision": asdict(self.decision),
            "steps": self.steps,
        }


class RollbackSimulation:
    """Drives the API and the MLflow registry through a bad deploy and a rollback."""

    def __init__(
        self,
        config: RollbackSimulationConfig,
        settings: Settings,
        *,
        client: httpx.Client | None = None,
        mlflow_client: MlflowClient | None = None,
    ) -> None:
        self.config = config
        self.settings = settings
        self._owned_client = client is None
        self.client = client or httpx.Client(base_url=config.url, timeout=30.0)
        self.mlflow = mlflow_client or MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        self.log = StepLog()

    # -- API helpers --------------------------------------------------------------------

    def _get(self, path: str, **params: Any) -> dict[str, Any]:
        response = self.client.get(path, params=params or None)
        if response.status_code != 200:
            raise SimulationError(f"GET {path} -> {response.status_code}: {response.text}")
        return dict(response.json())

    def champion_version(self) -> str:
        return str(self._get("/model")["version"])

    def reload(self) -> dict[str, Any]:
        response = self.client.post("/model/reload")
        if response.status_code != 200:
            raise SimulationError(f"POST /model/reload -> {response.status_code}: {response.text}")
        return dict(response.json())

    def point_champion_at(self, version: str) -> None:
        self.mlflow.set_registered_model_alias(
            self.settings.model_name, self.settings.model_alias, version
        )
        reload = self.reload()
        if reload.get("model_error"):
            raise SimulationError(f"reload failed: {reload['model_error']}")
        live = self.champion_version()
        if live != version:
            raise SimulationError(f"expected version {version} to be live, API serves {live}")

    # -- steps --------------------------------------------------------------------------

    def train_degraded(self) -> str:
        config = TrainConfig.from_settings(
            self.settings,
            alias=None,  # register only; promotion is a separate, visible step
            seed=self.config.seed,
            label_noise=self.config.label_noise,
        )
        result = train(config)
        self.log.add(
            "train_degraded",
            version=result.model_version,
            run_id=result.run_id,
            label_noise=self.config.label_noise,
            holdout_metrics=result.metrics,
        )
        return result.model_version

    def send_traffic(self) -> TrafficSimulator:
        simulator = TrafficSimulator(
            SimulationConfig(
                url=self.config.url,
                rate=self.config.rate,
                duration=self.config.duration,
                invalid_rate=0.0,
                seed=self.config.seed,
                report_every=max(5.0, self.config.duration / 4),
                feedback_rate=1.0,
            )
        )
        simulator.run(self.client)
        self.log.add(
            "traffic",
            sent=simulator.sent,
            labeled=simulator.labeled,
            correct=simulator.correct,
            statuses=dict(simulator.status_counts),
        )
        return simulator

    def observe(self, version: str) -> RollbackDecision:
        summary = self._get(
            "/metrics/summary", window_minutes=self.config.window_minutes, model_version=version
        )
        drift: dict[str, Any] | None
        try:
            drift = self._get("/drift", window_minutes=self.config.window_minutes)
        except SimulationError as exc:
            logger.warning("drift unavailable, deciding without it: %s", exc)
            drift = None
        decision = should_rollback(summary, drift, self.config.thresholds)
        self.log.add("observe", rollback=decision.rollback, reasons=decision.reasons)
        return decision

    def run(self) -> SimulationResult:
        previous = self.champion_version()
        self.log.add("record_champion", version=previous)

        degraded = self.train_degraded()
        restored: str | None = None
        decision = RollbackDecision(rollback=False, reasons=["simulation did not reach decision"])
        try:
            self.point_champion_at(degraded)
            self.log.add("promote_degraded", version=degraded)

            self.send_traffic()
            decision = self.observe(degraded)
        finally:
            # Always leave the registry and the API as we found them.
            self.point_champion_at(previous)
            restored = self.champion_version()
            self.log.add(
                "rollback" if decision.rollback else "restore",
                version=restored,
                policy_fired=decision.rollback,
            )
            if self._owned_client:
                self.client.close()

        result = SimulationResult(
            previous_version=previous,
            degraded_version=degraded,
            restored_version=restored,
            decision=decision,
            steps=self.log.steps,
        )
        if self.config.report_path is not None:
            self.config.report_path.parent.mkdir(parents=True, exist_ok=True)
            self.config.report_path.write_text(
                json.dumps(result.to_dict(), indent=2, default=str), encoding="utf-8"
            )
        return result


def parse_args(argv: Sequence[str] | None) -> RollbackSimulationConfig:
    defaults = RollbackSimulationConfig()
    policy = RollbackThresholds()
    parser = argparse.ArgumentParser(description="Rehearse a degraded deploy and its rollback.")
    parser.add_argument("--url", default=defaults.url)
    parser.add_argument("--duration", type=float, default=defaults.duration)
    parser.add_argument("--rate", type=float, default=defaults.rate)
    parser.add_argument("--label-noise", type=float, default=defaults.label_noise)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--window-minutes", type=int, default=defaults.window_minutes)
    parser.add_argument("--min-labeled", type=int, default=policy.min_labeled)
    parser.add_argument("--min-accuracy", type=float, default=policy.min_accuracy)
    parser.add_argument("--min-confidence", type=float, default=policy.min_confidence)
    parser.add_argument("--max-error-rate", type=float, default=policy.max_error_rate)
    parser.add_argument("--ignore-drift", action="store_true", help="Drift does not trigger.")
    parser.add_argument("--report", type=Path, default=None, help="Write a JSON report here.")
    args = parser.parse_args(argv)
    return RollbackSimulationConfig(
        url=args.url,
        duration=args.duration,
        rate=args.rate,
        label_noise=args.label_noise,
        seed=args.seed,
        window_minutes=args.window_minutes,
        thresholds=RollbackThresholds(
            min_labeled=args.min_labeled,
            min_accuracy=args.min_accuracy,
            min_confidence=args.min_confidence,
            max_error_rate=args.max_error_rate,
            drift_triggers=not args.ignore_drift,
        ),
        report_path=args.report,
    )


def main(argv: Sequence[str] | None = None) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    config = parse_args(argv)
    started = time.monotonic()
    try:
        result = RollbackSimulation(config, settings).run()
    except SimulationError as exc:
        logger.error("simulation aborted: %s", exc)
        return 2
    print(json.dumps(result.to_dict(), indent=2, default=str))
    verdict = "caught the degradation" if result.caught else "MISSED the degradation"
    print(
        f"\nrollback policy {verdict} in {time.monotonic() - started:.0f}s; "
        f"champion restored to version {result.restored_version}",
        file=sys.stderr,
    )
    return 0 if result.caught else 1


if __name__ == "__main__":
    sys.exit(main())
