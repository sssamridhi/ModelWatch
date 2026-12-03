"""Send realistic traffic to POST /predict so the metrics and dashboard have something to show.

Usage:
    python -m modelwatch.tools.simulate_traffic --url http://127.0.0.1:8000 --rate 5 --duration 120

Samples are real Iris rows with Gaussian noise. `--invalid-rate` injects malformed requests so
the error metrics move; `--drift` shifts the petal features (cm) to fake an input drift;
`--feedback-rate` posts the true label of each sampled row to /feedback so accuracy is measured.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import httpx

from modelwatch.training.data import FEATURE_NAMES, TARGET_COLUMN, load_iris_frame

logger = logging.getLogger(__name__)

DRIFT_FEATURES = ("petal_length", "petal_width")


@dataclass(frozen=True)
class SimulationConfig:
    url: str = "http://127.0.0.1:8000"
    rate: float = 5.0  # requests per second
    duration: float = 60.0  # seconds; 0 = run until interrupted
    invalid_rate: float = 0.05  # fraction of requests with a malformed payload
    noise: float = 0.1  # std-dev of Gaussian noise added to each feature (cm)
    drift: float = 0.0  # shift added to the petal features (cm)
    seed: int = 42
    report_every: float = 5.0  # seconds between progress lines
    feedback_rate: float = 1.0  # share of successful predictions that get their true label


class TrafficSimulator:
    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.rng = random.Random(config.seed)
        self.rows = load_iris_frame().to_dict("records")
        self.status_counts: Counter[int] = Counter()
        self.prediction_counts: Counter[str] = Counter()
        self.sent = 0
        self.labeled = 0
        self.correct = 0

    def sample(self) -> tuple[dict[str, float], str]:
        """A noisy Iris row and its true species."""
        base = self.rng.choice(self.rows)
        features = {
            name: max(0.0, float(base[name]) + self.rng.gauss(0.0, self.config.noise))
            for name in FEATURE_NAMES
        }
        for name in DRIFT_FEATURES:
            features[name] = max(0.0, features[name] + self.config.drift)
        return features, str(base[TARGET_COLUMN])

    def payload(self) -> tuple[dict[str, dict[str, float]], str]:
        features, label = self.sample()
        if self.rng.random() < self.config.invalid_rate:
            # Drop one feature and add an unknown one: exercises the invalid_input path.
            dropped = self.rng.choice(FEATURE_NAMES)
            del features[dropped]
            features["unexpected"] = 1.0
        return {"features": features}, label

    def send_one(self, client: httpx.Client) -> None:
        self.sent += 1
        payload, label = self.payload()
        try:
            response = client.post("/predict", json=payload, timeout=5.0)
        except httpx.HTTPError as exc:
            self.status_counts[0] += 1
            logger.warning("request failed: %s", exc)
            return
        self.status_counts[response.status_code] += 1
        if response.status_code != 200:
            return
        body = response.json()
        self.prediction_counts[body["prediction"]] += 1
        if self.rng.random() < self.config.feedback_rate:
            self.send_feedback(client, body["request_id"], label)

    def send_feedback(self, client: httpx.Client, request_id: str, label: str) -> None:
        try:
            response = client.post(
                "/feedback", json={"request_id": request_id, "actual": label}, timeout=5.0
            )
        except httpx.HTTPError as exc:
            logger.warning("feedback failed: %s", exc)
            return
        if response.status_code == 200:
            self.labeled += 1
            if response.json().get("is_correct"):
                self.correct += 1

    def report(self, elapsed: float) -> None:
        statuses = " ".join(f"{code}={n}" for code, n in sorted(self.status_counts.items()))
        predictions = " ".join(f"{k}={v}" for k, v in sorted(self.prediction_counts.items()))
        accuracy = f"{self.correct / self.labeled:.3f}" if self.labeled else "n/a"
        print(
            f"[{elapsed:6.1f}s] sent={self.sent} status[{statuses}] "
            f"predictions[{predictions}] labeled={self.labeled} accuracy={accuracy}",
            flush=True,
        )

    def run(self, client: httpx.Client | None = None) -> int:
        """Send traffic until `duration` elapses. Pass `client` to reuse one (e.g. a TestClient)."""
        if client is None:
            with httpx.Client(base_url=self.config.url) as owned:
                return self.run(owned)
        interval = 1.0 / self.config.rate if self.config.rate > 0 else 0.0
        started = time.monotonic()
        next_report = started + self.config.report_every
        next_send = started
        while True:
            now = time.monotonic()
            if self.config.duration and now - started >= self.config.duration:
                break
            if now >= next_send:
                self.send_one(client)
                next_send += interval
            if now >= next_report:
                self.report(now - started)
                next_report += self.config.report_every
            time.sleep(min(0.005, max(0.0, next_send - time.monotonic())))
        self.report(time.monotonic() - started)
        return 0 if self.status_counts.get(0, 0) == 0 else 1


def parse_args(argv: Sequence[str] | None) -> SimulationConfig:
    defaults = SimulationConfig()
    parser = argparse.ArgumentParser(description="Simulate prediction traffic against ModelWatch.")
    parser.add_argument("--url", default=defaults.url)
    parser.add_argument("--rate", type=float, default=defaults.rate, help="Requests per second.")
    parser.add_argument(
        "--duration", type=float, default=defaults.duration, help="Seconds to run; 0 = forever."
    )
    parser.add_argument("--invalid-rate", type=float, default=defaults.invalid_rate)
    parser.add_argument("--noise", type=float, default=defaults.noise)
    parser.add_argument("--drift", type=float, default=defaults.drift)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--feedback-rate",
        type=float,
        default=defaults.feedback_rate,
        help="Share of successful predictions whose true label is posted to /feedback.",
    )
    args = parser.parse_args(argv)
    return SimulationConfig(
        url=args.url,
        rate=args.rate,
        duration=args.duration,
        invalid_rate=args.invalid_rate,
        noise=args.noise,
        drift=args.drift,
        seed=args.seed,
        feedback_rate=args.feedback_rate,
    )


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = parse_args(argv)
    try:
        return TrafficSimulator(config).run()
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
