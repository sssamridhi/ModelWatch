"""Compute a drift report from the command line (for cron, CI, or a quick look).

Usage:
    python -m modelwatch.tools.drift_report [--window-minutes 60] [--html]

Uses the same settings as the API (MLFLOW_TRACKING_URI, MODEL_NAME, MODEL_ALIAS, DATABASE_URL),
loads the served model's baseline, compares it with the recent inference log, prints the
typed report as JSON and, with --html, writes the Evidently report under DRIFT_REPORT_DIR.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from modelwatch.config import configure_logging, get_settings
from modelwatch.db.session import create_engine_from_url, init_db, make_session_factory
from modelwatch.registry import load_model
from modelwatch.services.drift import DriftService
from modelwatch.services.inference_log import InferenceLogStore
from modelwatch.services.metrics import Metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute input drift for the served model.")
    parser.add_argument("--window-minutes", type=int, default=None)
    parser.add_argument("--html", action="store_true", help="Also write the Evidently HTML.")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)

    engine = create_engine_from_url(settings.database_url)
    init_db(engine)
    log_store = InferenceLogStore(make_session_factory(engine))
    service = DriftService(settings, log_store, Metrics())

    loaded = load_model(settings)
    report = service.run(loaded, window_minutes=args.window_minutes, save_html=args.html)
    print(report.model_dump_json(indent=2))
    if args.html and report.status in ("ok", "drift_detected"):
        print(f"html: {service.latest_report_path}", file=sys.stderr)
    return 0 if report.status != "drift_detected" else 2


if __name__ == "__main__":
    sys.exit(main())
