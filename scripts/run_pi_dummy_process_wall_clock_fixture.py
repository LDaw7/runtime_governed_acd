#!/usr/bin/env python3
"""Run the approved Pi dummy-process wall-clock fixture and write its outputs.

Fail-closed: if the approval is invalid, the target hash mismatches, or the
fixture is not enabled, this starts no process and writes a blocked report.
"""

from __future__ import annotations

import argparse

from rgacd.hil.pi_dummy_process_wall_clock_fixture import (
    load_fixture_config,
    run_fixture,
    write_fixture_outputs,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)

    cfg = load_fixture_config(args.config)
    result, events = run_fixture(args.config)
    output_dir = args.output_dir or cfg.output_dir
    write_fixture_outputs(
        result,
        events,
        output_dir,
        config_path=args.config,
        command=["run_pi_dummy_process_wall_clock_fixture", args.config],
    )

    print(f"verdict={result.verdict} executed={result.executed} blocked={result.blocked} trace_ok={result.trace_ok}")
    if result.blocked:
        print(f"reason_codes={result.reason_codes}")
    print(
        f"samples={result.metrics.get('samples')} orphans={result.metrics.get('orphan_count_total')} "
        f"timeouts={result.metrics.get('timeout_count_total')} cleanup_rate={result.metrics.get('cleanup_success_rate')}"
    )
    print(
        f"start_mean_s={result.metrics.get('start_latency_mean_seconds')} "
        f"stop_mean_s={result.metrics.get('stop_latency_mean_seconds')} "
        f"lifetime_mean_s={result.metrics.get('process_lifetime_mean_seconds')}"
    )
    print(f"outputs -> {output_dir}")
    return 0 if result.verdict in ("FIXTURE_COMPLETED", "FIXTURE_BLOCKED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
