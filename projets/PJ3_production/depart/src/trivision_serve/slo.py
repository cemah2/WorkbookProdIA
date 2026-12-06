"""Service level objectives: the error budget, its burn rate, and the alert thresholds (J6, J7).

    uv run python -m trivision_serve.slo plan
    uv run python -m trivision_serve.slo detect --error-ratio 0.5
    uv run python -m trivision_serve.slo incident --prometheus http://localhost:9090 \\
        --start 2026-12-20T14:02:00Z --end 2026-12-20T14:31:00Z --rate 20

An SLO promises a share of good requests over a period: 99.5 % of /predict requests without
a server error over 30 days, say. The other 0.5 % is the ERROR BUDGET: the failures the
period may afford. The BURN RATE is how fast an incident spends it: an error ratio of
``burn_rate x (1 - objective)``. At a burn rate of 1, the budget lasts exactly the period;
at 14.4, each hour spends 2 % of a 30-day budget, and all of it is gone in two days.

Following Google's SRE workbook (chapter "Alerting on SLOs"), an alert fires when BOTH a long
window (it has spent enough budget to matter) and a short window (it is still going on)
exceed the threshold: 2 % of the budget in 1 hour (and 5 minutes), someone is paged;
5 % in 6 hours (and 30 minutes), a ticket. ``plan`` prints the thresholds of YOUR objectives,
``detect`` the time an alert takes to fire, ``incident`` what an incident cost (postmortem).
"""

import argparse
import math  # noqa: F401 (for the code you write)
import sys
from pathlib import Path

from trivision_serve.config import BUDGET_FILE, load_objectives

# (name, share of the period's budget, long window in hours, short window, severity)
ALERTS = (
    ("fast burn", 0.02, 1.0, "5m", "page"),
    ("slow burn", 0.05, 6.0, "30m", "ticket"),
)


def burn_rate_threshold(budget_fraction: float, window_hours: float, period_days: float) -> float:
    """The burn rate that spends ``budget_fraction`` of the period's error budget in
    ``window_hours``: ``budget_fraction x period (in hours) / window_hours``.

    Example: 2 % of a 30-day budget in 1 hour: ``0.02 x 720 / 1 = 14.4``.

    Raises:
        ValueError: unless ``0 < budget_fraction <= 1``, ``window_hours > 0``,
            ``period_days > 0`` and the window is not longer than the period.
    """
    raise NotImplementedError("PJ3 J6")


def error_ratio_threshold(burn_rate: float, objective: float) -> float:
    """The share of bad requests that burns the budget at ``burn_rate``:
    ``burn_rate x (1 - objective)``. Example: 14.4 with an objective of 0.995 gives 0.072.

    Raises:
        ValueError: unless ``burn_rate > 0`` and ``0 < objective < 1``.
    """
    raise NotImplementedError("PJ3 J6")


def detection_minutes(
    error_ratio: float, objective: float, burn_rate: float, window_hours: float
) -> float:
    """Minutes until the LONG window of an alert crosses its threshold, for an incident that
    starts at time 0 with a constant ``error_ratio``, after a long period without errors.

    After ``t`` minutes (``t`` <= the window), the average error ratio over the window is
    ``error_ratio x t / window``: it crosses ``error_ratio_threshold(burn_rate, objective)``
    at ``t = window x threshold / error_ratio`` minutes. Return ``math.inf`` if the incident
    never gets there (``error_ratio`` at most the threshold). The short window crosses the
    same threshold much earlier; scraping, federation and evaluation add up to a minute;
    this function ignores them.

    Example: an error ratio of 0.5, an objective of 0.995, a burn rate of 14.4 and a window of
    1 hour: the threshold is 0.072, crossed after ``60 x 0.072 / 0.5 = 8.64`` minutes.

    Raises:
        ValueError: unless ``0 < error_ratio <= 1``, ``window_hours > 0``, and the burn rate
            and objective are valid (``error_ratio_threshold``).
    """
    raise NotImplementedError("PJ3 J6")


def budget_consumed(bad: float, period_requests: float, objective: float) -> float:
    """The share of the period's error budget spent by ``bad`` bad requests, when the period
    serves ``period_requests`` requests in all: ``bad / ((1 - objective) x period_requests)``.
    It can exceed 1 (the budget is overspent).

    Example: 3 000 failed requests in a 30-day period of 51 840 000 requests (20 per second),
    objective 0.995: ``3000 / (0.005 x 51 840 000) = 0.0116``, 1.2 % of the budget.

    Raises:
        ValueError: unless ``bad >= 0``, ``period_requests > 0`` and ``0 < objective < 1``.
    """
    raise NotImplementedError("PJ3 J6")


# --- Provided: the command line -------------------------------------------------------------

BAD_ERRORS = 'trivision_http_requests_total{route="/predict", status=~"5.."}'
ALL_REQUESTS = 'trivision_http_requests_total{route="/predict"}'
FAST = 'trivision_http_request_duration_seconds_bucket{{route="/predict", le="{le}"}}'


def plan(args: argparse.Namespace) -> int:
    slo = load_objectives(args.budget)
    hours = slo.period_days * 24
    print(f"period {slo.period_days:g} days ({hours:g} h)")
    for sli, objective in (("availability", slo.availability),
                           (f"latency <= {slo.latency_ms:g} ms", slo.latency_target)):  # fmt: skip
        budget = 1 - objective
        minutes = budget * hours * 60
        print(f"\nSLI {sli}: objective {objective:.2%}, error budget {budget:.2%} of the "
              f"requests: {minutes:.0f} minutes per period if every request were bad")  # fmt: skip
        print("alert      | severity | budget spent | long window | short | burn rate | "
              "bad ratio above")  # fmt: skip
        for name, fraction, window, short, severity in ALERTS:
            burn = burn_rate_threshold(fraction, window, slo.period_days)
            ratio = error_ratio_threshold(burn, objective)
            print(f"{name:10} | {severity:8} | {fraction:12.0%} | {window:9g} h | {short:>5} | "
                  f"{burn:9.2f} | {ratio:.4f}")  # fmt: skip
    return 0


def detect(args: argparse.Namespace) -> int:
    slo = load_objectives(args.budget)
    objective = slo.availability if args.sli == "availability" else slo.latency_target
    print(f"an incident with {args.error_ratio:.1%} bad requests ({args.sli}, objective "
          f"{objective:.2%}):")  # fmt: skip
    for name, fraction, window, short, severity in ALERTS:
        burn = burn_rate_threshold(fraction, window, slo.period_days)
        minutes = detection_minutes(args.error_ratio, objective, burn, window)
        when = "never" if minutes == float("inf") else f"after {minutes:.1f} min"
        print(f"  {name} ({severity}): the {window:g} h window crosses its threshold {when} "
              f"(the {short} window earlier), plus up to a minute of scraping and "
              "evaluation")  # fmt: skip
    return 0


def query(url: str, promql: str, at: str) -> float:
    """The value of an instant PromQL query at time ``at`` (0 if it returns nothing)."""
    import httpx2

    answer = httpx2.get(f"{url}/api/v1/query", params={"query": promql, "time": at}, timeout=10)
    answer.raise_for_status()
    result = answer.json()["data"]["result"]
    return float(result[0]["value"][1]) if result else 0.0


def incident(args: argparse.Namespace) -> int:
    import datetime

    slo = load_objectives(args.budget)
    start = datetime.datetime.fromisoformat(args.start)
    end = datetime.datetime.fromisoformat(args.end)
    seconds = int((end - start).total_seconds())
    if seconds <= 0:
        print("--end must come after --start")
        return 2
    window = f"[{seconds}s]"
    le = f"{slo.latency_ms / 1000:g}"
    total = query(args.prometheus, f"sum(increase({ALL_REQUESTS}{window}))", args.end)
    errors = query(args.prometheus, f"sum(increase({BAD_ERRORS}{window}))", args.end)
    fast = query(args.prometheus, f"sum(increase({FAST.format(le=le)}{window}))", args.end)
    period_requests = args.rate * slo.period_days * 86400
    print(f"incident {args.start} -> {args.end} ({seconds / 60:.1f} min): {total:.0f} requests")
    for sli, bad, objective in (("availability", errors, slo.availability),
                                (f"latency <= {slo.latency_ms:g} ms", total - fast,
                                 slo.latency_target)):  # fmt: skip
        share = bad / total if total else 0.0
        spent = budget_consumed(bad, period_requests, objective)
        print(f"  {sli}: {bad:.0f} bad requests ({share:.1%}), {spent:.1%} of the error budget "
              f"of {slo.period_days:g} days at {args.rate:g} requests/s")  # fmt: skip
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SLOs, burn rates and incidents of TriVision")
    parser.add_argument("--budget", type=Path, default=BUDGET_FILE)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="the alert thresholds of your objectives")
    one = commands.add_parser("detect", help="when would the alerts fire for an incident?")
    one.add_argument("--error-ratio", type=float, required=True, help="share of bad requests")
    one.add_argument("--sli", choices=["availability", "latency"], default="availability")
    two = commands.add_parser("incident", help="what an incident cost (Prometheus)")
    two.add_argument("--prometheus", default="http://localhost:9090")
    two.add_argument("--start", required=True, help="ISO time, e.g. 2026-12-20T14:02:00Z")
    two.add_argument("--end", required=True)
    two.add_argument("--rate", type=float, required=True,
                     help="normal requests per second of the line (sizes the period)")  # fmt: skip
    args = parser.parse_args(argv)
    return {"plan": plan, "detect": detect, "incident": incident}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
