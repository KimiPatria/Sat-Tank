"""Offline data operations — run these before demoing so the agent works
against cached scenes and only fetches incrementally.

    uv run python cli.py bootstrap-tanks --farm cushing
    uv run python cli.py ingest --farm cushing --months 18
    uv run python cli.py measure --farm cushing
    uv run python cli.py status
"""

import argparse
from datetime import date, timedelta


def cmd_bootstrap_tanks(args) -> None:
    from app.cv.osm import bootstrap_tanks

    print(bootstrap_tanks(args.farm))


def cmd_ingest(args) -> None:
    from app.ingest.pipeline import ingest_farm

    end = date.today()
    start = end - timedelta(days=int(args.months * 30.44))
    result = ingest_farm(
        args.farm,
        start,
        end,
        max_new_scenes=args.max_scenes,
        on_progress=lambda d: print(f"  ingested {d}"),
    )
    result["added"] = len(result["added"])
    print(result)


def cmd_measure(args) -> None:
    from app.cv.index import compute_farm_index
    from app.cv.measure import measure_all_unmeasured

    print(measure_all_unmeasured(args.farm, force=args.force))
    print(compute_farm_index(args.farm))


def cmd_validate(args) -> None:
    """Synthetic-sweep accuracy summary (the same numbers the /validation page shows)."""
    import json

    from app.cv.validation import run_synthetic_sweep

    print(json.dumps(run_synthetic_sweep()["summary"], indent=2))


def cmd_backtest(args) -> None:
    import json

    from app.tools.backtest import backtest_index_signals

    result = backtest_index_signals(args.farm)
    result.pop("signals", None)  # keep terminal output readable
    print(json.dumps(result, indent=2))


def cmd_status(args) -> None:
    from sqlmodel import func, select

    from app.db.models import Detection, Farm, FarmIndexPoint, Measurement, Run, Scene, Tank
    from app.db.session import session

    with session() as s:
        for farm in s.exec(select(Farm)).all():
            n = lambda model: s.exec(
                select(func.count()).select_from(model).where(model.farm_id == farm.id)
            ).one()
            print(
                f"{farm.id}: scenes={n(Scene)} tanks={n(Tank)} index_points={n(FarmIndexPoint)}"
            )
        total = lambda model: s.exec(select(func.count()).select_from(model)).one()
        print(
            f"measurements={total(Measurement)} detections={total(Detection)} runs={total(Run)}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("bootstrap-tanks", help="import tank footprints from OSM")
    sp.add_argument("--farm", required=True)
    sp.set_defaults(fn=cmd_bootstrap_tanks)

    sp = sub.add_parser("ingest", help="fetch Sentinel-2 chips (clearest per week)")
    sp.add_argument("--farm", required=True)
    sp.add_argument("--months", type=float, default=18)
    sp.add_argument("--max-scenes", type=int, default=None)
    sp.set_defaults(fn=cmd_ingest)

    sp = sub.add_parser("measure", help="run shadow-fill measurement + farm index")
    sp.add_argument("--farm", required=True)
    sp.add_argument("--force", action="store_true", help="re-measure already-measured scenes")
    sp.set_defaults(fn=cmd_measure)

    sp = sub.add_parser("validate", help="run the synthetic ground-truth sweep, print summary")
    sp.set_defaults(fn=cmd_validate)

    sp = sub.add_parser("backtest", help="score index trend signals against subsequent WTI moves")
    sp.add_argument("--farm", default="cushing")
    sp.set_defaults(fn=cmd_backtest)

    sp = sub.add_parser("status", help="row counts per farm")
    sp.set_defaults(fn=cmd_status)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
