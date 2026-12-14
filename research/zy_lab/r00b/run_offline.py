"""Rebuild R00B-03/04 using private local inputs. No network calls."""
import argparse
from pathlib import Path

import pandas as pd

from coverage_study import study
from draw_sample import select
from offline_inputs import trades, mapping
from valuation_dates import dates, secondary


def main():
    parser = argparse.ArgumentParser()
    for key in ("archive", "cache", "database", "schedule", "folder"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve()
    if Path(__file__).resolve().parents[3] in (folder, *folder.parents):
        parser.error("Use a private folder outside the checkout")
    if any((folder / f).exists() for f in ("source_evidence.csv", "issuer_grades.csv", "sample200.csv")):
        parser.error("Use a fresh run folder with sources.csv and optional extra_basic.json")
    df = trades(args.archive, args.cache)
    m = mapping(folder, args.cache, args.database)
    for expanded in (False, True):
        dst = folder / "expanded" if expanded else folder
        dst.mkdir(exist_ok=True)
        x, nearest, stats, summary = study(df, m, dst, expanded)
        same_day = x[(x.issuer != "") & x.duplicated(["issuer", "day"], keep=False)]
        if (len(same_day) != nearest.age_issuer.eq(0).sum() or
                stats.sync_issuer.sum() != len(same_day) or
                not summary.groupby("layer").hits.apply(lambda h: h.is_monotonic_increasing).all()):
            raise ValueError("Coverage mismatch")
        print("Expanded" if expanded else "Plain", len(x), len(same_day))
    t, tests, detail = dates(df, args.cache, folder, args.schedule)
    residual = (detail.gap - detail.adjustment - detail.residual).abs().dropna()
    if residual.empty or residual.max() > 1e-6 or len(detail) != len(df):
        raise ValueError("Decomposition or row mismatch")
    secondary(t, folder, args.schedule)
    sources = pd.read_csv(folder / "sources.csv", dtype=str, keep_default_na=False)
    sample = select(df, folder, sources)
    print("Compared records", len(residual), "Sample", len(sample))


if __name__ == "__main__":
    main()
