"""Offline checks of the two real DM test windows. No network or detail output."""
import argparse
import csv
import io
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def check(archive, folder):
    def load(tag):
        return json.loads((folder / (tag + ".json")).read_text(encoding="utf-8"))

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    codes = set(load("codes"))
    days = ["2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26",
            "2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
    require(10 <= len(codes) <= 30, "Unexpected sample size")
    fields = ["valuation_yield", "valuation_net_price", "end_day_valuation_full_price",
              "valuation_modified_duration"]
    values = {}
    for tag, window in [("prev20", days[:1]), ("vdprior", days[1:6]), ("vd12", days[6:])]:
        for r in load(tag):
            k = r["security_id"], r["valuation_date"]
            require(k[0] in codes and k[1] in window and k not in values, "Unexpected or duplicate key")
            require(r["valuation_source"] == "中债" and r["valuation_type"] == "到期", "Mixed basis")
            require(all(math.isfinite(float(r[f])) for f in fields), "Missing value")
            values[k] = float(r["valuation_yield"])
    require(len(values) == len(days) * len(codes), "Incomplete panel")
    previous = dict(zip(days[1:], days))
    observed, missing, files = defaultdict(set), set(), set()
    records = 0
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if not item.filename.lower().endswith(".csv"):
                continue
            dates = re.findall(r"\d{4}-\d{2}-\d{2}", item.filename)
            require(len(dates) == 1 and dates[0] not in files, "Ambiguous or repeated input day")
            day = dates[0]
            files.add(day)
            if day not in previous:
                continue
            for row in csv.DictReader(io.StringIO(z.read(item).decode("utf-8-sig"), newline="")):
                code = row["债券代码"]
                if code not in codes:
                    continue
                records += 1
                key = code, day
                try:
                    v = float(row["中债估值"])
                    if not math.isfinite(v):
                        raise ValueError
                    observed[key].add(v)
                except ValueError:
                    missing.add(key)
    require(set(days) <= files, "Missing input date")
    stats = Counter()
    for c in codes:
        for t in days[1:]:
            k = c, t
            if k in missing or len(observed.get(k, ())) > 1:
                stats["unknown_or_conflicting"] += 1
            elif k not in observed:
                stats["no_trade_record"] += 1
            else:
                y = next(iter(observed[k]))
                prev = abs(y - values[c, previous[t]]) * 100 <= 0.000001
                same = abs(y - values[k]) * 100 <= 0.000001
                stats["both" if prev and same else "previous_only" if prev else
                      "same_only" if same else "neither"] += 1
    return dict(stats, trade_rows=records, panel=len(codes) * len(previous))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.archive, args.folder)))
