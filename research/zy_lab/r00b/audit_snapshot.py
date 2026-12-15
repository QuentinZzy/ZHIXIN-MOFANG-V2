"""Read-only snapshot inventory. Write the optional manifest outside the checkout."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path

FIELDS = ("方向,债券简称,债券代码,剩余期限,成交价,中债估值,成交-中债(BP),经纪商,行业,更新时间,"
          "票面利率(%),到期日,主/债,省份,地市,区县,主体评级,债项评级,是否城投,估值修正久期（中债）,所属交易市场,债券类型").split(",")


def positive(s):
    try:
        v = float(s)
        return math.isfinite(v) and v > 0
    except ValueError:
        return False


def inventory(archive):
    manifest, codes, totals, widths = {}, set(), Counter(), Counter()
    with zipfile.ZipFile(archive) as pack:
        for item in pack.infolist():
            if not item.filename.lower().endswith(".csv"):
                continue
            dates = re.findall(r"\d{4}-\d{2}-\d{2}", item.filename)
            if len(dates) != 1 or dates[0] in manifest:
                raise ValueError("Ambiguous or duplicate input day")
            day = date.fromisoformat(dates[0])
            raw = pack.read(item)
            reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
            header = next(reader)
            if header[:22] != FIELDS:
                raise ValueError(f"Schema mismatch on {day}")
            widths[len(header)] += 1
            count = 0
            for row in reader:
                if not row:
                    continue
                if len(row) < 22 or not row[2].strip():
                    raise ValueError(f"Incomplete row on {day}")
                codes.add(row[2])
                count += 1
                totals["rows"] += 1
                if re.fullmatch(r"\d+(?:\.\d+)?[YD]", row[3]) and positive(row[4]):
                    totals["plain_positive"] += 1
                    if positive(row[19]):
                        totals["duration_positive"] += 1
                        if day.weekday() < 5:
                            totals["weekday"] += 1
            manifest[str(day)] = (hashlib.sha256(raw).hexdigest(), count)
    if not manifest:
        raise ValueError("No daily CSV")
    return dict(totals, codes=len(codes), days=len(manifest), start=min(manifest),
                end=max(manifest), header_widths=dict(widths)), manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    summary, daily = inventory(args.archive)
    print(json.dumps(summary))
    if args.manifest:
        if Path(__file__).resolve().parents[3] in args.manifest.resolve().parents:
            parser.error("Private manifest must stay outside checkout")
        with args.manifest.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["date", "sha256", "rows"])
            writer.writerows((d, *daily[d]) for d in sorted(daily))
