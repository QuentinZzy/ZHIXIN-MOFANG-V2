import csv
from datetime import date, timedelta
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "方向", "债券简称", "债券代码", "剩余期限", "成交价", "中债估值",
    "成交-中债(BP)", "经纪商", "行业", "更新时间", "票面利率(%)", "到期日",
    "主/债", "省份", "地市", "区县", "主体评级", "债项评级", "是否城投",
    "估值修正久期（中债）", "所属交易市场", "债券类型",
]


def write_synthetic_data(directory):
    events = [
        (date(2026, 10, 28), date(2026, 10, 29), date(2026, 10, 30)),
        (date(2026, 11, 10), date(2026, 11, 11), date(2026, 11, 12)),
        (date(2026, 11, 23), date(2026, 11, 24), date(2026, 11, 25)),
    ]
    rows = {}
    current = date(2026, 9, 1)
    while current <= date(2026, 12, 4):
        if current.weekday() < 5:
            rows[current] = []
        current += timedelta(days=1)
    for index, dates in enumerate(events, 1):
        for slot, trade_date in enumerate(dates):
            for tier in ("LOW", "HIGH"):
                brokers = ["B1"] if tier == "LOW" else ["B1", "B2", "B3"]
                if tier == "LOW" and slot < 2:
                    brokers *= 3
                for broker in brokers:
                    code = f"FAKE-{index}-{tier}"
                    rows[trade_date].append([
                        "GVN", code, code, "2Y", "3.1", "3.0", "10", broker,
                        "虚构行业", "10:00:00", "3", "2029-01-01", "主",
                        "虚构地区", "", "", "AAA", "AAA", "是", "1.5", "虚构市场", "虚构券种",
                    ])
    for trade_date, records in rows.items():
        with (directory / f"synthetic_{trade_date}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows(records)


class SyntheticTest(unittest.TestCase):
    def test_first_two_steps(self):
        with tempfile.TemporaryDirectory(prefix="专题二 synthetic ") as tmp:
            root = Path(tmp)
            data = root / "external input"
            output = root / "external output"
            data.mkdir()
            write_synthetic_data(data)
            before = {p.name: p.read_bytes() for p in data.iterdir()}
            result = subprocess.run(
                [sys.executable, "-X", "utf8", str(ROOT / "run_topic2_research.py"),
                 "--data-dir", str(data), "--output-dir", str(output), "--through", "2"],
                cwd=root, capture_output=True, encoding="utf-8", errors="replace",
            )
            runs = list(output.glob("rerun_*"))
            logs = "\n".join(path.read_text(encoding="utf-8") for run in runs for path in sorted(run.glob("step_*.log")))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr + logs)
            self.assertEqual(len(runs), 1)
            self.assertEqual(len(list(runs[0].glob("*.csv"))), 3)
            self.assertEqual({p.name: p.read_bytes() for p in data.iterdir()}, before)
            with (runs[0] / "ZXMF_V2_专题二_个券事件实验.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual({row["event"] for row in csv.DictReader(stream)}, {"E1", "E2", "E3"})

    def test_all_research_scripts_compile(self):
        scripts = sorted((ROOT / "03_code").glob("*.py"))
        self.assertEqual(len(scripts), 7)
        for path in scripts:
            with self.subTest(script=path.name):
                compile(path.read_bytes(), str(path), "exec")


if __name__ == "__main__":
    unittest.main()
