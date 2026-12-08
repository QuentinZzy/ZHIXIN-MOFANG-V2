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


def write_synthetic_data(directory, include_history=False):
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
    if include_history:
        pressure_end = [date(2026, 11, 2), date(2026, 11, 16), date(2026, 11, 27)]
        for day_index, (trade_date, records) in enumerate(rows.items()):
            window = next((i for i, (_, _, start) in enumerate(events)
                           if start <= trade_date <= pressure_end[i]), None)
            for bond in range(36):
                tier = (bond + (window or 0)) % 3
                if window is not None and tier == 0:
                    continue
                if window is None and (day_index + bond) % (2 + bond % 4) == 0:
                    continue
                code = f"FAKE-HIST-{bond:02d}"
                bp = 3 + bond % 3 if window is None or tier == 1 else 38 + bond % 4
                records.append([
                    "GVN", code, code, f"{1 + bond % 4}Y", f"{3 + bp / 100:.2f}", "3", str(bp),
                    f"FAKE-B{bond % 4}", "虚构行业", "10:00:00", "3", "2029-01-01",
                    "主", "虚构地区", "", "", "AAA", "AAA",
                    "是", "0.75", "虚构市场", "虚构券种",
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

    def test_steps_three_to_six_and_mechanism_snapshot_guard(self):
        with tempfile.TemporaryDirectory(prefix="专题二 history synthetic ") as tmp:
            root = Path(tmp)
            data = root / "input"
            output = root / "output"
            data.mkdir()
            write_synthetic_data(data, include_history=True)
            result = subprocess.run(
                [sys.executable, "-X", "utf8", str(ROOT / "run_topic2_research.py"),
                 "--data-dir", str(data), "--output-dir", str(output)],
                cwd=root, capture_output=True, encoding="utf-8", errors="replace",
            )
            runs = list(output.glob("rerun_*"))
            self.assertEqual(len(runs), 1, result.stdout + result.stderr)
            run = runs[0]
            logs = {p.stem: p.read_text(encoding="utf-8") for p in run.glob("step_*.log")}
            context = result.stdout + result.stderr + "\n".join(logs.values())
            self.assertEqual(set(logs), {f"step_{i}" for i in range(1, 8)}, context)
            artifacts = [
                ("ZXMF_V2_topic2_round3", "L13_L15_validation_metrics.csv", 4),
                ("ZXMF_V2_topic2_round4", "L16_latest_bond_profiles.csv", 14),
                ("ZXMF_V2_topic2_L17", "L17_predictions.csv", 7),
                ("ZXMF_V2_topic2_L18", "L18_time_loss_frontier.csv", 9),
            ]
            for directory, filename, expected_count in artifacts:
                with self.subTest(stage=directory):
                    folder = run / directory
                    self.assertEqual(len(list(folder.glob("*.csv"))), expected_count, context)
                    with (folder / filename).open(encoding="utf-8-sig", newline="") as stream:
                        self.assertIsNotNone(next(csv.DictReader(stream), None), context)
            self.assertNotEqual(result.returncode, 0, context)
            self.assertIn("assert len(x)==11832 and len(a)==26145", logs["step_7"])
            self.assertIn("AssertionError", logs["step_7"])
            self.assertEqual(list((run / "ZXMF_V2_topic2_L19_L25").glob("*.csv")), [])

    def test_all_research_scripts_compile(self):
        scripts = sorted((ROOT / "03_code").glob("*.py"))
        self.assertEqual(len(scripts), 7)
        for path in scripts:
            with self.subTest(script=path.name):
                compile(path.read_bytes(), str(path), "exec")


if __name__ == "__main__":
    unittest.main()
