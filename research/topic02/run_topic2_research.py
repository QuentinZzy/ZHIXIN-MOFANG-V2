import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "03_code"


def main():
    parser = argparse.ArgumentParser(description="专题二 L01–L25 冻结基线复算")
    parser.add_argument("--data-dir", type=Path, required=True, help="本地授权成交 CSV 目录")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "04_results")
    parser.add_argument("--through", type=int, choices=range(1, 8), default=7,
                        help="运行至指定步骤，默认执行全部七步")
    args = parser.parse_args()
    source = args.data_dir.resolve()
    output = args.output_dir.resolve()
    if not source.is_dir() or not any(path.is_file() for path in source.glob("*.csv")):
        parser.error("--data-dir 必须指向含成交 CSV 的目录")
    if output.is_relative_to(source):
        parser.error("--output-dir 必须位于输入数据目录之外")

    output.mkdir(parents=True, exist_ok=True)
    run = output / datetime.now().strftime("rerun_%Y%m%d_%H%M%S_%f")
    run.mkdir()
    data = run / "zxmf_v2_liquidity"
    data.mkdir()
    for path in sorted(source.glob("*.csv")):
        if path.is_file():
            shutil.copy2(path, data / path.name)

    r3 = run / "ZXMF_V2_topic2_round3"
    r4 = run / "ZXMF_V2_topic2_round4"
    l17 = run / "ZXMF_V2_topic2_L17"
    l18 = run / "ZXMF_V2_topic2_L18"
    l19 = run / "ZXMF_V2_topic2_L19_L25"
    features = r3 / "L13_L15_asof_features.csv"
    commands = [
        [CODE / "zxmf_liquidity_experiment.py"],
        [CODE / "zxmf_topic2_round2.py"],
        [CODE / "zxmf_topic2_round3.py", "--data", data, "--out", r3],
        [CODE / "zxmf_topic2_round4.py", "--data", data, "--features", features, "--out", r4],
        [CODE / "l17.py", "--data", data, "--features", features, "--out", l17],
        [CODE / "l18.py", "--data", data, "--l17", l17, "--out", l18],
        [CODE / "mechanisms.py", "--data", data, "--l17", l17, "--l18", l18, "--out", l19],
    ]
    for index, command in enumerate(commands[:args.through], 1):
        log_path = run / f"step_{index}.log"
        print(f"Running {index}/{args.through}: {command[0].name}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, "-X", "utf8", *map(str, command)],
                                    cwd=run, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            print(f"Failed: {log_path}", file=sys.stderr)
            return result.returncode
    print(f"Results: {run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
