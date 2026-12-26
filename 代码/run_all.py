"""按依赖顺序生成数据、图表和预测，并核对标签与评测指标。"""
import argparse
from pathlib import Path
import subprocess
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
STEPS = ("prepare.py", "verify.py", "eda.py", "encode.py", "train.py",
         "analysis.py", "scorecard.py", "hierarchy.py", "experiments.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path, metavar="DIR",
                        help="含四个原始 Parquet 文件的目录。完全离线时还需提前缓存 MiniLM。")
    args = parser.parse_args()
    extra = {}
    if args.local_dir is not None:
        folder = args.local_dir.expanduser().resolve()
        if not folder.is_dir():
            parser.error(f"本地数据目录不存在或无法读取 {folder}")
        extra = {"prepare.py": ["--local-dir", str(folder)], "verify.py": [str(folder)]}

    start = perf_counter()
    for i, script in enumerate(STEPS, 1):
        print(f"[{i}/{len(STEPS)}] {script}", flush=True)
        t = perf_counter()
        command = [sys.executable, "-B", "-X", "utf8", str(HERE / script)]
        result = subprocess.run(command + extra.get(script, []))
        if result.returncode:
            print(f"{script} 运行失败，后续步骤已停止。", file=sys.stderr)
            return result.returncode
        print(f"{script} 用时 {perf_counter() - t:.2f} 秒", flush=True)
    print(f"全部步骤核验通过，总用时 {perf_counter() - start:.2f} 秒。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
