import os
import re
import glob
import csv
import argparse

EPOCH_PATTERN = re.compile(r"epoch_(\d+)_test_log\.txt")

def parse_test_line(line):
    if "[TEST]" not in line or "mean=" not in line or "p95=" not in line:
        return None

    result = {}
    for token in line.strip().split():
        if token.startswith("mean="):
            result["mean"] = float(token.split("=", 1)[1])
        elif token.startswith("median="):
            result["median"] = float(token.split("=", 1)[1])
        elif token.startswith("p95="):
            result["p95"] = float(token.split("=", 1)[1])
        elif token.startswith("trimmed@95="):
            result["trimmed95"] = float(token.split("=", 1)[1])

    if all(k in result for k in ["mean", "median", "p95", "trimmed95"]):
        return result
    return None

def extract_curve(log_dir: str):
    rows = []
    for path in glob.glob(os.path.join(log_dir, "epoch_*_test_log.txt")):
        fname = os.path.basename(path)
        m_epoch = EPOCH_PATTERN.search(fname)
        if not m_epoch:
            continue
        epoch = int(m_epoch.group(1))

        parsed = None
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if "[TEST]" in line and "mean=" in line and "p95=" in line:
                    parsed = parse_test_line(line)

        if parsed is not None:
            parsed["epoch"] = epoch
            rows.append(parsed)

    rows.sort(key=lambda x: x["epoch"])
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", required=True)
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    rows = extract_curve(args.log_dir)
    if len(rows) == 0:
        raise RuntimeError(f"No valid [TEST] lines found in {args.log_dir}")

    out_dir = os.path.dirname(args.out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "mean", "median", "p95", "trimmed95"])
        writer.writeheader()
        writer.writerows(rows)

    print("[DONE] saved to", args.out_csv)
    print("first rows:", rows[:5])

if __name__ == "__main__":
    main()
