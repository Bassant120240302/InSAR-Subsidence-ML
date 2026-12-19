import os
import subprocess
import sys
import time


def run_step(step_name: str, script_path: str) -> None:
    print("=" * 65)
    print(f"STARTING {step_name}: {script_path}")
    print("=" * 65)
    start_time = time.time()

    if not os.path.exists(script_path):
        raise FileNotFoundError(f"Required pipeline script not found: {script_path}")

    # Run using the exact same Python interpreter (e.g., Python 3.12)
    result = subprocess.run([sys.executable, script_path], check=False)
    elapsed = time.time() - start_time

    if result.returncode != 0:
        raise RuntimeError(f"{step_name} failed with exit code {result.returncode}.")

    print(f"\n[OK] {step_name} finished successfully in {elapsed:.2f}s.\n")


def main() -> None:
    total_start = time.time()

    # Stage 1: Multi-Cluster Anomaly Detection & Priority Tiering
    run_step("STAGE 1 — ANOMALY DETECTION", os.path.join("src", "anomaly_detection.py"))

    # Stage 2: 5-Model Time-Series Tournament & 12-Month Forecasting
    run_step("STAGE 2 — TIME-SERIES FORECASTING", os.path.join("src", "ts_forecasting.py"))

    total_elapsed = time.time() - total_start
    print("=" * 65)
    print(f"FULL PIPELINE COMPLETE IN {total_elapsed:.2f}s")
    print("=" * 65)


if __name__ == "__main__":
    main()
