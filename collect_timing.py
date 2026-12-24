"""Measure our own process under controlled workloads, without inspecting other apps."""
import csv
import random
import time
from pathlib import Path


def collect():
    folder = Path("build/timing")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"session-{time.time_ns()}.csv"
    rng = random.Random(42)
    with path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["window", "workload", "sample", "elapsed_ns", "process_cpu_ns"])
        for block in range(10):
            order = ["sleep", "compute", "mixed"]
            rng.shuffle(order)
            for index, label in enumerate(order):
                rows = []
                for i in range(128):
                    start = time.perf_counter_ns()
                    cpu = time.process_time_ns()
                    if label == "compute" or (label == "mixed" and i % 16 < 8):
                        sum(j*j for j in range(15000))
                    else:
                        time.sleep(.0005)
                    used = time.process_time_ns() - cpu
                    rows.append((block*3+index, label, i, time.perf_counter_ns()-start, used))
                writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    collect()
