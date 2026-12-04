import csv
import glob
import os
import statistics
import subprocess
import sys
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE_DIR, "parametric_bench.c")
EXE = os.path.join(BASE_DIR, "parametric_bench.exe")
OUT_CSV = os.path.join(BASE_DIR, "parametric_results.csv")

def find_gcc():
    candidates = glob.glob(
        os.path.join(
            os.environ.get("LOCALAPPDATA", ""),
            "Microsoft", "WinGet", "Packages", "BrechtSanders.WinLibs*",
            "mingw64", "bin", "gcc.exe"
        )
    )
    return candidates[0] if candidates else "gcc"

GCC = find_gcc()
GCC_BIN_DIR = os.path.dirname(GCC) if os.path.isabs(GCC) else ""

def build():
    env = os.environ.copy()
    if GCC_BIN_DIR:
        env["PATH"] = GCC_BIN_DIR + os.pathsep + env.get("PATH", "")
    cmd = [GCC, "-O3", "-mavx2", "-mfma", "-fopenmp", "-o", EXE, SRC]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print("Compile failed:", res.stderr, file=sys.stderr)
        sys.exit(1)
    return env

def run_point(env, kernel, n, min_sec, threads, validate=0):
    run_env = env.copy()
    run_env["OMP_NUM_THREADS"] = str(threads)
    res = subprocess.run(
        [EXE, kernel, str(n), str(min_sec), str(validate)],
        env=run_env, capture_output=True, text=True
    )
    if res.returncode != 0:
        print(f"Run failed ({kernel} N={n}): {res.stderr}", file=sys.stderr)
        sys.exit(1)
    for line in res.stdout.splitlines():
        if line.startswith("Numerical validation passed"):
            print("  [VAL]", kernel, line, flush=True)
        if line.startswith("RESULT,"):
            parts = line.split(",")
            return {
                "kernel": parts[1],
                "n": int(parts[2]),
                "unroll": int(parts[3]),
                "blocksize": int(parts[4]),
                "threads": int(parts[5]),
                "reps": int(parts[6]),
                "elapsed": float(parts[7]),
                "gflops": float(parts[8]),
            }
    raise RuntimeError(f"No RESULT line in output: {res.stdout}")

def main():
    print("Using GCC:", GCC, flush=True)
    env = build()
    rows = []

    print("\n=== 1. Validacao numerica ===", flush=True)
    for k in ["ch2", "ch3", "ch4_u1", "ch4_u2", "ch4", "ch4_u8", "ch5_b16", "ch5", "ch5_b64", "ch5_b128", "ch6"]:
        run_point(env, k, 128, 0.02, 1 if k != "ch6" else 12, validate=1)

    SAMPLES = 5
    MIN_SEC = 0.6

    print("\n=== 2. Varredura de dimensao N (64, 128, 256, 512, 1024) ===", flush=True)
    for n in [64, 128, 256, 512, 1024]:
        for k in ["ch2", "ch3", "ch4", "ch5", "ch6"]:
            th = 12 if k == "ch6" else 1
            for s in range(1, SAMPLES + 1):
                r = run_point(env, k, n, MIN_SEC, th, validate=0)
                r["sweep"] = "size_n"
                r["sample"] = s
                rows.append(r)

    print("\n=== 3. Varredura de UNROLL (1, 2, 4, 8) em ch4 (N=512) ===", flush=True)
    for k in ["ch4_u1", "ch4_u2", "ch4_u4", "ch4_u8"]:
        for s in range(1, SAMPLES + 1):
            r = run_point(env, k, 512, MIN_SEC, 1, validate=0)
            r["sweep"] = "unroll"
            r["sample"] = s
            rows.append(r)

    print("\n=== 4. Varredura de BLOCKSIZE (16, 32, 64, 128) em ch5 (N=512) ===", flush=True)
    for k in ["ch5_b16", "ch5_b32", "ch5_b64", "ch5_b128"]:
        for s in range(1, SAMPLES + 1):
            r = run_point(env, k, 512, MIN_SEC, 1, validate=0)
            r["sweep"] = "blocksize"
            r["sample"] = s
            rows.append(r)

    print("\n=== 5. Escalabilidade OpenMP (1, 2, 4, 6, 8, 12 threads) em ch6 ===", flush=True)
    for n in [512, 1024]:
        for th in [1, 2, 4, 6, 8, 12]:
            for s in range(1, SAMPLES + 1):
                r = run_point(env, "ch6", n, MIN_SEC, th, validate=0)
                r["sweep"] = f"threads_n{n}"
                r["sample"] = s
                rows.append(r)

    fields = ["sweep", "sample", "kernel", "n", "unroll", "blocksize", "threads", "reps", "elapsed", "gflops"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    try:
        os.remove(EXE)
    except OSError:
        pass

    grouped = defaultdict(list)
    for r in rows:
        key = (r["sweep"], r["kernel"], r["n"], r["unroll"], r["blocksize"], r["threads"])
        grouped[key].append(r["gflops"])

    print("\n=== RESUMO (Media +- DP GFLOPS) ===")
    for key, vals in grouped.items():
        m = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        print(f"{key[0]:12s} | {key[1]:8s} | N={key[2]:4d} | U={key[3]} | B={key[4]:3d} | T={key[5]:2d} | {m:7.2f} +- {sd:5.2f} GFLOPS")

if __name__ == "__main__":
    main()
