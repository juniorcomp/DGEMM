import subprocess
import argparse
import re
import csv
import os
import sys
import math
from datetime import datetime

# Returned only for the GPU script's explicit CUDA-unavailable exit status.
UNAVAILABLE = object()

# Define the configurations for each algorithm version
# --- FIXES APPLIED TO 'path' ENTRIES ---
CONFIG = {
    "chapter1": {
        "path": "Chapter1/main_algorithm.py",
        "type": "python",
        "interpreter": sys.executable,
        "requires_compile": False,
    },
    "chapter2": {
        "path": "Chapter2/program.exe",  # CHANGED: from main_algorithm.exe
        "type": "c",
        "requires_compile": True,
    },
    "chapter3": {
        "path": "Chapter3/program.exe",  # CHANGED: from main_algorithm.exe
        "type": "c",
        "requires_compile": True,
    },
    "chapter4": {
        "path": "Chapter4/program.exe",  # CHANGED: from main_algorithm.exe
        "type": "c",
        "requires_compile": True,
    },
    "chapter5": {
        "path": "Chapter5/program.exe",  # CHANGED: from main_algorithm.exe
        "type": "c",
        "requires_compile": True,
    },
    "chapter6": {
        "path": "Chapter6/program.exe",  # CHANGED: from main_algorithm.exe
        "type": "c",
        "requires_compile": True,
    },
    "mkl": {
        "path": "MKL/run.bat",
        "type": "bat",
        "requires_compile": True, # 'make mkl' handles this
    },
    "pytorch_cpu": {
        "path": "PyTorch_CPU/main_algorithm.py",
        "type": "python",
        "interpreter": os.environ.get("DGEMM_PYTHON", sys.executable),
        "requires_compile": False,
    },
    "pytorch_gpu": {
        "path": "PyTorch_GPU/main_algorithm.py",  # CHANGED: from PyTorch/
        "type": "python",
        "interpreter": os.environ.get("DGEMM_PYTHON", sys.executable),
        "requires_compile": False,
    },
}

def compile_code(version):
    """Run make for every compiled version, including MKL; rebuild stale binaries."""
    config = CONFIG[version]
    if not config["requires_compile"]:
        return True
    target = {"chapter2": "ch2", "chapter3": "ch3", "chapter4": "ch4",
              "chapter5": "ch5", "chapter6": "ch6", "mkl": "mkl"}[version]
    try:
        result = subprocess.run(
            ["make", target], check=True, capture_output=True, text=True,
            cwd=os.path.dirname(os.path.abspath(__file__)))
        print(result.stdout)
    except (subprocess.CalledProcessError, FileNotFoundError) as error:
        print(f"--- ERROR: Compilation of {version} failed: {error} ---")
        if isinstance(error, subprocess.CalledProcessError):
            print(error.stderr)
        return False
    return True


def run_and_parse(version):
    """Runs the specified algorithm a single time and parses its output."""
    config = CONFIG[version]
    
    command = []
    run_cwd = os.path.dirname(os.path.abspath(__file__))
    
    # Use os.path.join to create a full, OS-agnostic path to the executable/script
    executable_path = os.path.join(run_cwd, config["path"])

    if config["type"] == "python":
        command = [config["interpreter"], executable_path]
    elif config["type"] == "c":
        command = [executable_path]
    elif config["type"] == "bat":
        command = [executable_path]
        run_cwd = os.path.dirname(executable_path)
    else:
        raise ValueError(f"Unknown type {config['type']} for version {version}")

    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, cwd=run_cwd)
        output = result.stdout
        print(output)

        n_match = re.search(r"Fixed N: (\d+)", output)
        mult_match = re.search(r"Number of multiplications performed: (\d+)", output)
        # --- FIX: Made the regex specific to avoid greedy matching across lines ---
        time_match = re.search(r"Total computation time: ([\d.]+) seconds", output)

        if n_match and mult_match and time_match:
            n = int(n_match.group(1))
            mults = int(mult_match.group(1))
            time = float(time_match.group(1))

            if n <= 0 or mults <= 0 or not math.isfinite(time) or time <= 0:
                print(f"--- ERROR: Invalid or empty measurement for {version}. ---")
                return None
            
            gflops = (2 * (n**3) * mults) / (time * 1e9) if time > 0 else 0
            
            return {
                "version": version,
                "n": n,
                "multiplications": mults,
                "total_time": time,
                "gflops": round(gflops, 2),
                "timestamp": datetime.now().isoformat()
            }
        else:
            print(f"--- ERROR: Could not parse output for {version}. ---")
            print("--- Raw Output ---")
            print(output)
            return None

    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        if (version == "pytorch_gpu" and isinstance(e, subprocess.CalledProcessError)
                and e.returncode == 3):
            print(f"--- UNAVAILABLE: {version}: CUDA is not available. ---")
            if e.stderr:
                print(e.stderr)
            return UNAVAILABLE
        print(f"--- ERROR: Failed to run {version}. ---")
        # Provide a more helpful error message for FileNotFoundError
        if isinstance(e, FileNotFoundError):
            print(f"File not found: {command[0]}")
        else:
            print(e)
            if hasattr(e, 'stderr'):
                print(e.stderr)
        return None

def main():
    parser = argparse.ArgumentParser(description="Run and collect performance results for matrix multiplication algorithms.")
    parser.add_argument("--versions", nargs="+", choices=list(CONFIG.keys()), default=list(CONFIG.keys()),
                        help=f"Which versions to run. Default is all. Available: {', '.join(CONFIG.keys())}")
    parser.add_argument("--num_iterations", type=int, default=1,
                        help="Number of times to run each version. Default is 1.")
    parser.add_argument("--output_csv", type=str, default="performance_results.csv",
                        help="Path to the output CSV file.")
    
    args = parser.parse_args()

    if args.num_iterations <= 0:
        parser.error("--num_iterations must be greater than zero")

    valid_versions = args.versions
    completed_runs = 0
    failed_runs = 0
    unavailable_runs = 0

    file_exists = os.path.isfile(args.output_csv)
    with open(args.output_csv, 'a', newline='') as csvfile:
        # Add an 'iteration' column so every single run is logged separately
        fieldnames = ["version", "iteration", "n", "multiplications", "total_time", "gflops", "timestamp"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        for version in valid_versions:
            if not compile_code(version):
                failed_runs += args.num_iterations
                continue

            total_multiplications = 0
            total_time_spent = 0
            n_size = None
            successful_runs = 0

            print(f"--- Starting {args.num_iterations} iterations for {version}... ---")
            for i in range(args.num_iterations):
                iteration_num = i + 1
                print(f"--- Running iteration {iteration_num}/{args.num_iterations} for {version}... ---")
                result_data = run_and_parse(version)

                if result_data is UNAVAILABLE:
                    unavailable_runs += 1
                    print(f"--- Iteration {iteration_num} for {version} unavailable. Nothing to log. ---")
                elif result_data:
                    # Write this single iteration as its own CSV row
                    row = {
                        "version": version,
                        "iteration": iteration_num,
                        "n": result_data["n"],
                        "multiplications": result_data["multiplications"],
                        "total_time": result_data["total_time"],
                        "gflops": result_data["gflops"],
                        "timestamp": result_data["timestamp"],
                    }
                    writer.writerow(row)
                    csvfile.flush()
                    print(f"--- Logged iteration {iteration_num} for {version}. ---")

                    # Still keep running totals in case aggregate metrics are desired later
                    total_multiplications += result_data["multiplications"]
                    total_time_spent += result_data["total_time"]
                    if n_size is None:
                        n_size = result_data["n"]
                    successful_runs += 1
                    completed_runs += 1
                else:
                    failed_runs += 1
                    print(f"--- Iteration {iteration_num} for {version} failed. ---")

            if successful_runs > 1:
                # Optionally print an aggregate summary to console (not written to CSV)
                gflops = (2 * (n_size**3) * total_multiplications) / (total_time_spent * 1e9) if total_time_spent > 0 else 0
                print(f"--- Completed {successful_runs}/{args.num_iterations} successful iterations for {version}. Aggregate GFLOPS: {round(gflops,2)} ---")
            elif successful_runs == 1:
                print(f"--- Completed 1 successful iteration for {version}. ---")
            else:
                print(f"--- No successful iterations for {version}. Nothing to log. ---")

    print(f"--- Collection summary: {completed_runs} successful, "
          f"{failed_runs} failed, {unavailable_runs} unavailable. ---")
    # Every requested iteration must succeed for the collection to be complete.
    return 1 if failed_runs or unavailable_runs else 0

if __name__ == "__main__":
    sys.exit(main())
