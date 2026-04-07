import subprocess
import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
import re

ARGS = ["--intercept-syscalls"]

VP = "rv64-basic-gemmini-vp"
VP_DIR = "../simulator"
VP_PATH = os.path.join(VP_DIR, VP)

TEST_DIR = "../models/build"
TEST = "basic_os_float-pk"
TEST_PATH = os.path.join(TEST_DIR, TEST) 

RESULT_DIR = "../results"

#Config 
DIM = 4 # 4 for float bit elements                                                        
# We start from row 0 as there we start loading data, if changed in template-pk, change here as well
SP_ROWS = 2 * DIM   # DIM for input, DIM for weights
ACC_ROWS = 0  # output is written in accumualtor
ELEM_BITS = 32
ACC_BITS =  32
TIMEOUT = 30


# Step 1: Golden run
golden = subprocess.run([VP_PATH, TEST_PATH] + ARGS, capture_output=True, text=True, timeout=TIMEOUT)
golden_output = golden.stdout


# Step 2: Build fault list
faults = []


# Permanent faults (no trigger)
for row in range(SP_ROWS):
    for col in range(DIM):
        for bit in range(ELEM_BITS):
            faults.append(("SP", "STUCK_AT_0", row, col, bit, -1))
            faults.append(("SP", "STUCK_AT_1", row, col, bit, -1))


print(f"Total faults to inject: {len(faults)}")

# Step 3: Run in parallel
# define the function to run one fault injection and classify the result
def run_fault(target, model, row, col, bit, trigger):
    """Run one fault injection, return classification."""
    cfg = f"{target} {model} {row} {col} {bit} {trigger}"
    cfg_file = f"/tmp/fault_{os.getpid()}_{target}_{row}_{col}_{bit}_{trigger}.cfg"
    
    with open(cfg_file, "w") as f:
        f.write(cfg + "\n")
    
    try:
        result = subprocess.run(
            [VP_PATH, TEST_PATH] + ARGS + ["--fault-config", cfg_file],
            capture_output=True, text=True, timeout=TIMEOUT
        )
        if result.stdout == golden_output:
            classification = "MASKED"
        else:
            classification = "SDC"
    except subprocess.TimeoutExpired:
        classification = "DUE_TIMEOUT"
    except Exception:
        classification = "DUE_CRASH"
    finally:
        os.remove(cfg_file)
    
    return {
        "target": target, "model": model,
        "row": row, "col": col, "bit": bit,
        "trigger": trigger, "result": classification
    }
    
results = []
start_time = time.time()
total = len(faults)
with ProcessPoolExecutor(max_workers=8) as executor:
    futures = {
        executor.submit(run_fault, *fault): fault 
        for fault in faults
    }
    for i, future in enumerate(as_completed(futures)):
        result = future.result()
        results.append(result)

        done = i + 1
        elapsed = time.time() - start_time
        rate = done / elapsed
        eta = (total - done) / rate if rate > 0 else 0
        pct = 100 * done / total
        bar = '█' * int(pct // 2) + '░' * (50 - int(pct // 2))
        print(f"\r{bar} {pct:5.1f}% ({done}/{total}) ETA: {int(eta)}s", end='', flush=True)


# Step 4: Save results
with open(os.path.join(RESULT_DIR, "fi_campaign_basic_os_data.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["target", "model", "row", "col", "bit", "trigger", "result"])
    writer.writeheader()
    writer.writerows(results)

# Step 5: Summary
masked = sum(1 for r in results if r["result"] == "MASKED")
sdc = sum(1 for r in results if r["result"] == "SDC")
due = sum(1 for r in results if r["result"].startswith("DUE"))
total = len(results)

summary = f"""Results:
  MASKED:  {masked} ({100*masked/total:.1f}%)
  SDC:     {sdc} ({100*sdc/total:.1f}%)
  DUE:     {due} ({100*due/total:.1f}%)
  Total:   {total}"""

print(summary)

with open(os.path.join(RESULT_DIR, "fi_summary_basic_os_data.txt"), "w") as f:
    f.write(summary)

