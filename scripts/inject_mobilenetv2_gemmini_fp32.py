import subprocess
import csv
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
import re

ARGS = ["--intercept-syscalls"]

VP = "rv64-basic-gemmini-vp"
VP_trace = "rv64-basic-gemmini-vp-trace-on"
VP_DIR = "../simulator"
VP_PATH = os.path.join(VP_DIR, VP)
VP_TRACE_PATH = os.path.join(VP_DIR, VP_trace)

TEST_DIR = "../models/build"
TEST = "mobilenetv2_imagenet_gemmini-pk"
TEST_PATH = os.path.join(TEST_DIR, TEST)

RESULT_DIR = "../results"
os.makedirs(RESULT_DIR, exist_ok=True)

# Gemmini FP32 config
DIM = 4
BANK_NUM = 4
BANK_ROWS = 4096
SP_ROWS = BANK_NUM * BANK_ROWS  # 16384 total scratchpad rows
ACC_ROWS = 4096
ELEM_BITS = 32  # float32
ACC_BITS = 32   # float32 accumulator

# IEEE 754 float32 bit ranges:
#   Bit 31:     Sign
#   Bits 30-23: Exponent (8 bits)
#   Bits 22-0:  Mantissa (23 bits)
# Target only sign + exponent bits (23-31) for high-impact faults
TARGET_BITS = list(range(23, 32))  # [23, 24, ..., 31]

# Fault injection campaign config
NUM_DATA_FAULTS = 10000    # data path faults (SP + ACC)
NUM_CTRL_FAULTS = 100    # control path faults (GEM_RS1 + GEM_RS2)
SP_FRACTION = 0.5         # 50% SP, 50% ACC for data faults
NUM_SP_FAULTS = int(NUM_DATA_FAULTS * SP_FRACTION)
NUM_ACC_FAULTS = NUM_DATA_FAULTS - NUM_SP_FAULTS
TIMEOUT = 600             # longer timeout for MobileNetV2 inference

# Control path bit definitions per instruction type (IEEE 754 fp32 config)
# Each entry: (target, bit_list) pairs per instruction keyword
CTRL_FAULT_DEFS = {
    "config_ex": {
        "GEM_RS1": [2, 3, 4, 5, 6, 7, 8, 9] + list(range(16, 32)),  # dataflow, act, transpose, A_stride
        "GEM_RS2": list(range(0, 32)) + list(range(48, 64)),          # right_shift, C_stride
    },
    "config_mvin": {
        "GEM_RS1": [2, 3, 4] + list(range(32, 64)),  # acc_type, stride_target, mvin_scale
        "GEM_RS2": list(range(0, 64)),                # DRAM stride
    },
    "config_mvout": {
        "GEM_RS1": list(range(3, 6)) + list(range(32, 64)),  # activation, acc_scale
        "GEM_RS2": list(range(0, 64)),                        # DRAM stride
    },
    "preload": {
        "GEM_RS1": list(range(0, 29)) + [31] + list(range(32, 64)),       # B/D addr, M flag, dims
        "GEM_RS2": list(range(0, 29)) + [30, 31] + list(range(32, 64)),   # C addr, A/M flags, dims
    },
    "compute": {
        "GEM_RS1": list(range(0, 29)) + [31] + list(range(32, 64)),  # A addr, M flag, dims
        "GEM_RS2": list(range(0, 29)) + [31] + list(range(32, 64)),  # D/B addr, M flag, dims
    },
    "mvin": {
        "GEM_RS1": list(range(0, 64)),                                # DRAM source addr
        "GEM_RS2": list(range(0, 29)) + [31] + list(range(32, 64)),   # SP/ACC dest, M flag, dims
    },
    "mvout": {
        "GEM_RS1": list(range(0, 64)),                                # DRAM dest addr
        "GEM_RS2": list(range(0, 29)) + [31] + list(range(32, 64)),   # SP/ACC source, M flag, dims
    },
    "flush": {
        "GEM_RS1": [0],  # skip flag
    },
}

SEED = 42
random.seed(SEED)

# Step 0: Extract gemmini instruction triggers from trace
print("Running trace to extract gemmini instruction triggers...")
trace_result = subprocess.run(
    [VP_TRACE_PATH, TEST_PATH] + ARGS,
    capture_output=True, text=True, timeout=TIMEOUT
)
trace_output = trace_result.stdout + trace_result.stderr

TRIGGERS = {}
for line in trace_output.splitlines():
    match = re.search(r'\[GEMMINI\]\s+(.+?):\s+instr count\s*=\s*(\d+)', line)
    if match:
        name = match.group(1).strip()
        instret = int(match.group(2))
        TRIGGERS[instret] = name

# Also capture fence from RISCV trace
for line in trace_output.splitlines():
    match = re.search(r'\[RISCV\]\s+(.+?):\s+instr count\s*=\s*(\d+)', line)
    if match:
        name = match.group(1).strip()
        instret = int(match.group(2))
        TRIGGERS[instret] = name

# Filter to compute and mvout instructions only
DATA_TRIGGERS = {k: v for k, v in TRIGGERS.items()
                 if any(x in v for x in ["compute", "mvout"])
                 and "config" not in v
                 }

print(f"Data triggers found: {len(DATA_TRIGGERS)}")
for instret, name in sorted(DATA_TRIGGERS.items()):
    print(f"  {instret}: {name}")

if len(DATA_TRIGGERS) == 0:
    print("ERROR: No data triggers found. Check trace output.")
    exit(1)

trigger_list = list(DATA_TRIGGERS.keys())

# Also collect ALL gemmini triggers (including config) for control path faults
ALL_TRIGGERS = {k: v for k, v in TRIGGERS.items()
                if any(x in v for x in ["mvin", "preload", "compute", "mvout",
                                         "config_ex", "config_mvin", "config_mvout"])}

print(f"\nAll gemmini triggers (for control path): {len(ALL_TRIGGERS)}")

# Build per-instruction trigger lists
def get_triggers_for(keyword):
    """Get trigger instrets matching a keyword."""
    if keyword == "mvin":
        # mvin but not config_mvin
        return [k for k, v in ALL_TRIGGERS.items() if v.startswith("mvin")]
    elif keyword == "mvout":
        return [k for k, v in ALL_TRIGGERS.items() if "mvout" in v and "config" not in v]
    else:
        return [k for k, v in ALL_TRIGGERS.items() if keyword in v]

# # Build lightweight control path fault index (no full cartesian product)
# ctrl_instr_pool = []  # list of (instr_type, triggers, target, bits)
# ctrl_space = 0
# for instr_type, target_bits in CTRL_FAULT_DEFS.items():
#     triggers = get_triggers_for(instr_type)
#     if not triggers:
#         continue
#     for target, bits in target_bits.items():
#         ctrl_instr_pool.append((triggers, target, bits))
#         ctrl_space += len(triggers) * len(bits)
#
# print(f"Control path fault space: {ctrl_space} possible faults")
#
# def sample_ctrl_fault():
#     """Sample one random control path fault without building full pool."""
#     triggers, target, bits = random.choice(ctrl_instr_pool)
#     bit = random.choice(bits)
#     trigger = random.choice(triggers)
#     return (target, bit, trigger)
ctrl_space = 0

# Step 1: Golden run
print("\nRunning golden (fault-free) execution...")
golden = subprocess.run(
    [VP_PATH, TEST_PATH] + ARGS,
    capture_output=True, text=True, timeout=TIMEOUT
)
golden_output = golden.stdout
print(f"Golden output length: {len(golden_output)} chars")

# Step 2: Build random fault list
# Split 50% transient (BIT_FLIP) / 50% permanent (25% STUCK_AT_0 + 25% STUCK_AT_1)
FAULT_MODELS = ["BIT_FLIP", "BIT_FLIP", "STUCK_AT_0", "STUCK_AT_1"]


print(f"\nGenerating {NUM_DATA_FAULTS} data path faults ({NUM_SP_FAULTS} SP + {NUM_ACC_FAULTS} ACC)...")
print(f"  Split 50% transient (BIT_FLIP) / 50% permanent (25% STUCK_AT_0 + 25% STUCK_AT_1)")
faults = []

# Random SP faults — target sign + exponent bits only
for _ in range(NUM_SP_FAULTS):
    row = random.randint(0, SP_ROWS - 1)
    col = random.randint(0, DIM - 1)
    bit = random.choice(TARGET_BITS)
    model = random.choice(FAULT_MODELS)
    trigger = random.choice(trigger_list) if model == "BIT_FLIP" else -1
    faults.append(("SP", model, row, col, bit, trigger))

# Random ACC faults — target sign + exponent bits only
for _ in range(NUM_ACC_FAULTS):
    row = random.randint(0, ACC_ROWS - 1)
    col = random.randint(0, DIM - 1)
    bit = random.choice(TARGET_BITS)
    model = random.choice(FAULT_MODELS)
    trigger = random.choice(trigger_list) if model == "BIT_FLIP" else -1
    faults.append(("ACC", model, row, col, bit, trigger))

# # Random control path faults
# print(f"Generating {NUM_CTRL_FAULTS} control path faults...")
# print(f"  Split 100% transient (BIT_FLIP)")
# if len(ctrl_instr_pool) > 0:
#     for _ in range(NUM_CTRL_FAULTS):
#         target, bit, trigger = sample_ctrl_fault()
#         model = random.choice(FAULT_MODELS)
#         trigger_val = trigger if model == "BIT_FLIP" else -1
#         faults.append((target, model, 0, 0, bit, trigger_val))
# else:
#     print("WARNING: No control path fault candidates found, skipping.")

# Shuffle all faults together
random.shuffle(faults)

print(f"Total faults to inject: {len(faults)} ({NUM_DATA_FAULTS} data + {NUM_CTRL_FAULTS} control)")

# Step 3: Run fault injection in parallel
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
        if result.returncode != 0:
            classification = "DUE_CRASH"
        elif result.stdout == golden_output:
            classification = "MASKED"
        else:
            classification = "SDC"
    except subprocess.TimeoutExpired:
        classification = "DUE_TIMEOUT"
    except Exception:
        classification = "DUE_CRASH"
    finally:
        if os.path.exists(cfg_file):
            os.remove(cfg_file)

    return {
        "target": target, "model": model,
        "row": row, "col": col, "bit": bit,
        "trigger": trigger, "result": classification
    }

results = []
start_time = time.time()
total = len(faults)

print(f"\nStarting fault injection campaign ({total} faults)...")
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
        bar = '\u2588' * int(pct // 2) + '\u2591' * (50 - int(pct // 2))
        print(f"\r{bar} {pct:5.1f}% ({done}/{total}) ETA: {int(eta)}s", end='', flush=True)

print()

# Step 4: Save results
#csv_path = os.path.join(RESULT_DIR, "fi_campaign_lenet_gemmini_fp32.csv")
#with open(csv_path, "w", newline="") as f:
#    writer = csv.DictWriter(f, fieldnames=["target", "model", "row", "col", "bit", "trigger", "result"])
#    writer.writeheader()
#    writer.writerows(results)

# Step 5: Summary
elapsed_total = time.time() - start_time
masked = sum(1 for r in results if r["result"] == "MASKED")
sdc = sum(1 for r in results if r["result"] == "SDC")
due_timeout = sum(1 for r in results if r["result"] == "DUE_TIMEOUT")
due_crash = sum(1 for r in results if r["result"] == "DUE_CRASH")
due = due_timeout + due_crash
total = len(results)

# Breakdown by target
sp_results = [r for r in results if r["target"] == "SP"]
acc_results = [r for r in results if r["target"] == "ACC"]
rs1_results = [r for r in results if r["target"] == "GEM_RS1"]
rs2_results = [r for r in results if r["target"] == "GEM_RS2"]
ctrl_results = rs1_results + rs2_results
data_results = sp_results + acc_results

# Breakdown by fault model
sp_bf = [r for r in sp_results if r["model"] == "BIT_FLIP"]
sp_sa0 = [r for r in sp_results if r["model"] == "STUCK_AT_0"]
sp_sa1 = [r for r in sp_results if r["model"] == "STUCK_AT_1"]
acc_bf = [r for r in acc_results if r["model"] == "BIT_FLIP"]
acc_sa0 = [r for r in acc_results if r["model"] == "STUCK_AT_0"]
acc_sa1 = [r for r in acc_results if r["model"] == "STUCK_AT_1"]
ctrl_bf = [r for r in ctrl_results if r["model"] == "BIT_FLIP"]
ctrl_sa0 = [r for r in ctrl_results if r["model"] == "STUCK_AT_0"]
ctrl_sa1 = [r for r in ctrl_results if r["model"] == "STUCK_AT_1"]

def sdc_rate(rlist):
    if len(rlist) == 0:
        return 0, 0, "N/A"
    s = sum(1 for r in rlist if r["result"] == "SDC")
    return s, len(rlist), f"{100*s/len(rlist):.1f}%"

def due_rate(rlist):
    if len(rlist) == 0:
        return 0, 0, "N/A"
    d = sum(1 for r in rlist if r["result"].startswith("DUE"))
    return d, len(rlist), f"{100*d/len(rlist):.1f}%"

sp_sdc, sp_tot, sp_pct = sdc_rate(sp_results)
acc_sdc, acc_tot, acc_pct = sdc_rate(acc_results)
rs1_sdc, rs1_tot, rs1_pct = sdc_rate(rs1_results)
rs2_sdc, rs2_tot, rs2_pct = sdc_rate(rs2_results)
data_sdc, data_tot, data_pct = sdc_rate(data_results)
ctrl_sdc, ctrl_tot, ctrl_pct = sdc_rate(ctrl_results)

data_due, _, data_due_pct = due_rate(data_results)
ctrl_due, _, ctrl_due_pct = due_rate(ctrl_results)

# Per fault model breakdowns
sp_bf_sdc, sp_bf_tot, sp_bf_pct = sdc_rate(sp_bf)
sp_sa0_sdc, sp_sa0_tot, sp_sa0_pct = sdc_rate(sp_sa0)
sp_sa1_sdc, sp_sa1_tot, sp_sa1_pct = sdc_rate(sp_sa1)
acc_bf_sdc, acc_bf_tot, acc_bf_pct = sdc_rate(acc_bf)
acc_sa0_sdc, acc_sa0_tot, acc_sa0_pct = sdc_rate(acc_sa0)
acc_sa1_sdc, acc_sa1_tot, acc_sa1_pct = sdc_rate(acc_sa1)
ctrl_bf_sdc, ctrl_bf_tot, ctrl_bf_pct = sdc_rate(ctrl_bf)
ctrl_sa0_sdc, ctrl_sa0_tot, ctrl_sa0_pct = sdc_rate(ctrl_sa0)
ctrl_sa1_sdc, ctrl_sa1_tot, ctrl_sa1_pct = sdc_rate(ctrl_sa1)

# Per register per fault model
rs1_bf = [r for r in rs1_results if r["model"] == "BIT_FLIP"]
rs1_sa0 = [r for r in rs1_results if r["model"] == "STUCK_AT_0"]
rs1_sa1 = [r for r in rs1_results if r["model"] == "STUCK_AT_1"]
rs2_bf = [r for r in rs2_results if r["model"] == "BIT_FLIP"]
rs2_sa0 = [r for r in rs2_results if r["model"] == "STUCK_AT_0"]
rs2_sa1 = [r for r in rs2_results if r["model"] == "STUCK_AT_1"]

rs1_bf_sdc, rs1_bf_tot, rs1_bf_pct = sdc_rate(rs1_bf)
rs1_sa0_sdc, rs1_sa0_tot, rs1_sa0_pct = sdc_rate(rs1_sa0)
rs1_sa1_sdc, rs1_sa1_tot, rs1_sa1_pct = sdc_rate(rs1_sa1)
rs2_bf_sdc, rs2_bf_tot, rs2_bf_pct = sdc_rate(rs2_bf)
rs2_sa0_sdc, rs2_sa0_tot, rs2_sa0_pct = sdc_rate(rs2_sa0)
rs2_sa1_sdc, rs2_sa1_tot, rs2_sa1_pct = sdc_rate(rs2_sa1)

sp_bf_due, _, sp_bf_due_pct = due_rate(sp_bf)
sp_sa0_due, _, sp_sa0_due_pct = due_rate(sp_sa0)
sp_sa1_due, _, sp_sa1_due_pct = due_rate(sp_sa1)
acc_bf_due, _, acc_bf_due_pct = due_rate(acc_bf)
acc_sa0_due, _, acc_sa0_due_pct = due_rate(acc_sa0)
acc_sa1_due, _, acc_sa1_due_pct = due_rate(acc_sa1)
ctrl_bf_due, _, ctrl_bf_due_pct = due_rate(ctrl_bf)
ctrl_sa0_due, _, ctrl_sa0_due_pct = due_rate(ctrl_sa0)
ctrl_sa1_due, _, ctrl_sa1_due_pct = due_rate(ctrl_sa1)
rs1_bf_due, _, rs1_bf_due_pct = due_rate(rs1_bf)
rs1_sa0_due, _, rs1_sa0_due_pct = due_rate(rs1_sa0)
rs1_sa1_due, _, rs1_sa1_due_pct = due_rate(rs1_sa1)
rs2_bf_due, _, rs2_bf_due_pct = due_rate(rs2_bf)
rs2_sa0_due, _, rs2_sa0_due_pct = due_rate(rs2_sa0)
rs2_sa1_due, _, rs2_sa1_due_pct = due_rate(rs2_sa1)

# Compute fault space sizes
num_data_triggers = len(DATA_TRIGGERS)
num_ctrl_triggers = len(ALL_TRIGGERS)

# Data path: triggers × (SP_ROWS + ACC_ROWS) × DIM columns × ELEM_BITS
data_space_full = num_data_triggers * (SP_ROWS + ACC_ROWS) * DIM * ELEM_BITS
data_space_targeted = num_data_triggers * (SP_ROWS + ACC_ROWS) * DIM * len(TARGET_BITS)

# Control path: already computed above as ctrl_space

# Compute per-instruction control path breakdown
ctrl_breakdown = {}
for instr_type, target_bits in CTRL_FAULT_DEFS.items():
    triggers = get_triggers_for(instr_type)
    n_triggers = len(triggers)
    n_bits = sum(len(bits) for bits in target_bits.values())
    n_targets = len(target_bits)
    space = n_triggers * n_bits
    if n_triggers > 0:
        ctrl_breakdown[instr_type] = (n_triggers, n_bits, n_targets, space)

ctrl_breakdown_str = ""
for instr, (n_trig, n_bits, n_tgt, space) in sorted(ctrl_breakdown.items()):
    ctrl_breakdown_str += f"    {instr:15s}: {n_trig:4d} triggers x {n_bits:4d} bits ({n_tgt} targets) = {space:8d} faults\n"

# Sampling percentages
data_sample_pct = 100 * NUM_DATA_FAULTS / data_space_targeted if data_space_targeted > 0 else 0
ctrl_sample_pct = 100 * NUM_CTRL_FAULTS / ctrl_space if ctrl_space > 0 else 0

# Time breakdown
time_per_fault = elapsed_total / total if total > 0 else 0
data_time_est = time_per_fault * data_tot
ctrl_time_est = time_per_fault * ctrl_tot

summary = f"""
===============================================================
  Fault Injection Campaign: LeNet MNIST on Gemmini FP32
===============================================================

--- Hardware Configuration ---
  DIM:       {DIM}
  SP:        {BANK_NUM} banks x {BANK_ROWS} rows = {SP_ROWS} rows, {DIM} cols/row, {ELEM_BITS}-bit elements
  ACC:       {ACC_ROWS} rows, {DIM} cols/row, {ACC_BITS}-bit elements
  Seed:      {SEED}

--- Fault Space ---
  Data path (SP + ACC):
    Triggers (mvin/preload/compute/mvout): {num_data_triggers}
    SP size:       {SP_ROWS} rows x {DIM} cols x {ELEM_BITS} bits = {SP_ROWS * DIM * ELEM_BITS:,} bit-locations
    ACC size:      {ACC_ROWS} rows x {DIM} cols x {ACC_BITS} bits = {ACC_ROWS * DIM * ACC_BITS:,} bit-locations
    Full space:    {num_data_triggers} triggers x {(SP_ROWS + ACC_ROWS) * DIM * ELEM_BITS:,} bits = {data_space_full:,} faults
    Targeted space (sign+exp only, {len(TARGET_BITS)} bits): {data_space_targeted:,} faults
    Sampled:       {NUM_DATA_FAULTS:,} / {data_space_targeted:,} ({data_sample_pct:.4f}%)

  Control path (GEM_RS1 + GEM_RS2):
    All gemmini triggers: {num_ctrl_triggers}
    Per-instruction breakdown:
{ctrl_breakdown_str}    Total space:   {ctrl_space:,} faults
    Sampled:       {NUM_CTRL_FAULTS:,} / {ctrl_space:,} ({ctrl_sample_pct:.4f}%)

--- Campaign Summary ---
  Total faults injected: {total:,}
    Data path:    {data_tot:,} ({100*data_tot/total:.1f}%)
    Control path: {ctrl_tot:,} ({100*ctrl_tot/total:.1f}%)
  Duration:       {elapsed_total:.1f}s ({time_per_fault:.2f}s/fault, {total/elapsed_total:.1f} faults/s)

--- Overall Results ---
  MASKED:      {masked:6d} ({100*masked/total:.1f}%)
  SDC:         {sdc:6d} ({100*sdc/total:.1f}%)
  DUE_TIMEOUT: {due_timeout:6d} ({100*due_timeout/total:.1f}%)
  DUE_CRASH:   {due_crash:6d} ({100*due_crash/total:.1f}%)

--- Data Path Results ({data_tot} faults) ---
  SP  SDC: {sp_sdc:6d} / {sp_tot:6d} ({sp_pct})
  ACC SDC: {acc_sdc:6d} / {acc_tot:6d} ({acc_pct})
  DUE:     {data_due:6d} / {data_tot:6d} ({data_due_pct})
  Time:    ~{data_time_est:.1f}s

  SP by fault model:
    BIT_FLIP:   SDC {sp_bf_sdc:5d} / {sp_bf_tot:5d} ({sp_bf_pct})  DUE {sp_bf_due} ({sp_bf_due_pct})
    STUCK_AT_0: SDC {sp_sa0_sdc:5d} / {sp_sa0_tot:5d} ({sp_sa0_pct})  DUE {sp_sa0_due} ({sp_sa0_due_pct})
    STUCK_AT_1: SDC {sp_sa1_sdc:5d} / {sp_sa1_tot:5d} ({sp_sa1_pct})  DUE {sp_sa1_due} ({sp_sa1_due_pct})

  ACC by fault model:
    BIT_FLIP:   SDC {acc_bf_sdc:5d} / {acc_bf_tot:5d} ({acc_bf_pct})  DUE {acc_bf_due} ({acc_bf_due_pct})
    STUCK_AT_0: SDC {acc_sa0_sdc:5d} / {acc_sa0_tot:5d} ({acc_sa0_pct})  DUE {acc_sa0_due} ({acc_sa0_due_pct})
    STUCK_AT_1: SDC {acc_sa1_sdc:5d} / {acc_sa1_tot:5d} ({acc_sa1_pct})  DUE {acc_sa1_due} ({acc_sa1_due_pct})

--- Control Path Results ({ctrl_tot} faults) ---
  RS1 SDC: {rs1_sdc:6d} / {rs1_tot:6d} ({rs1_pct})
  RS2 SDC: {rs2_sdc:6d} / {rs2_tot:6d} ({rs2_pct})
  DUE:     {ctrl_due:6d} / {ctrl_tot:6d} ({ctrl_due_pct})
  Time:    ~{ctrl_time_est:.1f}s

  Control by fault model (combined RS1+RS2):
    BIT_FLIP:   SDC {ctrl_bf_sdc:5d} / {ctrl_bf_tot:5d} ({ctrl_bf_pct})  DUE {ctrl_bf_due} ({ctrl_bf_due_pct})
    STUCK_AT_0: SDC {ctrl_sa0_sdc:5d} / {ctrl_sa0_tot:5d} ({ctrl_sa0_pct})  DUE {ctrl_sa0_due} ({ctrl_sa0_due_pct})
    STUCK_AT_1: SDC {ctrl_sa1_sdc:5d} / {ctrl_sa1_tot:5d} ({ctrl_sa1_pct})  DUE {ctrl_sa1_due} ({ctrl_sa1_due_pct})

  RS1 by fault model:
    BIT_FLIP:   SDC {rs1_bf_sdc:5d} / {rs1_bf_tot:5d} ({rs1_bf_pct})  DUE {rs1_bf_due} ({rs1_bf_due_pct})
    STUCK_AT_0: SDC {rs1_sa0_sdc:5d} / {rs1_sa0_tot:5d} ({rs1_sa0_pct})  DUE {rs1_sa0_due} ({rs1_sa0_due_pct})
    STUCK_AT_1: SDC {rs1_sa1_sdc:5d} / {rs1_sa1_tot:5d} ({rs1_sa1_pct})  DUE {rs1_sa1_due} ({rs1_sa1_due_pct})

  RS2 by fault model:
    BIT_FLIP:   SDC {rs2_bf_sdc:5d} / {rs2_bf_tot:5d} ({rs2_bf_pct})  DUE {rs2_bf_due} ({rs2_bf_due_pct})
    STUCK_AT_0: SDC {rs2_sa0_sdc:5d} / {rs2_sa0_tot:5d} ({rs2_sa0_pct})  DUE {rs2_sa0_due} ({rs2_sa0_due_pct})
    STUCK_AT_1: SDC {rs2_sa1_sdc:5d} / {rs2_sa1_tot:5d} ({rs2_sa1_pct})  DUE {rs2_sa1_due} ({rs2_sa1_due_pct})
===============================================================
"""

print(summary)

summary_path = os.path.join(RESULT_DIR, "fi_summary_mobilenetv2_imagenet_gemmini_fp32_dataAll_200k.txt")
with open(summary_path, "w") as f:
    f.write(summary)

print(summary)
#print(f"Results saved to: {csv_path}")
print(f"Summary saved to: {summary_path}")
