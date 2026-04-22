#!/bin/bash
# ========== CONFIGURE HERE ==========
NUM_RUNS=10
NOTEBOOK="TO_stand"
LOGFILE="run_log.txt"
OUT_DIR="Experiments_Complex/LongHorizon"
# =====================================

# -------- GPU allocation --------
# Pick GPU 1 (the free H100) for all notebook runs
export CUDA_VISIBLE_DEVICES=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# =====================================


# Find the last completed cant_blind_withJSON folder
START=1
for i in $(seq 1 $NUM_RUNS); do
    if [ -d "${OUT_DIR}/cant_blind_withJSON${i}" ]; then
        START=$((i + 1))
    fi
done

echo "Resuming from cant_blind_withJSON${START}" | tee -a "$LOGFILE"

for i in $(seq $START $NUM_RUNS); do
    echo "=========================================" | tee -a "$LOGFILE"
    echo "  RUN ${i}/${NUM_RUNS} — basename = cant_blind_withJSON${i}" | tee -a "$LOGFILE"
    echo "  Started: $(date)" | tee -a "$LOGFILE"
    echo "=========================================" | tee -a "$LOGFILE"
    # Create a temp copy with basename swapped
    cp ${NOTEBOOK}.py ${NOTEBOOK}_run.py
    sed -i "s/basename = .*/basename = \"cant_blind_withJSON${i}\"/" ${NOTEBOOK}_run.py
    # Run it and capture output
    python ${NOTEBOOK}_run.py 2>&1 | tee "cant_blind_withJSON${i}_run_output.txt"
    echo "  ✅ Run ${i}/${NUM_RUNS} complete: $(date)" | tee -a "$LOGFILE"
    echo "" | tee -a "$LOGFILE"
done
# Clean up
rm -f ${NOTEBOOK}_run.py
echo "=========================================" | tee -a "$LOGFILE"
echo "All ${NUM_RUNS} runs complete: $(date)" | tee -a "$LOGFILE"
echo "=========================================" | tee -a "$LOGFILE"