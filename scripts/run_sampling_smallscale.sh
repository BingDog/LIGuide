#!/bin/bash

CONFIG="configs/noise_guide_multi/sampling_guided_ba_1.yml"
BATCH_SIZE=10
START_ID=59
END_ID=99

LOG_DIR="logs_sampling_smallscale_full"
mkdir -p ${LOG_DIR}

echo "[$(date)] Start small-scale sampling: proteins ${START_ID} to ${END_ID}" | tee -a ${LOG_DIR}/summary.log

for ID in $(seq ${START_ID} ${END_ID}); do
    echo "[$(date)] Start sampling protein ${ID}" | tee -a ${LOG_DIR}/summary.log
    START_TIME=$(date +%s)

    python -u scripts/sample_multi_guided_diffusion.py \
        ${CONFIG} \
        --data_id ${ID} \
        --batch_size ${BATCH_SIZE} \
        2>&1 | tee ${LOG_DIR}/sample_${ID}.log

    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))

    if [ ${PIPESTATUS[0]} -ne 0 ]; then
        echo "[$(date)] Sampling failed for protein ${ID}, elapsed ${ELAPSED}s" | tee -a ${LOG_DIR}/failed_ids.log
    else
        echo "[$(date)] Sampling finished for protein ${ID}, elapsed ${ELAPSED}s" | tee -a ${LOG_DIR}/summary.log
    fi
done

echo "[$(date)] All small-scale sampling finished." | tee -a ${LOG_DIR}/summary.log