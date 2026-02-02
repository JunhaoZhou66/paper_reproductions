#!/bin/bash
# Monitor BIGRec and LCRec training, run evaluations when complete

LOG_FILE="/tmp/monitor_training.log"
echo "Starting training monitor at $(date)" | tee $LOG_FILE

BIGREC_DONE=false
LCREC_DONE=false

while true; do
    # Check BIGRec
    if [ "$BIGREC_DONE" = false ]; then
        if ! pgrep -f "train.py.*beauty" > /dev/null 2>&1; then
            echo "[$(date)] BIGRec training finished!" | tee -a $LOG_FILE
            BIGREC_DONE=true

            # Run BIGRec evaluation
            echo "[$(date)] Running BIGRec evaluation..." | tee -a $LOG_FILE
            cd /workspace/paper_reproductions/BIGRec
            source venv/bin/activate
            export NCCL_P2P_DISABLE=1
            export NCCL_IB_DISABLE=1

            if [ -d "./model/beauty" ]; then
                CUDA_VISIBLE_DEVICES=0 python inference.py \
                    --base_model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
                    --lora_weights ./model/beauty \
                    --test_data_path ./data/beauty/test_1000.json \
                    --result_json_data ./beauty_result/beauty_result.json 2>&1 | tee /tmp/bigrec_eval.log
                echo "[$(date)] BIGRec evaluation complete" | tee -a $LOG_FILE
            fi
        else
            BIGREC_PROGRESS=$(tail -3 /tmp/bigrec.log 2>/dev/null | grep -oP '\d+/840' | tail -1)
            echo "[$(date)] BIGRec: $BIGREC_PROGRESS" | tee -a $LOG_FILE
        fi
    fi

    # Check LCRec
    if [ "$LCREC_DONE" = false ]; then
        if ! pgrep -f "lora_finetune_beauty" > /dev/null 2>&1; then
            echo "[$(date)] LCRec training finished!" | tee -a $LOG_FILE
            LCREC_DONE=true

            # Note: LCRec evaluation will be done separately
            echo "[$(date)] LCRec checkpoint saved at ./ckpt/Beauty/" | tee -a $LOG_FILE
        else
            LCREC_PROGRESS=$(tail -3 /tmp/lcrec.log 2>/dev/null | grep -oP '\d+/7110' | tail -1)
            echo "[$(date)] LCRec: $LCREC_PROGRESS" | tee -a $LOG_FILE
        fi
    fi

    # Check if both are done
    if [ "$BIGREC_DONE" = true ] && [ "$LCREC_DONE" = true ]; then
        echo "[$(date)] All training complete!" | tee -a $LOG_FILE
        break
    fi

    sleep 120  # Check every 2 minutes
done

echo "[$(date)] Monitor script finished" | tee -a $LOG_FILE
