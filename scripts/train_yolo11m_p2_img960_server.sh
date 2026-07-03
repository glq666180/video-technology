#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

RUN_NAME="train_all_countries_yolo11m_p2_img960"
DATA_YAML="data/road_damage.yaml"
MODEL_YAML="models/yolo11m-p2.yaml"
PRETRAINED="yolo11m.pt"
EPOCHS=50
IMGSZ=960
BATCH=8
DEVICE=0
WORKERS=4

echo "== Road damage YOLO11m-P2 img960 training =="
echo "Project dir: $(pwd)"
echo "Run name: ${RUN_NAME}"
echo "Data yaml: ${DATA_YAML}"
echo "Model yaml: ${MODEL_YAML}"
echo "Pretrained: ${PRETRAINED}"
echo "Image size: ${IMGSZ}"
echo "Batch size: ${BATCH}"
echo "Device: ${DEVICE}"

if [[ ! -f "${DATA_YAML}" ]]; then
  echo "Dataset yaml not found: ${DATA_YAML}"
  exit 1
fi

if [[ ! -f "${MODEL_YAML}" ]]; then
  echo "Model yaml not found: ${MODEL_YAML}"
  exit 1
fi

python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

python scripts/02_train_yolo1.py \
  --data "${DATA_YAML}" \
  --model "${MODEL_YAML}" \
  --pretrained "${PRETRAINED}" \
  --epochs "${EPOCHS}" \
  --batch "${BATCH}" \
  --imgsz "${IMGSZ}" \
  --device "${DEVICE}" \
  --workers "${WORKERS}" \
  --name "${RUN_NAME}" \
  --exist-ok

BEST_WEIGHTS="runs/detect/${RUN_NAME}/weights/best.pt"
if [[ ! -f "${BEST_WEIGHTS}" ]]; then
  echo "Best weights not found after training: ${BEST_WEIGHTS}"
  exit 1
fi

python scripts/09_eval_yolo.py \
  --model "${BEST_WEIGHTS}" \
  --data "${DATA_YAML}" \
  --split test \
  --imgsz "${IMGSZ}" \
  --batch "${BATCH}" \
  --device "${DEVICE}" \
  --name "test_eval_${RUN_NAME}" \
  --out-summary "outputs/csv/test_eval_${RUN_NAME}_summary.csv" \
  --out-per-class "outputs/csv/test_eval_${RUN_NAME}_per_class.csv"

echo "== Finished =="
echo "Weights: ${BEST_WEIGHTS}"
echo "Summary CSV: outputs/csv/test_eval_${RUN_NAME}_summary.csv"
echo "Per-class CSV: outputs/csv/test_eval_${RUN_NAME}_per_class.csv"
