# 服务器训练说明：YOLO11m + imgsz=960 模型增强实验

## 1. 实验目的

本实验用于和现有 YOLOv8n 主模型做模型能力对比。

已有主模型：

```text
YOLOv8n + 全量六地区数据 + imgsz=640 + batch=8 + epochs=50
```

分辨率增强实验：

```text
YOLOv8n + 全量六地区数据 + imgsz=960 + batch=8 + epochs=50
```

本次模型增强实验：

```text
YOLO11m + 全量六地区数据 + imgsz=960 + batch=8 + epochs=50
```

这样报告中可以拆开分析两个问题：

1. 提高输入分辨率是否改善细裂缝检测。
2. 换用更强模型 YOLO11m 后，mAP、Recall 和各类别指标是否进一步提升。

## 2. 服务器目录要求

进入项目根目录：

```bash
cd road_damage_project/road_damage_project
```

确认至少存在：

```text
data/road_damage.yaml
data/images/train
data/images/val
data/images/test
data/labels/train
data/labels/val
data/labels/test
scripts/02_train_yolo.py
scripts/09_eval_yolo.py
scripts/train_yolo11m_img960_server.sh
```

如果服务器可以联网，Ultralytics 会在首次训练时自动下载 `yolo11m.pt`。如果服务器不能联网，需要提前把 `yolo11m.pt` 上传到项目根目录。

## 3. 检查环境

```bash
pip install -U -r requirements.txt
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "from ultralytics import YOLO; YOLO('yolo11m.pt'); print('yolo11m ok')"
```

如果最后一条命令无法下载权重，就手动上传 `yolo11m.pt`。

## 4. 一键训练和测试集评估

推荐直接运行：

```bash
bash scripts/train_yolo11m_img960_server.sh
```

脚本会自动执行：

1. 训练 `train_all_countries_yolo11m_img960`
2. 使用测试集评估 `best.pt`
3. 导出总体指标和各类别指标 CSV

训练完成后重点下载：

```text
runs/detect/train_all_countries_yolo11m_img960/
outputs/csv/test_eval_train_all_countries_yolo11m_img960_summary.csv
outputs/csv/test_eval_train_all_countries_yolo11m_img960_per_class.csv
```

## 5. 手动训练命令

```bash
python scripts/02_train_yolo.py \
  --data data/road_damage.yaml \
  --model yolo11m.pt \
  --epochs 50 \
  --batch 8 \
  --imgsz 960 \
  --device 0 \
  --workers 4 \
  --name train_all_countries_yolo11m_img960 \
  --exist-ok
```

训练完成后评估测试集：

```bash
python scripts/09_eval_yolo.py \
  --model runs/detect/train_all_countries_yolo11m_img960/weights/best.pt \
  --data data/road_damage.yaml \
  --split test \
  --imgsz 960 \
  --batch 8 \
  --device 0 \
  --name test_eval_train_all_countries_yolo11m_img960 \
  --out-summary outputs/csv/test_eval_train_all_countries_yolo11m_img960_summary.csv \
  --out-per-class outputs/csv/test_eval_train_all_countries_yolo11m_img960_per_class.csv
```

## 6. 显存不足处理

24GB 显存可以先尝试 `batch=8`。如果出现 CUDA out of memory，把 batch 降到 4：

```bash
python scripts/02_train_yolo.py \
  --data data/road_damage.yaml \
  --model yolo11m.pt \
  --epochs 50 \
  --batch 4 \
  --imgsz 960 \
  --device 0 \
  --workers 4 \
  --name train_all_countries_yolo11m_img960_b4 \
  --exist-ok
```

如果 batch 改为 4，后续评估也建议使用 `--batch 4`，并在报告中如实写明配置。

## 7. 断点续跑

如果训练中断，可以用 `last.pt` 继续：

```bash
python scripts/02_train_yolo.py \
  --data data/road_damage.yaml \
  --model runs/detect/train_all_countries_yolo11m_img960/weights/last.pt \
  --epochs 50 \
  --batch 8 \
  --imgsz 960 \
  --device 0 \
  --workers 4 \
  --name train_all_countries_yolo11m_img960 \
  --exist-ok
```

## 8. 报告对比方式

建议在报告中使用如下对比表：

| 实验 | 模型 | imgsz | batch | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|
| 基准模型 | YOLOv8n | 640 | 8 | 0.6071 | 0.5703 | 0.6007 | 0.3100 |
| 分辨率增强 | YOLOv8n | 960 | 8 | 待填写 | 待填写 | 待填写 | 待填写 |
| 模型增强 | YOLO11m | 960 | 8 | 待填写 | 待填写 | 待填写 | 待填写 |

结论不要预设 YOLO11m 一定更好，应根据测试集 `mAP50`、`mAP50-95`、`Recall` 和各类别指标判断。

