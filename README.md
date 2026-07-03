# Road Damage Detection and Repair Priority Assessment

本项目是“综合视频技术实验”期末大作业，目标是实现一个面向道路巡检场景的道路病害检测、视频推理和维修优先级评估系统。

最终主算法为 **YOLO11m-P2**：在 YOLO11m 基础上增加 P2/4 小目标检测头，用于增强对细小裂缝、小尺度坑洞等道路病害的检测能力。

## 1. 项目功能

- RDD2022 多地区道路病害数据整理
- Pascal VOC XML 标注转 YOLO 格式
- YOLOv8n / YOLO11m / YOLO11m-P2 模型训练与对比
- 测试集正式评估和 per-class 指标导出
- 图像检测结果可视化
- 视频逐帧检测与平滑统计
- 基于类别、面积、位置、置信度的风险评分
- 图像级维修优先级排序
- 置信度阈值对比和全局-局部切片融合推理实验

## 2. 最终模型结果

测试集共 2085 张图像、4315 个标注实例。主要模型对比如下：

| 实验 | 模型 | imgsz | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|
| baseline | YOLOv8n | 640 | 0.6217 | 0.5480 | 0.5878 | 0.3013 |
| high resolution | YOLOv8n | 960 | 0.6252 | 0.5612 | 0.5976 | 0.3044 |
| stronger model | YOLO11m | 960 | 0.6389 | 0.5998 | 0.6409 | 0.3314 |
| final | YOLO11m-P2 | 960 | 0.6427 | 0.6164 | 0.6485 | 0.3297 |

最终 YOLO11m-P2 图像推理结果：

- 测试图片：2085 张
- 检测目标：4306 个
- 有检出结果的图片：1924 张

## 3. 目录结构

```text
road_damage_project/
├── data/
│   ├── raw/                 # 原始数据，不上传 GitHub
│   ├── images/              # YOLO 图片数据，不上传 GitHub
│   ├── labels/              # YOLO 标签数据，不上传 GitHub
│   └── road_damage.yaml     # 数据集配置
├── models/
│   └── yolo11m-p2.yaml      # YOLO11m-P2 自定义结构
├── scripts/
│   ├── 01_prepare_dataset.py
│   ├── 02_train_yolo.py
│   ├── 02_train_yolo1.py
│   ├── 03_predict_images.py
│   ├── 04_predict_video.py
│   ├── 05_risk_and_charts.py
│   ├── 06_make_demo_video.py
│   ├── 07_conf_threshold_compare.py
│   ├── 08_predict_images_tiled.py
│   └── 09_eval_yolo.py
├── outputs/
│   └── csv/                 # 保留关键评估 CSV
├── report_materials/
│   └── final_report/        # 最终报告 PDF/TeX/总结
├── runs/                    # 训练结果，不上传 GitHub
├── requirements.txt
└── README.md
```

## 4. 环境安装

建议 Python 3.10。服务器 GPU 环境可使用：

```bash
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install numpy==1.26.4 ultralytics pandas lxml matplotlib pillow pyyaml tqdm opencv-python-headless==4.10.0.84
```

检查环境：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "from ultralytics import YOLO; YOLO('yolo11m.pt'); print('yolo11m ok')"
```

## 5. 数据准备

将 RDD2022 原始数据解压到：

```text
data/raw/
```

转换数据：

```bash
python scripts/01_prepare_dataset.py --raw data/raw --out data --max-images 0 --clean
```

生成：

```text
data/images/train
data/images/val
data/images/test
data/labels/train
data/labels/val
data/labels/test
data/road_damage.yaml
data/dataset_summary.json
```

## 6. 训练 YOLO11m-P2

单卡：

```bash
python scripts/02_train_yolo1.py \
  --data data/road_damage.yaml \
  --model models/yolo11m-p2.yaml \
  --pretrained yolo11m.pt \
  --epochs 50 \
  --batch 8 \
  --imgsz 960 \
  --device 0 \
  --workers 4 \
  --name train_all_countries_yolo11m_p2_img960 \
  --exist-ok
```

双卡：

```bash
python scripts/02_train_yolo1.py \
  --data data/road_damage.yaml \
  --model models/yolo11m-p2.yaml \
  --pretrained yolo11m.pt \
  --epochs 50 \
  --batch 24 \
  --imgsz 960 \
  --device 0,1 \
  --workers 8 \
  --name train_all_countries_yolo11m_p2_img960_b24 \
  --exist-ok
```

## 7. 测试集评估

```bash
python scripts/09_eval_yolo.py \
  --model runs/detect/train_all_countries_yolo11m_p2_img960_b24/weights/best.pt \
  --data data/road_damage.yaml \
  --split test \
  --imgsz 960 \
  --batch 4 \
  --device 0 \
  --name test_eval_train_all_countries_yolo11m_p2_img960_b24 \
  --out-summary outputs/csv/test_eval_train_all_countries_yolo11m_p2_img960_b24_summary.csv \
  --out-per-class outputs/csv/test_eval_train_all_countries_yolo11m_p2_img960_b24_per_class.csv
```

## 8. 图像推理和风险评估

```bash
python scripts/03_predict_images.py \
  --model runs/detect/train_all_countries_yolo11m_p2_img960_b24/weights/best.pt \
  --source data/images/test \
  --out-images outputs/images_detected_p2 \
  --out-csv outputs/csv/image_results_p2.csv \
  --imgsz 960 \
  --device 0

python scripts/05_risk_and_charts.py \
  --input outputs/csv/image_results_p2.csv \
  --out-csv outputs/csv/repair_priority_p2.csv \
  --charts-dir outputs/charts_p2
```

## 9. 报告

最终报告位于：

```text
report_materials/final_report/road_damage_report.pdf
report_materials/final_report/road_damage_report.tex
```

## 10. GitHub 说明

仓库不会上传原始数据集、训练权重、完整 runs 目录和检测图片结果。原因是这些文件体积较大，且 GitHub 单文件限制为 100MB。复现实验时请重新下载 RDD2022 数据并按上方步骤生成数据集。

