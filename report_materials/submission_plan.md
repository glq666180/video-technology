# 期末大作业提交与部署材料计划

## 1. 提交材料

- 实验报告：基于目标检测与风险评估的道路病害智能巡检系统设计。
- 源代码压缩包：保留 `scripts/`、`README.md`、`requirements.txt`、少量示例输出和部署说明；不放完整原始数据集和大模型中间文件。
- 项目部署教程 PPT：说明环境、数据准备、训练、推理、风险评分和结果查看流程。

## 2. 本机或服务器运行顺序

在 `road_damage_project/` 项目根目录执行：

```bash
pip install -U -r requirements.txt

python scripts/01_prepare_dataset.py --raw data/raw --out data --max-images 300 --clean
python scripts/02_train_yolo.py --data data/road_damage.yaml --model yolov8n.pt --epochs 3 --batch 8 --name train_debug --exist-ok

python scripts/01_prepare_dataset.py --raw data/raw --out data --max-images 5000 --clean
python scripts/02_train_yolo.py --data data/road_damage.yaml --model yolov8n.pt --epochs 30 --batch 8 --name train --exist-ok

python scripts/03_predict_images.py --model runs/detect/train/weights/best.pt --source data/images/test
python scripts/05_risk_and_charts.py --input outputs/csv/image_results.csv
python scripts/04_predict_video.py --model runs/detect/train/weights/best.pt --source demo/test_video.mp4
```

如果显存不足，将训练命令中的 `--batch 8` 改为 `--batch 4`；如果没有 GPU，将 `--device cpu` 加到训练和推理命令中。

RTX 4060 Laptop GPU 8GB 显存建议先使用 `YOLOv8n + imgsz=640 + batch=8`。如果训练时出现显存不足，优先将 `batch` 降到 4；如果训练速度可以接受，再将正式数据量从 3000 张提高到 5000 张。

## 3. 报告需要回收的实验材料

- `data/dataset_summary.json`：数据集数量、训练/验证/测试划分、类别数量。
- `runs/detect/train/results.png`：训练过程曲线。
- `runs/detect/train/confusion_matrix.png`：混淆矩阵。
- `runs/detect/train/PR_curve.png`：PR 曲线。
- `runs/detect/train/weights/best.pt`：最佳模型。
- `outputs/images_detected/`：图像检测可视化结果。
- `outputs/videos_detected/video_detected.mp4`：视频检测结果。
- `outputs/csv/image_results.csv`：逐目标检测结果。
- `outputs/csv/repair_priority.csv`：图像级维修优先级排序。
- `outputs/csv/video_summary.json`：视频检测统计。
- `outputs/charts/`：类别数量、优先级分布、置信度分布、风险排序图。

## 4. PPT 建议页结构

1. 题目与成员分工。
2. 实验要求与选题背景。
3. 系统总体流程。
4. 数据集与类别说明。
5. 环境部署步骤。
6. 数据格式转换流程。
7. YOLO 训练命令与参数。
8. 图像推理与输出说明。
9. 视频推理与连续帧平滑。
10. 风险评分与维修优先级规则。
11. 实验结果展示。
12. 问题分析与改进方向。

## 5. 压缩包建议排除

- `data/raw/`
- 大量训练图片和标签目录
- `runs/` 中除最终 `train` 结果外的调试运行
- 过大的视频素材
- Python 缓存、虚拟环境、临时文件
