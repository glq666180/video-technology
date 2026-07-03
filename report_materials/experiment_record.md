# 实验记录

## 1. 环境信息

```text
服务器镜像：PyTorch 2.8.0 / Python 3.12 / Ubuntu 22.04 / CUDA 12.8
GPU：
Python：
PyTorch：
Ultralytics：
```

## 2. 数据集信息

```text
数据集：RDD2022 子集
保留类别：D00、D10、D20、D40
最大图片数：
训练集图片数：
验证集图片数：
测试集图片数：
```

## 3. 训练参数

```text
模型：YOLOv8n
imgsz：640
epochs：
batch：
confidence threshold：0.25
```

## 4. 训练结果

```text
Precision：
Recall：
mAP50：
mAP50-95：
最佳模型路径：runs/detect/train/weights/best.pt
```

## 5. 输出结果

```text
图像检测结果：outputs/images_detected/
视频检测结果：outputs/videos_detected/
图像检测 CSV：outputs/csv/image_results.csv
维修优先级 CSV：outputs/csv/repair_priority.csv
统计图：outputs/charts/
```

## 6. 现象与分析

- 检测效果较好的类别：
- 容易漏检的类别：
- 误检来源：
- 风险评分结果是否符合直觉：
- 后续改进方向：
