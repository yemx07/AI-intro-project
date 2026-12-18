# 对比实验结果

数据集：公开 RPS 数据集，测试集 372 张（3 类，随机划分种子 42）。
所有配置使用同一划分与同一输入尺寸 96×96；延迟为单张图片 CPU 推理的平均值。

| 配置 | 模型结构 | 数据增强 | 参数量(M) | 训练轮数 | 训练耗时(s) | 验证集F1 | 测试准确率 | 宏精确率 | 宏召回率 | 宏F1 | 单帧延迟(ms) | 帧率(FPS) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | smallcnn | 否 | 0.29 | 11 | 321 | 1.000 | 0.731 | 0.734 | 0.731 | 0.712 | 3.46 | 289 |
| aug | smallcnn | 是 | 0.29 | 15 | 434 | 1.000 | 0.858 | 0.888 | 0.858 | 0.847 | 5.74 | 174 |
| deep | deepcnn | 是 | 2.01 | 12 | 510 | 1.000 | 0.868 | 0.899 | 0.868 | 0.861 | 5.61 | 178 |
| transfer | mobilenet_v3_small | 是 | 1.52 | 7 | 124 | 1.000 | 0.836 | 0.880 | 0.836 | 0.822 | 3.94 | 254 |

**最佳配置**：`deep`，测试准确率 0.868，宏 F1 0.861。

## 各配置说明

- `baseline`：SmallCNN, no augmentation — the lower bound
- `aug`：SmallCNN + geometric/colour augmentation
- `deep`：DeepCNN (11 conv) + augmentation — tests extra depth
- `transfer`：MobileNetV3-Small fine-tuned from ImageNet weights

## 指标含义

- **准确率**：预测正确样本占测试集比例；类别均衡时最直观。
- **宏精确率/召回率/F1**：先按类别计算再取平均，任一类别的失败都不会被样本量掩盖。
- **单帧延迟 / FPS**：单张 96×96 输入在 CPU 上的前向耗时，决定摄像头实时识别能否达到可用帧率（本项目界面目标 ≥ 10 FPS）。
- **混淆矩阵**：见 `results/figures/confusion_*.png`，用于定位易混淆类别。
