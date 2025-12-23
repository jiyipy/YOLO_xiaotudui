# Copilot Instructions for YOLO_xiaotudui

## 项目结构与核心组件
- `model_vgg.py`：VGG16 相关模型定义，支持特征提取与自定义前向传播。
- `YOLODataset.py`：自定义数据集类，负责图片与标签的加载、预处理和格式转换。
- `model.py`：可能包含其他模型结构（如自定义 CNN）。
- `main.py`：主入口（如有），可用于训练、推理等流程。
- `tudui.onnx`：模型导出文件（ONNX 格式）。

## 主要开发模式
- 数据集通过 `YOLODataset` 加载，图片和标签一一对应，transform 需保证输出为张量。
- 模型通常以 `nn.Module` 子类实现，前向传播需兼容 `[B, C, H, W]` 输入。
- 推理和导出 ONNX 时需加 batch 维度（如 `image = image.unsqueeze(0)`）。
- 训练/推理流程建议在 `if __name__ == '__main__':` 下实现，便于脚本独立运行。

## 关键约定与习惯
- 图片文件夹和标签文件夹需一一对应，图片扩展名过滤见 `YOLODataset`。
- 标签格式为每行 5 列（class_id, x_center, y_center, width, height），无标签时返回空张量。
- transform 推荐顺序：`Resize` → `ToTensor`。
- 代码中常用 `print(f"图片张量形状：{img.shape}")` 检查数据流。
- 导出 ONNX 时需 `model.eval()` 并用 `torch.no_grad()`。

## 常用命令与调试
- 运行模型推理：
  ```powershell
  python model_vgg.py
  ```
- 检查数据集加载：
  ```powershell
  python YOLODataset.py
  ```
- 导出 ONNX：见 `model_vgg.py` 示例。

## 依赖
- 主要依赖：`torch`, `torchvision`, `Pillow`
- 推荐用 pip 安装：
  ```powershell
  pip install torch torchvision pillow
  ```

## 其他说明
- VS Code 用户建议开启自动保存，避免运行旧代码。
- 若类型警告较多，可在 settings.json 设置：
  ```json
  "python.analysis.typeCheckingMode": "off"
  ```

---
如有不清楚的约定或需补充的开发流程，请反馈！
