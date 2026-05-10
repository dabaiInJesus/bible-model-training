# GPU 训练配置说明

## 您的 GPU 配置

- **GPU 型号**: NVIDIA Quadro M2000M
- **显存大小**: 4 GB
- **CUDA 版本**: 13.0

## 已优化的训练配置

为了适应您的 4GB 显存，我们已对配置进行了以下优化：

### 1. 显存优化设置

```python
# config.py 中的优化配置
MAX_LENGTH = 256          # 减小序列长度（原512）
TRAIN_BATCH_SIZE = 1      # 减小batch size（原4）
EVAL_BATCH_SIZE = 1       # 减小评估batch size（原8）
LOAD_IN_4BIT = True       # 使用4bit量化
FP16 = True               # 使用混合精度训练
```

### 2. 梯度累积

虽然 batch size 设为 1，但通过梯度累积（gradient_accumulation_steps=8），等效的 batch size 为 8，保证训练效果。

### 3. 其他优化

- ✅ 启用梯度检查点（gradient_checkpointing）
- ✅ 使用 4bit 量化（减少75%显存占用）
- ✅ 使用 FP16 混合精度训练
- ✅ 自动分配到 GPU（device_map='auto'）

## 开始 GPU 训练

### 方法一：直接运行（推荐）

```bash
export HF_ENDPOINT=https://hf-mirror.com
python train.py
```

训练脚本会自动：
1. 检测并使用您的 GPU
2. 显示 GPU 信息和使用情况
3. 使用 4bit 量化加载模型
4. 在 GPU 上进行训练

### 方法二：使用启动脚本

Windows CMD:
```cmd
train.bat
```

Windows PowerShell:
```powershell
.\train.ps1
```

## 训练过程监控

训练时会显示以下信息：

```
检测到 1 个 GPU: Quadro M2000M
GPU 显存: 4.00 GB
CUDA 版本: 13.0

使用 4bit 量化加载模型...

使用 GPU: Quadro M2000M
显存总量: 4.00 GB
梯度累积步数: 8 (等效 batch size = 8)
```

## 预计训练时间

基于 35 条数据，5 个 epoch：
- **Quadro M2000M (4GB)**: 约 40-60 分钟
- 实际时间取决于数据量和训练配置

## 显存使用情况

使用 4bit 量化后：
- 模型占用：约 1-1.5 GB
- 训练中间变量：约 1.5-2 GB
- 剩余空间：约 0.5-1 GB（足够训练）

## 如果显存不足

如果遇到显存不足的错误，可以尝试：

### 1. 进一步减小序列长度
```python
# config.py
MAX_LENGTH = 128  # 从256减到128
```

### 2. 增加梯度累积步数
```python
# train.py 中的 TrainingArguments
gradient_accumulation_steps=16  # 从8增加到16
```

### 3. 关闭一些功能
```python
# config.py
LORA_R = 8      # 从16减到8
LORA_ALPHA = 32 # 从64减到32
```

## 监控 GPU 使用

训练过程中，可以在另一个终端窗口运行以下命令监控 GPU 使用：

```bash
# 实时监控 GPU 使用情况
nvidia-smi -l 1

# 或查看详细信息
watch -n 1 nvidia-smi
```

## 训练完成后

训练完成后，模型会保存到 `./output/gospel-comfort-model/` 目录。

您可以使用以下命令测试模型：

```bash
python inference.py --mode interactive
```

## 常见问题

### Q1: 为什么不用 CPU 训练？

A: CPU 训练会比 GPU 慢 10-50 倍。对于深度学习任务，GPU 是必需的。

### Q2: 4bit 量化会影响模型质量吗？

A: 影响很小。4bit 量化可以将模型大小减少75%，而性能损失通常小于1%。对于 LoRA 微调来说完全可接受。

### Q3: 可以不用量化吗？

A: 对于 4GB 显存，不使用量化的话无法加载 1.5B 参数模型。4bit 量化是必要的。

### Q4: 训练时可以使用其他程序吗？

A: 建议关闭其他占用 GPU 的程序（如游戏、视频播放器等），以确保训练稳定。

## 技术支持

如遇到 GPU 相关问题：
1. 检查 NVIDIA 驱动是否最新
2. 确认 CUDA 版本兼容
3. 查看错误日志
4. 在项目 Issues 中提问

---

愿神祝福您的 GPU 训练顺利！🙏
