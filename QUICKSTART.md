# 快速开始指南

## 📋 目录
- [环境准备](#环境准备)
- [安装步骤](#安装步骤)
- [训练模型](#训练模型)
- [使用模型](#使用模型)
- [常见问题](#常见问题)

## 环境准备

### 系统要求
- **操作系统**: Windows 10/11, Linux, macOS
- **Python**: 3.8 或更高版本
- **GPU**: 推荐 NVIDIA GPU，至少 8GB 显存
- **CUDA**: 11.7 或更高版本（如果使用 GPU）

### 检查环境

```bash
# 检查 Python 版本
python --version

# 检查 CUDA 是否可用（可选）
python -c "import torch; print(torch.cuda.is_available())"
```

## 安装步骤

### 方法一：使用启动脚本（推荐）

**Windows 用户：**
```bash
start.bat
```
然后选择选项 `1` 安装依赖

**Linux/Mac 用户：**
```bash
chmod +x start.sh
./start.sh
```
然后选择选项 `1` 安装依赖

### 方法二：手动安装

```bash
# 安装所有依赖
pip install -r requirements.txt
```

## 训练模型

### 第一步：准备数据

运行数据准备脚本生成示例数据集：

```bash
python prepare_data.py
```

这会在 `data/` 目录下创建包含 10 条示例数据的 JSON 文件。

### 第二步：配置训练参数（可选）

编辑 `config.py` 文件，根据你的需求调整参数：

```python
# 如果想增加训练轮数
NUM_EPOCHS = 5

# 如果显存较大，可以增加 batch size
TRAIN_BATCH_SIZE = 8

# 如果有更多数据，可以调整学习率
LEARNING_RATE = 1e-4
```

### 第三步：开始训练

```bash
python train.py
```

训练过程会显示：
- 训练损失（training loss）
- 评估损失（eval loss）
- 训练进度

训练完成后，模型保存在 `output/bible-comfort-model/` 目录。

### 训练时间参考

| 数据量 | Epochs | GPU | 预计时间 |
|--------|--------|-----|----------|
| 10 条 | 3 | RTX 3090 | ~5 分钟 |
| 100 条 | 3 | RTX 3090 | ~30 分钟 |
| 500 条 | 3 | RTX 3090 | ~2 小时 |

## 使用模型

### 方式一：交互模式（推荐）

```bash
python inference.py --mode interactive
```

然后输入你的问题，例如：
```
您: 我感到非常焦虑和担忧

安慰回应: 不要惧怕，因为我与你同在...
```

输入 `quit` 或 `exit` 退出。

### 方式二：测试示例

```bash
python inference.py --mode test
```

这会自动测试几个预设的问题。

### 方式三：在代码中使用

```python
from inference import load_model, generate_comfort

# 加载模型
model, tokenizer = load_model("./output/bible-comfort-model")

# 生成安慰
question = "我很孤独，感觉没有人理解我"
response = generate_comfort(model, tokenizer, question)
print(response)
```

## 自定义数据集

### 数据格式

创建你自己的训练数据文件（JSON 格式）：

```json
[
  {
    "instruction": "我感到工作压力很大",
    "input": "",
    "output": "你们要将一切的忧虑卸给神，因为他顾念你们。（彼得前书 5:7）\n\n亲爱的朋友，神关心你的一切..."
  },
  {
    "instruction": "我生病了，很害怕",
    "input": "",
    "output": "耶和华必在你前面行，他必与你同在...\n\n..."
  }
]
```

### 保存位置

将文件保存为 `data/bible_comfort_dataset.json`，然后重新运行训练。

### 数据来源建议

1. **圣经经文**: 从圣经中挑选安慰相关的经文
2. ** pastoral care**: 牧养关怀的实际案例
3. **基督教书籍**: 灵修书籍中的安慰内容
4. **在线资源**: 基督教网站的安慰文章

## 常见问题

### Q1: 显存不足 (OOM)

**解决方案：**

1. 确保使用 4bit 量化：
   ```python
   # config.py
   LOAD_IN_4BIT = True
   ```

2. 减小 batch size：
   ```python
   TRAIN_BATCH_SIZE = 2
   ```

3. 增加梯度累积：
   ```python
   # train.py 中修改
   gradient_accumulation_steps=16
   ```

4. 减小最大长度：
   ```python
   MAX_LENGTH = 256
   ```

### Q2: 训练很慢

**解决方案：**

1. 使用 GPU 而非 CPU
2. 启用混合精度训练（已默认启用）
3. 减少数据量先做测试
4. 使用更快的 GPU

### Q3: 模型效果不好

**解决方案：**

1. **增加训练数据**：至少 100+ 条高质量数据
2. **增加训练轮数**：`NUM_EPOCHS = 5-10`
3. **调整学习率**：尝试 `1e-4` 到 `5e-4`
4. **提高数据质量**：确保回复温暖、有圣经依据

### Q4: 中文乱码

**解决方案：**

确保所有文件使用 UTF-8 编码：
```python
# 读取文件时
with open(file, 'r', encoding='utf-8') as f:
    data = json.load(f)
```

### Q5: 如何在 CPU 上运行？

可以运行，但会很慢：

```python
# config.py
LOAD_IN_4BIT = False  # CPU 不支持 4bit 量化
```

推理时可以使用 CPU：
```bash
# 推理可以在 CPU 上进行
python inference.py --mode interactive
```

## 性能优化技巧

### 1. 数据预处理
- 保持文本长度适中（200-400 字）
- 去除无关的特殊字符
- 确保圣经引用格式一致

### 2. 训练优化
- 使用梯度累积模拟大 batch size
- 启用混合精度训练（FP16）
- 使用 LoRA 减少可训练参数

### 3. 推理优化
- 调整 temperature 控制创造性（0.7-0.9）
- 使用 top_p sampling（0.8-0.95）
- 限制最大生成长度

## 下一步

1. **扩充数据集**：收集更多圣经安慰相关的对话数据
2. **调优参数**：根据实际效果调整训练参数
3. **评估模型**：在实际场景中测试和改进
4. **部署应用**：可以将模型集成到网站或应用中

## 技术支持

如遇到问题：
1. 查看 README.md 的详细文档
2. 检查控制台错误信息
3. 确认依赖包版本正确
4. 查阅 transformers 和 peft 官方文档

---

**祝你训练顺利！愿这个工具成为多人的祝福！🙏**
