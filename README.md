# 圣经经文安慰模型训练项目

基于 Qwen2-1.5B 大语言模型，使用 LoRA 微调技术训练的圣经经文安慰模型。该模型能够根据用户的情感状态和问题，提供基于圣经经文的安慰和鼓励。

## 项目特点

- 📖 基于圣经经文提供情感安慰
- 🤖 使用 Qwen2-1.5B 模型，轻量高效
- 🔧 采用 LoRA 微调，降低训练成本
- 💾 4bit 量化，减少显存需求
- 🎯 针对中文优化

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.7+ (推荐使用 GPU 训练)
- 至少 8GB 显存（使用 4bit 量化）

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置国内镜像（可选但推荐）

为了加速模型下载，项目已配置 Hugging Face 国内镜像。

**方法一：使用启动脚本（推荐）**

Windows CMD:
```bash
train.bat
```

Windows PowerShell:
```powershell
.\train.ps1
```

**方法二：手动设置环境变量**

Windows CMD:
```cmd
set HF_ENDPOINT=https://hf-mirror.com
python train.py
```

Windows PowerShell:
```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
python train.py
```

Linux/Mac:
```bash
export HF_ENDPOINT=https://hf-mirror.com
python train.py
```

### 3. 准备数据

运行数据准备脚本生成示例数据集：

```bash
python prepare_data.py
```

这会在 `./data/` 目录下生成 `bible_comfort_dataset.json` 文件。

**当前数据集包含 35 条精心设计的训练样本，覆盖五大类人群：**
- 😢 帮助受伤的人（8条）- 情感创伤、背叛、失败、失业、婚姻问题、疾病、丧亲、孤独
- ❓ 帮助迷茫的人（8条）- 未来迷茫、怀疑神的爱、感觉神遥远、信仰困惑、重复犯罪、生活压力
- 🎯 帮助寻找人生目标的人（7条）- 人生目的、服事神、职业选择、生命影响力、认识神
- 💪 帮助面临挑战的人（6条）- 经济压力、成瘾行为、家庭冲突、不公平对待、担心孩子
- 🌱 帮助寻求成长的人（6条）- 学习祷告、理解圣经、分享福音、属灵纪律、分辨神旨意

**自定义数据集格式：**

如果您有自己的数据，可以按照以下 JSON 格式准备：

```json
[
  {
    "instruction": "用户的情感或问题描述",
    "input": "",
    "output": "包含圣经经文的安慰回应"
  }
]
```

### 3. 配置参数

编辑 `config.py` 文件调整训练参数：

```python
# 模型配置
MODEL_NAME = "Qwen/Qwen2-1.5B"
OUTPUT_DIR = "./output/bible-comfort-model"

# 训练配置
NUM_EPOCHS = 3
LEARNING_RATE = 2e-4
TRAIN_BATCH_SIZE = 4

# LoRA 配置
LORA_R = 8
LORA_ALPHA = 32
```

### 4. 开始训练

**使用启动脚本（推荐，已自动配置国内镜像）：**

Windows CMD:
```bash
train.bat
```

Windows PowerShell:
```powershell
.\train.ps1
```

**或直接运行：**

```bash
python train.py
```

训练完成后，模型会保存在 `./output/gospel-comfort-model/` 目录。

> 💡 **提示**: 首次运行会自动下载 Qwen2-1.5B 模型（约3GB），使用国内镜像可以显著加速下载过程。

### 5. 测试模型

**交互模式：**

```bash
python inference.py --mode interactive
```

**测试示例：**

```bash
python inference.py --mode test
```

**指定模型路径：**

```bash
python inference.py --model_path ./output/bible-comfort-model --mode interactive
```

## 项目结构

```
bible-model-training/
├── config.py                 # 配置文件
├── prepare_data.py          # 数据准备脚本
├── dataset.py               # 数据集处理模块
├── train.py                 # 训练脚本
├── inference.py             # 推理脚本
├── requirements.txt         # 依赖包列表
├── README.md                # 项目说明
├── data/                    # 数据目录
│   ├── bible_comfort_dataset.json
│   ├── bible_comfort_dataset_train.json
│   └── bible_comfort_dataset_test.json
└── output/                  # 模型输出目录
    └── bible-comfort-model/
```

## 训练建议

### 硬件要求

- **最低配置**: 8GB 显存 GPU（使用 4bit 量化）
- **推荐配置**: 16GB+ 显存 GPU
- **CPU 训练**: 可行但速度较慢

### 数据集大小

- **最小**: 50-100 条高质量数据
- **推荐**: 500-1000 条数据
- **理想**: 2000+ 条数据

### 训练时间估算

基于 100 条数据，3 个 epoch：
- RTX 3090 (24GB): ~30 分钟
- RTX 4090 (24GB): ~20 分钟
- A100 (40GB): ~10 分钟

### 调参建议

如果效果不理想，可以尝试：

1. **增加训练轮数**: `NUM_EPOCHS = 5-10`
2. **调整学习率**: `LEARNING_RATE = 1e-4 到 5e-4`
3. **增加数据量**: 提供更多样化的训练样本
4. **调整 LoRA 参数**: 
   - `LORA_R = 16` (增加秩)
   - `LORA_ALPHA = 64`

## 使用示例

```python
from inference import load_model, generate_comfort

# 加载模型
model, tokenizer = load_model("./output/bible-comfort-model")

# 生成安慰
question = "我感到非常焦虑和担忧"
response = generate_comfort(model, tokenizer, question)
print(response)
```

输出示例：
```
不要惧怕，因为我与你同在；不要惊惶，因为我是你的神。我必坚固你，我必帮助你，我必用我公义的右手扶持你。（以赛亚书 41:10）

亲爱的朋友，神应许与我们同在。当你感到焦虑时，记住神就在你身边，祂会给你力量和平安。把你的忧虑交托给神，祂必看顾你。
```

## 扩展数据集

要创建更强大的模型，建议扩充数据集，包括：

1. **不同情感场景**:
   - 焦虑、恐惧、担忧
   - 悲伤、失落、哀痛
   - 孤独、被遗弃感
   - 愤怒、沮丧
   - 迷茫、不确定

2. **生活困境**:
   - 工作压力
   - 人际关系问题
   - 健康问题
   - 财务困难
   - 家庭矛盾

3. **灵性成长**:
   - 信仰疑惑
   - 祷告生活
   - 服事挑战

每条数据应包含相关的圣经经文和温暖的解释。

## 常见问题

### Q: 显存不足怎么办？

A: 
- 确保启用了 4bit 量化 (`LOAD_IN_4BIT = True`)
- 减小 `TRAIN_BATCH_SIZE`
- 增加 `gradient_accumulation_steps`
- 减小 `MAX_LENGTH`

### Q: 训练损失不下降？

A:
- 检查数据格式是否正确
- 尝试调整学习率
- 增加训练轮数
- 验证数据质量

### Q: 生成的回复不够好？

A:
- 增加训练数据量和多样性
- 增加训练轮数
- 调整推理时的 temperature 和 top_p 参数
- 检查训练数据的质量

### Q: 如何在 CPU 上运行？

A:
修改 `train.py` 中的模型加载部分，移除 `device_map='auto'` 和量化参数，但训练会很慢。推理可以在 CPU 上进行。

## 模型评估

训练完成后，可以通过以下方式评估模型：

1. **人工评估**: 测试各种场景下的回复质量
2. **困惑度**: 计算测试集上的 perplexity
3. **实际使用**: 在真实场景中收集反馈

## 许可证

本项目仅供学习和研究使用。使用 Qwen2 模型请遵守其相应的许可证。

## 贡献

欢迎提交 Issue 和 Pull Request 来改进这个项目！

## 联系方式

如有问题或建议，欢迎通过 GitHub Issues 联系。

---

**愿这个工具能成为您和他人的祝福！🙏**
