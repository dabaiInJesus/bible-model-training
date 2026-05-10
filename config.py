# 模型配置
MODEL_NAME = "Qwen/Qwen2-1.5B"
OUTPUT_DIR = "./output/gospel-comfort-model"  # 福音安慰模型

# 训练配置（针对4GB显存优化）
MAX_LENGTH = 256  # 减小序列长度以节省显存
TRAIN_BATCH_SIZE = 1  # 减小batch size适应4GB显存
EVAL_BATCH_SIZE = 1
NUM_EPOCHS = 20  # 增加到20个epoch，充分学习福音真理
LEARNING_RATE = 1e-4  # 适中的学习率
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05  # 增加warmup比例
LOGGING_STEPS = 5
SAVE_STEPS = 10  # 更频繁保存
EVAL_STEPS = 5  # 更频繁评估

# LoRA配置
LORA_R = 32  # 增加秩，提高表达能力
LORA_ALPHA = 64  # 增加alpha，加强LoRA影响
LORA_DROPOUT = 0.05  # 降低dropout，保留更多信息
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

# 数据配置
DATA_FILE = "./data/gospel_comfort_dataset.json"  # 福音安慰数据集
TEST_SPLIT_RATIO = 0.1

# 量化配置
LOAD_IN_4BIT = False  # Quadro M2000M 不支持 bitsandbytes，改用 FP16
BF16 = False
FP16 = True

# 福音安慰专用配置
GOSPEL_FOCUS = {
    "categories": [
        "healing_for_hurt",      # 帮助受伤的人
        "guidance_for_confused",  # 帮助迷茫的人
        "purpose_seekers"         # 帮助寻找人生目标的人
    ],
    "key_themes": [
        "神的愛",
        "耶稣基督的救恩",
        "圣灵的工作",
        "圣经真理",
        "祷告生活",
        "教会团契",
        "属灵成长",
        "生命见证"
    ]
}
