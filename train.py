"""
圣经经文安慰模型训练脚本
基于Qwen2-1.5B模型，使用LoRA进行微调
"""
import os
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType
from dataset import BibleComfortDataset, load_and_split_dataset
import config


def setup_model_and_tokenizer():
    """加载模型和分词器"""
    print(f"正在加载模型: {config.MODEL_NAME}")
    
    # 检查GPU可用性
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"\n检测到 {gpu_count} 个 GPU: {gpu_name}")
        print(f"GPU 显存: {gpu_memory:.2f} GB")
        print(f"CUDA 版本: {torch.version.cuda}\n")
    else:
        print("\n警告: 未检测到 GPU，将使用 CPU 训练（速度会很慢）\n")
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME,
        trust_remote_code=True,
        padding_side='right'
    )
    
    # 设置pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 配置4bit量化（新版本Transformers需要使用BitsAndBytesConfig）
    if config.LOAD_IN_4BIT:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16 if config.FP16 else torch.float32,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        print("使用4bit量化加载模型...")
    else:
        quantization_config = None
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        trust_remote_code=True,
        quantization_config=quantization_config,
        device_map='cuda:0',  # 明确指定使用GPU
        torch_dtype=torch.float16 if config.FP16 else torch.float32
    )
    
    # 启用梯度检查点以节省显存
    model.gradient_checkpointing_enable()
    
    print("\n模型和分词器加载完成")
    return model, tokenizer


def setup_lora(model):
    """配置LoRA参数"""
    print("配置LoRA参数...")
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        bias='none'
    )
    
    # 应用LoRA到模型
    model = get_peft_model(model, lora_config)
    
    # 打印可训练参数
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    print(f"可训练参数量: {trainable_params:,}")
    print(f"总参数量: {all_params:,}")
    print(f"可训练参数比例: {100 * trainable_params / all_params:.2f}%")
    
    return model


def train():
    """主训练函数"""
    print("="*60)
    print("开始圣经经文安慰模型训练")
    print("="*60)
    
    # 1. 准备数据
    if not os.path.exists(config.DATA_FILE):
        print(f"数据文件不存在: {config.DATA_FILE}")
        print("正在生成示例数据集...")
        from prepare_data import create_sample_dataset, save_dataset
        dataset = create_sample_dataset()
        save_dataset(dataset, config.DATA_FILE)
    
    # 划分训练集和测试集
    if not os.path.exists(config.DATA_FILE.replace('.json', '_train.json')):
        train_path, test_path = load_and_split_dataset(config.DATA_FILE)
    else:
        train_path = config.DATA_FILE.replace('.json', '_train.json')
        test_path = config.DATA_FILE.replace('.json', '_test.json')
    
    # 2. 加载模型和分词器
    model, tokenizer = setup_model_and_tokenizer()
    
    # 3. 配置LoRA
    model = setup_lora(model)
    
    # 4. 加载数据集
    print("\n加载训练数据集...")
    train_dataset = BibleComfortDataset(train_path, tokenizer)
    
    print("加载测试数据集...")
    eval_dataset = BibleComfortDataset(test_path, tokenizer)
    
    # 5. 配置训练参数
    training_args = TrainingArguments(
        output_dir=config.OUTPUT_DIR,
        num_train_epochs=config.NUM_EPOCHS,
        per_device_train_batch_size=config.TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=config.EVAL_BATCH_SIZE,
        gradient_accumulation_steps=8,  # 梯度累积，等效增大batch size
        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        warmup_ratio=config.WARMUP_RATIO,
        logging_steps=config.LOGGING_STEPS,
        save_steps=config.SAVE_STEPS,
        eval_steps=config.EVAL_STEPS,
        eval_strategy="steps",  # 新版本使用 eval_strategy
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        fp16=config.FP16,
        bf16=config.BF16,
        report_to="none",  # 不使用wandb等报告工具
        remove_unused_columns=False,
        label_names=["labels"],
        max_grad_norm=1.0,  # 梯度裁剪
    )
    
    # 6. 创建数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100
    )
    
    # 7. 创建Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )
    
    # 8. 开始训练
    print("\n" + "="*60)
    print("开始训练...")
    print("="*60)
    
    # 显示GPU使用情况
    if torch.cuda.is_available():
        print(f"\n使用 GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存总量: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        print(f"梯度累积步数: 8 (等效 batch size = {config.TRAIN_BATCH_SIZE * 8})")
        print()
    
    trainer.train()
    
    # 9. 保存模型
    print("\n保存模型...")
    output_dir = config.OUTPUT_DIR
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"\n模型已保存到: {output_dir}")
    print("训练完成！")
    
    # 10. 打印训练统计信息
    metrics = trainer.evaluate()
    print(f"\n评估结果:")
    print(f"评估损失: {metrics['eval_loss']:.4f}")


if __name__ == "__main__":
    # 设置环境变量以优化性能
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    
    # 设置Hugging Face国内镜像加速下载
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    print("已配置Hugging Face国内镜像: https://hf-mirror.com")
    
    try:
        train()
    except Exception as e:
        print(f"\n训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
