"""
模型推理脚本
用于测试训练好的圣经安慰模型
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import config


def load_model(model_path=None):
    """加载训练好的模型"""
    if model_path is None:
        model_path = config.OUTPUT_DIR
    
    print(f"正在加载模型: {model_path}")
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    
    # 设置pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型（使用4bit量化）
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        load_in_4bit=config.LOAD_IN_4BIT,
        device_map='auto',
        torch_dtype=torch.float16 if config.FP16 else torch.float32
    )
    
    model.eval()
    print("模型加载完成")
    
    return model, tokenizer


def generate_comfort(model, tokenizer, question, max_length=512, temperature=0.7, top_p=0.9):
    """
    生成安慰回应
    
    Args:
        model: 加载的模型
        tokenizer: 分词器
        question: 用户的问题或情感描述
        max_length: 最大生成长度
        temperature: 温度参数，控制随机性
        top_p: nucleus sampling参数
        
    Returns:
        生成的安慰文本
    """
    # 构建提示
    prompt = f"用户问题：{question}\n\n安慰回应："
    
    # 编码输入
    inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=max_length)
    
    # 移动到正确的设备
    input_ids = inputs['input_ids'].to(model.device)
    attention_mask = inputs['attention_mask'].to(model.device)
    
    # 生成文本
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            num_return_sequences=1,
            no_repeat_ngram_size=2,
            early_stopping=True
        )
    
    # 解码输出
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # 提取回应部分（去除prompt）
    if "安慰回应：" in generated_text:
        comfort_response = generated_text.split("安慰回应：")[1].strip()
    else:
        comfort_response = generated_text
    
    return comfort_response


def interactive_mode(model, tokenizer):
    """交互式模式"""
    print("\n" + "="*60)
    print("圣经经文安慰模型 - 交互模式")
    print("="*60)
    print("请输入您的问题或情感描述（输入'quit'或'exit'退出）\n")
    
    while True:
        try:
            user_input = input("您: ").strip()
            
            if user_input.lower() in ['quit', 'exit', '退出']:
                print("感谢使用，愿神祝福您！")
                break
            
            if not user_input:
                continue
            
            print("\n正在生成安慰回应...\n")
            response = generate_comfort(model, tokenizer, user_input)
            print(f"安慰回应: {response}\n")
            print("-" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n感谢使用，愿神祝福您！")
            break
        except Exception as e:
            print(f"\n发生错误: {e}\n")


def test_examples(model, tokenizer):
    """测试示例问题"""
    test_questions = [
        "我感到非常焦虑和担忧",
        "我很孤独，感觉没有人理解我",
        "我对未来感到迷茫",
        "我觉得自己很失败",
        "我正在经历困难和痛苦"
    ]
    
    print("\n" + "="*60)
    print("圣经经文安慰模型 - 示例测试")
    print("="*60 + "\n")
    
    for i, question in enumerate(test_questions, 1):
        print(f"测试 {i}/{len(test_questions)}")
        print(f"问题: {question}")
        print("\n正在生成回应...")
        
        response = generate_comfort(model, tokenizer, question)
        print(f"\n安慰回应:\n{response}\n")
        print("-" * 60 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='圣经安慰模型推理')
    parser.add_argument('--model_path', type=str, default=None, 
                       help='模型路径（默认为配置的输出目录）')
    parser.add_argument('--mode', type=str, choices=['interactive', 'test'], 
                       default='interactive',
                       help='运行模式: interactive(交互) 或 test(测试示例)')
    
    args = parser.parse_args()
    
    # 加载模型
    model, tokenizer = load_model(args.model_path)
    
    # 根据模式运行
    if args.mode == 'interactive':
        interactive_mode(model, tokenizer)
    else:
        test_examples(model, tokenizer)
