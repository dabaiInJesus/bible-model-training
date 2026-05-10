"""
福音安慰模型专用测试脚本
针对三类人群进行测试：受伤的人、迷茫的人、寻找人生目标的人
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import config


def load_model(model_path=None):
    """加载训练好的模型"""
    if model_path is None:
        model_path = config.OUTPUT_DIR
    
    print(f"正在加载模型: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        load_in_4bit=config.LOAD_IN_4BIT,
        device_map='auto',
        torch_dtype=torch.float16 if config.FP16 else torch.float32
    )
    
    model.eval()
    print("模型加载完成\n")
    
    return model, tokenizer


def generate_comfort(model, tokenizer, question, max_length=512, temperature=0.7, top_p=0.9):
    """生成安慰回应"""
    prompt = f"用户问题：{question}\n\n安慰回应："
    
    inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=max_length)
    
    input_ids = inputs['input_ids'].to(model.device)
    attention_mask = inputs['attention_mask'].to(model.device)
    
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
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if "安慰回应：" in generated_text:
        comfort_response = generated_text.split("安慰回应：")[1].strip()
    else:
        comfort_response = generated_text
    
    return comfort_response


def test_healing_for_hurt_people(model, tokenizer):
    """测试第一类：帮助受伤的人"""
    print("\n" + "="*70)
    print("第一类测试：帮助受伤的人")
    print("="*70)
    
    test_cases = [
        {
            "scenario": "被背叛的痛苦",
            "question": "我的心很痛，感觉被最好的朋友背叛了"
        },
        {
            "scenario": "失败的打击",
            "question": "我经历了一次重大的失败，觉得自己很没用"
        },
        {
            "scenario": "失去工作",
            "question": "我失去了工作，感到很绝望，不知道怎么办"
        },
        {
            "scenario": "婚姻危机",
            "question": "我的婚姻出现严重问题，我很痛苦"
        },
        {
            "scenario": "疾病痛苦",
            "question": "我被诊断出重病，身体很痛苦，也很害怕"
        },
        {
            "scenario": "丧亲之痛",
            "question": "我失去了至亲，悲痛欲绝"
        }
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n测试 {i}/{len(test_cases)}")
        print(f"场景: {case['scenario']}")
        print(f"问题: {case['question']}")
        print("\n生成回应中...")
        
        response = generate_comfort(model, tokenizer, case['question'])
        print(f"\n安慰回应:\n{response}\n")
        print("-" * 70)


def test_guidance_for_confused_people(model, tokenizer):
    """测试第二类：帮助迷茫的人"""
    print("\n" + "="*70)
    print("第二类测试：帮助迷茫的人")
    print("="*70)
    
    test_cases = [
        {
            "scenario": "对未来的迷茫",
            "question": "我对未来感到迷茫，不知道该怎么办"
        },
        {
            "scenario": "怀疑神的爱",
            "question": "我不知道神是否真的爱我"
        },
        {
            "scenario": "感觉神远离",
            "question": "我觉得神离我很远，听不到我的祷告"
        },
        {
            "scenario": "信仰困惑",
            "question": "我不知道该相信什么，信仰让我很困惑"
        },
        {
            "scenario": "重复犯罪",
            "question": "我总是重复犯同样的错误，很沮丧"
        },
        {
            "scenario": "生活压力",
            "question": "生活压力太大，我不知道如何面对"
        }
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n测试 {i}/{len(test_cases)}")
        print(f"场景: {case['scenario']}")
        print(f"问题: {case['question']}")
        print("\n生成回应中...")
        
        response = generate_comfort(model, tokenizer, case['question'])
        print(f"\n安慰回应:\n{response}\n")
        print("-" * 70)


def test_purpose_seekers(model, tokenizer):
    """测试第三类：帮助寻找人生目标的人"""
    print("\n" + "="*70)
    print("第三类测试：帮助寻找人生目标的人")
    print("="*70)
    
    test_cases = [
        {
            "scenario": "人生目的",
            "question": "我不知道自己的人生目的是什么"
        },
        {
            "scenario": "想要服事神",
            "question": "我想服事神，但不知道从哪里开始"
        },
        {
            "scenario": "职业选择",
            "question": "我应该选择什么样的职业道路？"
        },
        {
            "scenario": "生命影响力",
            "question": "我觉得自己的生命没有影响力"
        },
        {
            "scenario": "属灵成长",
            "question": "我想更多地认识神，该如何成长？"
        },
        {
            "scenario": "神的计划",
            "question": "我想知道神对我有什么特别的计划"
        }
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n测试 {i}/{len(test_cases)}")
        print(f"场景: {case['scenario']}")
        print(f"问题: {case['question']}")
        print("\n生成回应中...")
        
        response = generate_comfort(model, tokenizer, case['question'])
        print(f"\n安慰回应:\n{response}\n")
        print("-" * 70)


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='福音安慰模型测试')
    parser.add_argument('--model_path', type=str, default=None, 
                       help='模型路径')
    parser.add_argument('--category', type=str, 
                       choices=['all', 'hurt', 'confused', 'purpose'],
                       default='all',
                       help='测试类别')
    
    args = parser.parse_args()
    
    # 加载模型
    model, tokenizer = load_model(args.model_path)
    
    # 根据选择运行测试
    if args.category == 'all' or args.category == 'hurt':
        test_healing_for_hurt_people(model, tokenizer)
    
    if args.category == 'all' or args.category == 'confused':
        test_guidance_for_confused_people(model, tokenizer)
    
    if args.category == 'all' or args.category == 'purpose':
        test_purpose_seekers(model, tokenizer)
    
    print("\n" + "="*70)
    print("测试完成！愿神使用这个工具祝福更多的人！")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
