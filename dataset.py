"""
数据预处理模块
用于处理圣经安慰数据集，转换为模型训练格式
"""
import json
from torch.utils.data import Dataset
from transformers import AutoTokenizer
import config


class BibleComfortDataset(Dataset):
    """圣经安慰数据集类"""
    
    def __init__(self, data_path, tokenizer, max_length=config.MAX_LENGTH):
        """
        初始化数据集
        
        Args:
            data_path: 数据文件路径
            tokenizer: 分词器
            max_length: 最大序列长度
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 加载数据
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        print(f"加载了 {len(self.data)} 条训练数据")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 构建提示模板
        instruction = item['instruction']
        input_text = item.get('input', '')
        output = item['output']
        
        # 构建完整的对话格式
        if input_text:
            prompt = f"用户问题：{instruction}\n补充信息：{input_text}\n\n安慰回应："
        else:
            prompt = f"用户问题：{instruction}\n\n安慰回应："
        
        # 拼接完整文本
        full_text = prompt + output
        
        # 编码
        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # 准备输入和标签
        input_ids = encoding['input_ids'].squeeze()
        attention_mask = encoding['attention_mask'].squeeze()
        
        # 标签与输入相同（语言模型任务）
        labels = input_ids.clone()
        
        # 计算prompt的长度，将prompt部分的label设为-100（不计算损失）
        prompt_encoding = self.tokenizer(
            prompt,
            max_length=self.max_length,
            truncation=True,
            return_tensors='pt'
        )
        prompt_length = len(prompt_encoding['input_ids'][0])
        
        # 将prompt部分的label设为-100
        labels[:prompt_length] = -100
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }


def load_and_split_dataset(data_path, test_ratio=config.TEST_SPLIT_RATIO):
    """
    加载并划分训练集和测试集
    
    Args:
        data_path: 数据文件路径
        test_ratio: 测试集比例
        
    Returns:
        train_data: 训练数据
        test_data: 测试数据
    """
    with open(data_path, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    
    # 简单划分
    split_idx = int(len(all_data) * (1 - test_ratio))
    train_data = all_data[:split_idx]
    test_data = all_data[split_idx:]
    
    # 保存划分后的数据
    train_path = data_path.replace('.json', '_train.json')
    test_path = data_path.replace('.json', '_test.json')
    
    with open(train_path, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    
    with open(test_path, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)
    
    print(f"训练集大小: {len(train_data)}")
    print(f"测试集大小: {len(test_data)}")
    print(f"训练集保存到: {train_path}")
    print(f"测试集保存到: {test_path}")
    
    return train_path, test_path


if __name__ == "__main__":
    # 测试数据加载
    from transformers import AutoTokenizer
    
    print("正在加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME,
        trust_remote_code=True
    )
    
    # 如果分词器没有pad_token，设置它
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print("正在划分数据集...")
    train_path, test_path = load_and_split_dataset(config.DATA_FILE)
    
    print("\n正在测试数据集加载...")
    dataset = BibleComfortDataset(train_path, tokenizer)
    
    # 测试获取一个样本
    sample = dataset[0]
    print(f"\n样本形状:")
    print(f"input_ids: {sample['input_ids'].shape}")
    print(f"attention_mask: {sample['attention_mask'].shape}")
    print(f"labels: {sample['labels'].shape}")
    
    # 解码查看
    decoded = tokenizer.decode(sample['input_ids'], skip_special_tokens=True)
    print(f"\n解码后的文本:\n{decoded[:200]}...")
