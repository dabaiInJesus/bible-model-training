# 国内镜像配置说明

## 为什么需要国内镜像？

Hugging Face 官方服务器在国外，国内下载模型速度很慢甚至无法连接。使用国内镜像可以显著提升下载速度。

## 已配置的镜像源

本项目已配置 **hf-mirror.com** 作为 Hugging Face 的国内镜像。

## 使用方法

### 方法一：使用启动脚本（最简单）✨

**Windows CMD:**
```cmd
train.bat
```

**Windows PowerShell:**
```powershell
.\train.ps1
```

启动脚本会自动配置环境变量并运行训练，无需手动设置。

### 方法二：手动设置环境变量

#### Windows CMD
```cmd
set HF_ENDPOINT=https://hf-mirror.com
python train.py
```

#### Windows PowerShell
```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
python train.py
```

#### Linux/Mac
```bash
export HF_ENDPOINT=https://hf-mirror.com
python train.py
```

### 方法三：永久配置（推荐）

#### Windows 系统

1. 右键"此电脑" → "属性" → "高级系统设置"
2. 点击"环境变量"
3. 在"用户变量"或"系统变量"中点击"新建"
4. 变量名：`HF_ENDPOINT`
5. 变量值：`https://hf-mirror.com`
6. 点击"确定"保存

配置后，所有 Python 程序都会自动使用国内镜像。

#### Linux/Mac

编辑 `~/.bashrc` 或 `~/.zshrc`:
```bash
echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc
source ~/.bashrc
```

## 其他可用的国内镜像

如果 hf-mirror.com 不可用，可以尝试以下镜像：

1. **阿里云镜像**
   ```
   HF_ENDPOINT=https://modelscope.cn
   ```

2. **清华大学镜像**
   ```
   HF_ENDPOINT=https://mirrors.tuna.tsinghua.edu.cn/huggingface
   ```

## 验证配置是否生效

运行以下命令检查：

```python
import os
print(os.environ.get('HF_ENDPOINT', '未配置'))
```

如果输出 `https://hf-mirror.com`，说明配置成功。

## 常见问题

### Q1: 配置了镜像还是下载很慢？

A: 可能的原因：
- 镜像服务器暂时繁忙，稍后再试
- 网络连接问题，尝试切换网络
- 尝试其他镜像源

### Q2: 如何切换回官方源？

A: 删除或清空 `HF_ENDPOINT` 环境变量：

Windows CMD:
```cmd
set HF_ENDPOINT=
```

Linux/Mac:
```bash
unset HF_ENDPOINT
```

### Q3: 模型下载到哪里了？

A: 默认缓存位置：
- Windows: `C:\Users\你的用户名\.cache\huggingface\hub`
- Linux/Mac: `~/.cache/huggingface/hub`

可以通过设置 `HF_HUB_CACHE` 环境变量自定义缓存目录。

### Q4: 可以离线使用吗？

A: 可以。首次下载后，模型会缓存在本地，后续使用无需联网。

## 加速下载的其他技巧

1. **使用 SSD 硬盘**: 加快模型加载速度
2. **关闭其他占用网络的程序**: 确保带宽充足
3. **选择合适的时间**: 避开网络高峰时段
4. **使用下载工具**: 如 aria2 等多线程下载工具

## 技术支持

如遇到下载问题，可以：
1. 检查网络连接
2. 尝试不同的镜像源
3. 查看 [Hugging Face 官方文档](https://huggingface.co/docs)
4. 在项目 Issues 中提问

---

愿神祝福这个项目，让它成为传递福音和安慰的管道！🙏
