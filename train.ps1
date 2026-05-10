# 圣经经文安慰模型训练 - PowerShell 启动脚本

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "圣经经文安慰模型训练 - 启动脚本" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# 设置 Hugging Face 国内镜像
$env:HF_ENDPOINT = "https://hf-mirror.com"
Write-Host "[√] 已配置 Hugging Face 国内镜像: https://hf-mirror.com" -ForegroundColor Green
Write-Host ""

# 检查 Python 环境
try {
    $pythonVersion = python --version 2>&1
    Write-Host "[√] Python 环境就绪: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "[×] 错误: 未找到 Python，请确保已激活 conda 环境" -ForegroundColor Red
    Read-Host "按回车键退出"
    exit 1
}

Write-Host ""
Write-Host "开始训练模型..." -ForegroundColor Yellow
Write-Host "========================================" -ForegroundColor Cyan

# 开始训练
python train.py

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "训练完成！" -ForegroundColor Green
Read-Host "按回车键退出"
