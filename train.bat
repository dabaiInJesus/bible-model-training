@echo off
chcp 65001 >nul
echo ========================================
echo 圣经经文安慰模型训练 - 启动脚本
echo ========================================
echo.

REM 设置 Hugging Face 国内镜像
set HF_ENDPOINT=https://hf-mirror.com
echo [√] 已配置 Hugging Face 国内镜像: https://hf-mirror.com
echo.

REM 检查 Python 环境
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [×] 错误: 未找到 Python，请确保已激活 conda 环境
    pause
    exit /b 1
)

echo [√] Python 环境就绪
echo.

REM 开始训练
echo 开始训练模型...
echo ========================================
python train.py

echo.
echo ========================================
echo 训练完成！
pause
