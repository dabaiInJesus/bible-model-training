#!/bin/bash
# 圣经安慰模型训练快速启动脚本 (Linux/Mac)

echo "========================================"
echo "圣经经文安慰模型训练系统"
echo "========================================"
echo ""

menu() {
    echo "请选择操作:"
    echo "1. 安装依赖"
    echo "2. 准备数据"
    echo "3. 开始训练"
    echo "4. 测试模型（示例）"
    echo "5. 交互模式"
    echo "6. 退出"
    echo ""
    
    read -p "请输入选项 (1-6): " choice
    
    case $choice in
        1) install ;;
        2) prepare ;;
        3) train ;;
        4) test ;;
        5) interactive ;;
        6) end ;;
        *) echo "无效的选项，请重新选择"; menu ;;
    esac
}

install() {
    echo ""
    echo "正在安装依赖..."
    pip install -r requirements.txt
    echo ""
    echo "依赖安装完成！"
    pause
    menu
}

prepare() {
    echo ""
    echo "正在准备数据..."
    python prepare_data.py
    echo ""
    pause
    menu
}

train() {
    echo ""
    echo "开始训练模型..."
    python train.py
    echo ""
    pause
    menu
}

test() {
    echo ""
    echo "测试模型（示例模式）..."
    python inference.py --mode test
    echo ""
    pause
    menu
}

interactive() {
    echo ""
    echo "启动交互模式..."
    python inference.py --mode interactive
    menu
}

end() {
    echo ""
    echo "感谢使用，愿神祝福您！"
    exit 0
}

pause() {
    read -p "按回车键继续..."
}

menu
