#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""智能客服系统 - 应用主入口

这是智能客服系统的启动入口文件，负责：
1. 配置Python导入路径，确保正确导入项目模块
2. 解析命令行参数（host, port, debug）
3. 打印友好的启动banner和欢迎信息
4. 初始化Flask应用和AnswerService（延迟加载模型）
5. 启动后台线程预加载模型（可选）
6. 启动Flask Web服务

启动流程详解（适合初学者理解）：
----------------------------------------
Step 1: 设置导入路径
    - 将项目根目录添加到sys.path
    - 确保可以正确导入api/, service/, models/, utils/等模块

Step 2: 解析命令行参数
    - --host: 监听地址，默认0.0.0.0（允许外部访问）
    - --port: 监听端口，默认5000
    - --debug: 是否开启调试模式，默认False
    - 也可以通过环境变量HOST/PORT/DEBUG设置默认值

Step 3: 初始化日志和配置
    - 调用setup_logger()初始化日志系统
    - 调用get_config()加载YAML配置文件

Step 4: 初始化AnswerService
    - 创建AnswerService实例（此时不加载大模型！）
    - 这一步非常快，因为只是创建对象，没有模型加载
    - 模型会在第一次用户请求时才加载（懒加载）

Step 5: 创建Flask应用
    - 调用api.create_app()创建Flask应用实例
    - 将AnswerService实例挂载到app.answer_service上
    - API路由可以通过current_app.answer_service访问服务

Step 6: 打印启动信息
    - 访问地址（http://host:port）
    - 模型加载提示（首次请求会稍慢）
    - 管理后台地址
    - API文档提示

Step 7: 启动后台预加载线程
    - 启动一个daemon线程在后台预加载模型
    - 这样Flask可以立即启动并接受请求
    - 如果模型在后台加载中，第一个请求会等待加载完成
    - 如果不希望后台预加载，可以使用--no-preload参数

Step 8: 启动Flask服务
    - 调用app.run()启动Web服务器
    - 开始监听端口，接受HTTP请求

模型延迟加载说明：
----------------------------------------
为什么要延迟加载？
  - BERT/Text2Vec等大模型加载需要几分钟时间
  - 如果启动时就加载，用户需要等很久才能看到启动成功信息
  - 延迟加载可以让服务快速启动，立即返回启动信息
  - 第一次请求时才加载模型，用户体验更好

首次请求会发生什么？
  1. 用户发送第一个问题
  2. AnswerService检测到模型未加载
  3. 开始加载所有AI模型（意图/NER/检索）
  4. 加载过程中请求会等待
  5. 加载完成后处理请求并返回答案
  6. 后续请求直接使用已加载的模型，速度很快

如果模型加载失败怎么办？
  - 服务不会崩溃！
  - AnswerService有完善的容错机制
  - 会返回预设的兜底回复（如"抱歉，我暂时无法回答..."）
  - 日志中会打印详细的错误信息
  - 可以检查网络连接、模型文件路径等

使用示例：
----------------------------------------
# 使用默认参数启动
python app.py

# 指定端口启动
python app.py --port 8080

# 开启调试模式
python app.py --debug

# 指定host和port
python app.py --host 127.0.0.1 --port 5001

# 禁用后台预加载
python app.py --no-preload

# 通过环境变量设置
HOST=0.0.0.0 PORT=8000 python app.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _setup_project_path() -> Path:
    """设置项目导入路径

    将项目根目录添加到Python的sys.path中，
    确保无论从哪个目录启动都能正确导入项目模块。

    Returns:
        Path: 项目根目录的绝对路径

    说明：
        当用户在其他目录执行 `python /path/to/app.py` 时，
        Python默认会把脚本所在目录加入sys.path，但有时导入会出问题。
        这里显式地获取项目根目录并添加到sys.path开头，保证导入正确。
    """
    current_file = Path(__file__).resolve()
    project_root = current_file.parent

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    return project_root


PROJECT_ROOT = _setup_project_path()


BANNER = """
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║            🤖  智能客服系统 (Smart Customer Service)         ║
║                                                              ║
║  基于深度学习的智能客服系统                                    ║
║  支持：意图识别 | 实体提取 | FAQ检索 | 多轮对话               ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""


def print_startup_info(host: str, port: int, debug: bool) -> None:
    """打印启动信息

    在服务启动时打印友好的启动信息，包括：
    - 访问地址
    - 模型加载提示
    - 管理后台地址
    - API提示

    Args:
        host: 监听地址
        port: 监听端口
        debug: 是否为调试模式
    """
    print(BANNER)
    print("✅ 服务启动中...")
    print()
    print("📡 访问地址:")
    print(f"   - 聊天接口: http://{host}:{port}/api/chat/")
    print(f"   - 健康检查: http://{host}:{port}/api/health")
    print(f"   - 管理后台: http://{host}:{port}/admin")
    print(f"   - 首页:     http://{host}:{port}/")
    print()
    print("⏳ 模型加载提示:")
    print("   - AI模型采用延迟加载策略")
    print("   - 服务已快速启动，但模型尚未加载")
    print("   - 首次收到请求时会自动加载模型（可能需要1-3分钟）")
    print("   - 后台正在预加载模型，请稍候...")
    print()
    if debug:
        print("🔧 调试模式: 已开启（代码修改会自动重启）")
        print()
    print("📝 API使用提示:")
    print("   - POST /api/chat/ask          单轮问答（无状态）")
    print("   - POST /api/chat/conversation 多轮对话（有状态）")
    print("   - GET  /api/health            健康检查")
    print("   - GET  /api/model/status      模型状态查询")
    print("   - POST /api/model/reload      重新加载模型")
    print()
    print("=" * 70)
    print(f"🚀 服务正在启动，监听地址: http://{host}:{port}")
    print("=" * 70)
    print()
    print("💡 提示: 按 Ctrl+C 停止服务")
    print()


def parse_args() -> argparse.Namespace:
    """解析命令行参数

    支持以下命令行参数：
    - --host: 监听地址，默认读取环境变量HOST或0.0.0.0
    - --port: 监听端口，默认读取环境变量PORT或5000
    - --debug: 调试模式开关，默认读取环境变量DEBUG或False
    - --no-preload: 禁用后台预加载模型

    Returns:
        解析后的参数Namespace对象
    """
    default_host = os.environ.get("HOST", "0.0.0.0")
    default_port = int(os.environ.get("PORT", "5000"))
    default_debug = os.environ.get("DEBUG", "").lower() in ("1", "true", "yes", "on")

    parser = argparse.ArgumentParser(
        description="智能客服系统 - 基于深度学习的智能客服",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python app.py                    # 使用默认参数启动
  python app.py --port 8080        # 指定端口启动
  python app.py --debug            # 开启调试模式
  python app.py --host 127.0.0.1   # 只允许本地访问
  python app.py --no-preload       # 禁用后台预加载

环境变量:
  HOST    监听地址 (默认: 0.0.0.0)
  PORT    监听端口 (默认: 5000)
  DEBUG   调试模式 (默认: false)
        """
    )

    parser.add_argument(
        "--host",
        type=str,
        default=default_host,
        help=f"监听地址 (默认: {default_host})"
    )

    parser.add_argument(
        "--port",
        type=int,
        default=default_port,
        help=f"监听端口 (默认: {default_port})"
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        default=default_debug,
        help="开启调试模式（代码修改自动重启）"
    )

    parser.add_argument(
        "--no-preload",
        action="store_true",
        default=False,
        help="禁用后台预加载模型（首次请求时才加载）"
    )

    return parser.parse_args()


def initialize_services():
    """初始化应用服务

    初始化顺序：
    1. 初始化日志系统
    2. 加载配置
    3. 创建AnswerService（延迟加载，不加载模型）
    4. 创建Flask应用
    5. 将AnswerService挂载到Flask app上

    Returns:
        tuple: (Flask app实例, AnswerService实例)

    注意：
        此函数不会加载大模型！AnswerService初始化很快。
        模型会在第一次请求时通过懒加载机制加载，或者通过后台预加载。
    """
    from utils.logger import setup_logger, get_module_logger
    from utils.config import get_config
    from api import create_app
    from service.answer_service import AnswerService

    setup_logger(enable_file=True)
    logger = get_module_logger(__name__)
    logger.info("日志系统初始化完成")

    config = get_config()
    logger.info("配置加载完成")

    logger.info("正在初始化答案聚合服务（延迟加载模式）...")
    answer_service = AnswerService.get_instance()
    logger.info("答案聚合服务初始化完成（模型未加载，首次请求时加载）")

    logger.info("正在创建Flask应用...")
    app = create_app()

    app.answer_service = answer_service
    logger.info("AnswerService已挂载到Flask app (app.answer_service)")

    return app, answer_service


def main():
    """主函数 - 应用入口

    完整的启动流程：
    1. 解析命令行参数
    2. 打印启动banner
    3. 初始化日志、配置、服务
    4. 启动后台预加载线程（可选）
    5. 启动Flask Web服务
    """
    args = parse_args()

    print_startup_info(args.host, args.port, args.debug)

    try:
        app, answer_service = initialize_services()
    except ImportError as e:
        print()
        print("❌ 导入错误！请检查是否安装了所有依赖：")
        print(f"   错误详情: {e}")
        print()
        print("💡 解决方案：")
        print("   1. 激活虚拟环境（如果使用）")
        print("   2. 运行: pip install -r requirements.txt")
        print("   3. 检查Python版本是否为3.8+")
        print()
        sys.exit(1)
    except Exception as e:
        print()
        print(f"❌ 初始化失败: {e}")
        print()
        import traceback
        traceback.print_exc()
        sys.exit(1)

    if not args.no_preload:
        print("🔄 正在启动后台模型预加载线程...")
        try:
            answer_service.preload(blocking=False)
            print("✅ 后台预加载线程已启动")
        except Exception as e:
            print(f"⚠️  启动预加载线程失败（不影响服务运行）: {e}")
        print()

    print("-" * 70)
    print("服务已就绪！等待请求...")
    print("-" * 70)
    print()

    try:
        app.run(
            host=args.host,
            port=args.port,
            debug=args.debug,
            use_reloader=args.debug,
        )
    except KeyboardInterrupt:
        print()
        print("=" * 70)
        print("👋 收到停止信号，服务正在关闭...")
        print("=" * 70)
    except Exception as e:
        print()
        print(f"❌ 服务运行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
