"""API接口模块

提供Flask Web API接口，包括：
- 聊天接口（单轮问答、多轮对话、历史查询）
- 知识库管理接口（FAQ增删改查、索引构建、统计信息）
- 模型状态接口（模型加载状态、重新加载）
- 管理后台接口（会话管理等）
"""

from __future__ import annotations

from pathlib import Path

from flask import Flask
from flask_cors import CORS

from utils.config import get_config
from utils.logger import get_module_logger
from utils.response import register_error_handlers

logger = get_module_logger(__name__)


def _get_project_root() -> Path:
    """获取项目根目录路径"""
    return Path(__file__).parent.parent.resolve()


def create_app(config_name: str = "default") -> Flask:
    """Flask应用工厂函数

    创建并配置Flask应用实例，完成以下初始化工作：
    1. 加载配置
    2. 初始化Flask-CORS跨域支持
    3. 注册所有蓝图（chat_bp, kb_bp, model_bp, admin_bp, page_bp）
    4. 注册全局错误处理器
    5. 配置JSON响应格式
    6. 配置模板和静态文件目录

    Args:
        config_name: 配置名称，预留用于多环境配置切换，默认使用default

    Returns:
        配置完成的Flask应用实例

    Examples:
        >>> from api import create_app
        >>> app = create_app()
        >>> app.run(host='0.0.0.0', port=5000)
    """
    project_root = _get_project_root()
    template_dir = project_root / 'web' / 'templates'
    static_dir = project_root / 'web' / 'static'

    app = Flask(
        __name__,
        template_folder=str(template_dir),
        static_folder=str(static_dir),
        static_url_path='/static'
    )

    config = get_config()

    app.config["JSON_AS_ASCII"] = False
    app.config["JSONIFY_PRETTYPRINT_REGULAR"] = False

    enable_cors = config.get("server.enable_cors", True)
    if enable_cors:
        cors_origins = config.get("server.cors_origins", "*")
        CORS(
            app,
            resources={r"/api/*": {"origins": cors_origins}},
            supports_credentials=True,
        )
        logger.info(f"已启用CORS跨域支持，允许来源: {cors_origins}")

    _register_blueprints(app)

    register_error_handlers(app)

    @app.route("/api/health")
    def health_check():
        from utils.response import success_response
        return success_response(
            data={"status": "healthy"},
            msg="服务健康"
        )

    logger.info("Flask应用创建完成")
    return app


def _register_blueprints(app: Flask) -> None:
    """注册所有蓝图到Flask应用

    Args:
        app: Flask应用实例
    """
    from api.routes_chat import chat_bp
    from api.routes_kb import kb_bp
    from api.routes_model import model_bp
    from api.routes_admin import admin_bp, page_bp

    app.register_blueprint(chat_bp)
    app.register_blueprint(kb_bp)
    app.register_blueprint(model_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(page_bp)

    logger.info("所有蓝图注册完成: chat_bp, kb_bp, model_bp, admin_bp, page_bp")
