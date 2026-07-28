"""统一响应格式模块

提供API接口统一的JSON返回格式，包含：
- 成功响应格式：{"code": 0, "msg": "success", "data": ...}
- 错误码定义：400参数错误, 404未找到, 500服务器错误, 501模型未加载
- 全局异常处理装饰器
- Flask错误处理器注册函数
"""

from __future__ import annotations

import functools
import traceback
from typing import Any, Callable, Optional, Tuple

from flask import Flask, jsonify
from werkzeug.exceptions import HTTPException


class ResponseCode:
    """响应状态码常量类

    定义系统使用的所有HTTP状态码和业务状态码：
    - 0: 成功
    - 400: 参数错误
    - 404: 资源未找到
    - 500: 服务器内部错误
    - 501: 模型未加载
    """
    SUCCESS: int = 0
    PARAM_ERROR: int = 400
    NOT_FOUND: int = 404
    SERVER_ERROR: int = 500
    MODEL_NOT_LOADED: int = 501


CODE_MESSAGES: dict[int, str] = {
    ResponseCode.SUCCESS: "success",
    ResponseCode.PARAM_ERROR: "参数错误",
    ResponseCode.NOT_FOUND: "资源未找到",
    ResponseCode.SERVER_ERROR: "服务器内部错误",
    ResponseCode.MODEL_NOT_LOADED: "模型未加载，请先加载模型",
}


def success_response(data: Any = None, msg: str = "success") -> Tuple[Any, int]:
    """生成成功响应

    统一的成功响应格式：{"code": 0, "msg": "success", "data": ...}

    Args:
        data: 返回的数据内容，默认为None
        msg: 响应消息，默认为"success"

    Returns:
        Flask响应元组：(jsonify(response), http_status_code)

    Examples:
        >>> @app.route('/api/hello')
        ... def hello():
        ...     return success_response({"message": "你好"})
    """
    response = {
        "code": ResponseCode.SUCCESS,
        "msg": msg,
        "data": data
    }
    return jsonify(response), 200


def error_response(
    code: int = ResponseCode.SERVER_ERROR,
    msg: Optional[str] = None,
    data: Any = None,
    http_status: int = 200,
) -> Tuple[Any, int]:
    """生成错误响应

    统一的错误响应格式，错误码和消息可自定义。

    Args:
        code: 业务错误码，默认为500
        msg: 错误消息，如果为None则使用默认消息
        data: 附加数据，默认为None
        http_status: HTTP状态码，默认为200（业务错误码在body中）

    Returns:
        Flask响应元组：(jsonify(response), http_status_code)

    Examples:
        >>> @app.route('/api/user')
        ... def get_user():
        ...     user_id = request.args.get('id')
        ...     if not user_id:
        ...         return error_response(ResponseCode.PARAM_ERROR, "缺少用户ID参数")
    """
    if msg is None:
        msg = CODE_MESSAGES.get(code, "未知错误")

    response = {
        "code": code,
        "msg": msg,
        "data": data
    }
    return jsonify(response), http_status


def param_error(msg: str = "参数错误", data: Any = None) -> Tuple[Any, int]:
    """参数错误响应（快捷方式）

    Args:
        msg: 错误消息
        data: 附加数据

    Returns:
        Flask响应元组
    """
    return error_response(ResponseCode.PARAM_ERROR, msg, data)


def not_found(msg: str = "资源未找到", data: Any = None) -> Tuple[Any, int]:
    """资源未找到响应（快捷方式）

    Args:
        msg: 错误消息
        data: 附加数据

    Returns:
        Flask响应元组
    """
    return error_response(ResponseCode.NOT_FOUND, msg, data)


def server_error(msg: str = "服务器内部错误", data: Any = None) -> Tuple[Any, int]:
    """服务器错误响应（快捷方式）

    Args:
        msg: 错误消息
        data: 附加数据

    Returns:
        Flask响应元组
    """
    return error_response(ResponseCode.SERVER_ERROR, msg, data)


def model_not_loaded(msg: str = "模型未加载，请先加载模型", data: Any = None) -> Tuple[Any, int]:
    """模型未加载错误响应（快捷方式）

    Args:
        msg: 错误消息
        data: 附加数据

    Returns:
        Flask响应元组
    """
    return error_response(ResponseCode.MODEL_NOT_LOADED, msg, data)


def handle_exceptions(f: Callable) -> Callable:
    """全局异常处理装饰器

    自动捕获视图函数中的异常，返回统一格式的错误响应，
    避免敏感信息泄露，同时记录完整的错误堆栈。

    Args:
        f: 被装饰的视图函数

    Returns:
        装饰后的函数

    Examples:
        >>> @app.route('/api/chat')
        ... @handle_exceptions
        ... def chat():
        ...     result = model.predict(...)
        ...     return success_response(result)
    """
    @functools.wraps(f)
    def decorated_function(*args: Any, **kwargs: Any) -> Any:
        try:
            return f(*args, **kwargs)
        except Exception as e:
            from utils.logger import get_logger
            logger = get_logger('smart_customer_service')
            logger.error(f"接口异常: {str(e)}\n{traceback.format_exc()}")
            return server_error(msg=f"服务器内部错误: {str(e)}")

    return decorated_function


def register_error_handlers(app: Flask) -> None:
    """注册Flask全局错误处理器

    为Flask应用注册统一的错误处理函数，处理404、500等HTTP错误，
    返回JSON格式的错误响应而非HTML错误页面。

    Args:
        app: Flask应用实例

    Examples:
        >>> app = Flask(__name__)
        >>> register_error_handlers(app)
    """
    from utils.logger import get_logger
    logger = get_logger('smart_customer_service')

    @app.errorhandler(404)
    def not_found_handler(error: HTTPException) -> Tuple[Any, int]:
        """处理404错误"""
        logger.warning(f"404 Not Found: {error}")
        return not_found(msg="请求的接口不存在")

    @app.errorhandler(405)
    def method_not_allowed_handler(error: HTTPException) -> Tuple[Any, int]:
        """处理405方法不允许错误"""
        logger.warning(f"405 Method Not Allowed: {error}")
        return error_response(ResponseCode.PARAM_ERROR, msg="请求方法不允许")

    @app.errorhandler(500)
    def internal_error_handler(error: HTTPException) -> Tuple[Any, int]:
        """处理500内部服务器错误"""
        logger.error(f"500 Internal Server Error: {error}\n{traceback.format_exc()}")
        return server_error(msg="服务器内部错误")

    @app.errorhandler(Exception)
    def global_exception_handler(error: Exception) -> Tuple[Any, int]:
        """处理所有未捕获的异常"""
        if isinstance(error, HTTPException):
            logger.warning(f"HTTP异常: {error}")
            return error_response(error.code, msg=error.description)

        logger.error(f"未捕获异常: {str(error)}\n{traceback.format_exc()}")
        return server_error(msg=f"服务器内部错误: {str(error)}")
