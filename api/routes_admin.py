"""管理后台API接口蓝图和页面路由

提供管理后台相关的接口，包括：
- 获取活跃会话列表
- 查询会话详情
- 清除指定会话
- 清除所有会话
- Web页面路由（首页、仪表盘、知识库管理、对话记录、模型状态、接口测试）
"""

from __future__ import annotations

from flask import Blueprint, request, render_template

from service.dialog_service import DialogService
from utils.response import (
    success_response,
    error_response,
    param_error,
    not_found,
    handle_exceptions,
    ResponseCode,
)

admin_bp = Blueprint("admin", __name__, url_prefix="/api/admin")

page_bp = Blueprint("page", __name__)


@admin_bp.route("/sessions", methods=["GET"])
@handle_exceptions
def admin_list_sessions():
    """获取所有活跃会话列表

    Query Parameters:
        无

    Returns:
        活跃会话列表
    """
    dialog_service = DialogService.get_instance()
    sessions = dialog_service.get_all_sessions()

    return success_response(
        data={
            "total": len(sessions),
            "sessions": sessions
        },
        msg="获取活跃会话列表成功"
    )


@admin_bp.route("/sessions/<session_id>", methods=["GET"])
@handle_exceptions
def admin_get_session_detail(session_id: str):
    """获取指定会话详情（包含历史记录）

    Args:
        session_id: 会话ID

    Returns:
        会话详情，包含完整历史记录
    """
    dialog_service = DialogService.get_instance()
    state = dialog_service.get_session(session_id)

    if state is None:
        return not_found(msg=f"会话 {session_id} 不存在或已超时")

    history = dialog_service.get_history(session_id)

    return success_response(
        data={
            "session": state.to_dict(),
            "history": history
        },
        msg="获取会话详情成功"
    )


@admin_bp.route("/sessions/<session_id>", methods=["DELETE"])
@handle_exceptions
def admin_delete_session(session_id: str):
    """删除指定会话

    Args:
        session_id: 会话ID

    Returns:
        删除结果
    """
    dialog_service = DialogService.get_instance()
    success = dialog_service.clear_session(session_id)

    if not success:
        return not_found(msg=f"会话 {session_id} 不存在")

    return success_response(
        data={"session_id": session_id},
        msg="会话已删除"
    )


@admin_bp.route("/sessions", methods=["DELETE"])
@handle_exceptions
def admin_clear_all_sessions():
    """清除所有活跃会话

    Returns:
        清除结果
    """
    dialog_service = DialogService.get_instance()
    count_before = dialog_service.get_session_count()

    session_ids = list(dialog_service.sessions.keys())
    for sid in session_ids:
        dialog_service.clear_session(sid)

    return success_response(
        data={"cleared_count": count_before},
        msg=f"已清除 {count_before} 个会话"
    )


# ==================== Web页面路由 ====================

@page_bp.route("/", methods=["GET"])
def page_index():
    """首页 - 对话演示页面"""
    return render_template("index.html")


@page_bp.route("/admin/dashboard", methods=["GET"])
def page_admin_dashboard():
    """管理后台 - 仪表盘页面"""
    return render_template("admin/dashboard.html")


@page_bp.route("/admin/knowledge", methods=["GET"])
def page_admin_knowledge():
    """管理后台 - 知识库管理页面"""
    return render_template("admin/knowledge.html")


@page_bp.route("/admin/dialogs", methods=["GET"])
def page_admin_dialogs():
    """管理后台 - 对话记录页面"""
    return render_template("admin/dialogs.html")


@page_bp.route("/admin/models", methods=["GET"])
def page_admin_models():
    """管理后台 - 模型状态页面"""
    return render_template("admin/models.html")


@page_bp.route("/admin/test", methods=["GET"])
def page_admin_test():
    """管理后台 - 接口测试页面"""
    return render_template("admin/test.html")
