"""对话API接口蓝图

提供对话相关的接口，包括：
- POST /ask - 单轮问答（无状态）
- POST /conversation - 多轮对话（有状态）
- GET /history/<session_id> - 获取对话历史
- DELETE /session/<session_id> - 清除指定会话

注意：本模块通过Flask的current_app.answer_service统一调用答案聚合服务，
不再直接调用各个子服务（IntentService/NERService/RetrievalService/DialogService），
实现服务层的统一入口和延迟加载。
"""

from __future__ import annotations

from typing import Any, Dict

from flask import Blueprint, current_app, request

from utils.response import (
    success_response,
    error_response,
    param_error,
    not_found,
    handle_exceptions,
    ResponseCode,
)

chat_bp = Blueprint("chat", __name__, url_prefix="/api/chat")


def _get_answer_service():
    """从Flask应用实例获取AnswerService

    Returns:
        AnswerService实例

    Raises:
        RuntimeError: 如果answer_service未挂载到app上
    """
    answer_service = getattr(current_app, 'answer_service', None)
    if answer_service is None:
        from service.answer_service import AnswerService
        answer_service = AnswerService.get_instance()
    return answer_service


def _get_json_data():
    """安全获取请求JSON数据

    使用request.get_json(silent=True)处理请求，处理Content-Type不正确的情况。

    Returns:
        (data, error_response): 成功时返回(data, None)，失败时返回(None, error_tuple)
    """
    data = request.get_json(silent=True)
    if data is None:
        return None, error_response(
            ResponseCode.PARAM_ERROR,
            msg="请求需要JSON格式数据，请设置Content-Type为application/json",
            http_status=400
        )
    return data, None


@chat_bp.route("/ask", methods=["POST"])
@handle_exceptions
def chat_ask():
    """单轮问答接口（无状态）

    处理用户的单次提问，不保存对话状态。
    通过AnswerService统一处理：意图识别 -> 实体提取 -> 向量检索 -> 答案选择

    Request JSON:
        question (str, 必填): 用户问题

    Returns:
        JSON: 包含answer, intent, intent_name, confidence, entities, retrieval_results, is_fallback
    """
    data, err = _get_json_data()
    if err:
        return err

    question = data.get("question", "").strip()
    if not question:
        return param_error(msg="问题内容不能为空，请提供question参数")

    answer_service = _get_answer_service()
    result = answer_service.answer_single(question)

    return success_response(data=result, msg="问答成功")


@chat_bp.route("/conversation", methods=["POST"])
@handle_exceptions
def chat_conversation():
    """多轮对话接口（有状态）

    处理用户的多轮对话，维护会话状态，支持上下文理解、槽位继承、追问和转人工。
    通过AnswerService统一处理：意图识别 -> 实体提取 -> 向量检索 -> DialogService多轮逻辑

    Request JSON:
        question (str, 必填): 用户问题
        session_id (str, 可选): 会话ID，不传则自动创建新会话

    Returns:
        JSON: 包含完整对话结果
        - answer: 机器人回复
        - session_id: 会话ID
        - intent: 意图标识
        - intent_name: 意图中文名称
        - confidence: 意图置信度
        - entities: 提取到的实体
        - slots: 当前槽位状态
        - need_human: 是否需要转人工
        - retrieval_results: 检索结果
        - is_follow_up: 是否是追问
    """
    data, err = _get_json_data()
    if err:
        return err

    question = data.get("question", "").strip()
    if not question:
        return param_error(msg="问题内容不能为空，请提供question参数")

    session_id = data.get("session_id", "").strip() or None

    answer_service = _get_answer_service()
    result = answer_service.answer_conversation(question, session_id=session_id)

    return success_response(data=result, msg="对话处理成功")


@chat_bp.route("/history/<session_id>", methods=["GET"])
@handle_exceptions
def chat_get_history(session_id: str):
    """获取对话历史

    获取指定会话的完整对话历史记录。

    Args:
        session_id: 会话ID（URL路径参数）

    Returns:
        JSON: 包含会话历史记录列表
    """
    if not session_id or not session_id.strip():
        return param_error(msg="会话ID不能为空")

    answer_service = _get_answer_service()
    services = answer_service.get_services()
    dialog_service = services.get("dialog_service")

    if dialog_service is None:
        return error_response(
            ResponseCode.MODEL_NOT_LOADED,
            msg="对话服务未加载，请先初始化服务"
        )

    state = dialog_service.get_session(session_id)
    if state is None:
        return not_found(msg=f"会话 {session_id} 不存在或已超时")

    history = dialog_service.get_history(session_id)

    return success_response(
        data={
            "session_id": session_id,
            "turn_count": state.turn_count,
            "current_intent": state.current_intent,
            "need_human": state.need_human,
            "slots": state.slots,
            "history": history,
        },
        msg="获取对话历史成功"
    )


@chat_bp.route("/session/<session_id>", methods=["DELETE"])
@handle_exceptions
def chat_delete_session(session_id: str):
    """清除指定会话

    删除指定的会话及其所有状态数据。

    Args:
        session_id: 会话ID（URL路径参数）

    Returns:
        JSON: 删除结果
    """
    if not session_id or not session_id.strip():
        return param_error(msg="会话ID不能为空")

    answer_service = _get_answer_service()
    services = answer_service.get_services()
    dialog_service = services.get("dialog_service")

    if dialog_service is None:
        return error_response(
            ResponseCode.MODEL_NOT_LOADED,
            msg="对话服务未加载，请先初始化服务"
        )

    success = dialog_service.clear_session(session_id)
    if not success:
        return not_found(msg=f"会话 {session_id} 不存在")

    return success_response(
        data={"session_id": session_id},
        msg="会话已清除"
    )
