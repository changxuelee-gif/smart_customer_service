"""模型状态API接口蓝图

提供模型状态查询和管理相关的接口，包括：
- GET /status - 获取模型加载状态、设备信息、统计数据
- POST /reload - 重新加载所有模型

注意：本模块通过AnswerService统一访问各子服务，保持服务层入口统一。
"""

from __future__ import annotations

from typing import Any, Dict

from flask import Blueprint, current_app, request

from utils.config import get_config
from utils.response import (
    success_response,
    error_response,
    server_error,
    handle_exceptions,
    ResponseCode,
)

model_bp = Blueprint("model", __name__, url_prefix="/api/model")


def _get_answer_service():
    """从Flask应用实例获取AnswerService

    Returns:
        AnswerService实例
    """
    answer_service = getattr(current_app, 'answer_service', None)
    if answer_service is None:
        from service.answer_service import AnswerService
        answer_service = AnswerService.get_instance()
    return answer_service


def _get_device_str(device) -> str:
    """将torch.device转换为字符串表示

    Args:
        device: torch.device对象或None

    Returns:
        设备字符串: 'cuda', 'cuda:0', 'mps', 'cpu' 或 'unknown'
    """
    if device is None:
        return "unknown"
    device_str = str(device)
    if device_str.startswith("cuda"):
        return device_str
    elif device_str == "mps":
        return "mps"
    elif device_str == "cpu":
        return "cpu"
    return device_str


@model_bp.route("/status", methods=["GET"])
@handle_exceptions
def model_get_status():
    """获取模型加载状态

    Returns:
        JSON: 模型状态信息，包含：
        - answer_service_status: AnswerService加载状态
        - all_models_loaded: 所有模型是否已加载
        - intent_model_loaded: 意图模型是否已加载
        - ner_model_loaded: NER模型是否已加载
        - vector_model_loaded: 向量模型是否已加载
        - index_loaded: 向量索引是否已加载
        - device: 计算设备 (cpu/cuda/mps)
        - faq_count: FAQ知识库条目数
        - active_sessions: 活跃会话数
        - model_names: 各模型名称
        - thresholds: 阈值配置
    """
    answer_service = _get_answer_service()
    services = answer_service.get_services()
    config = get_config()

    intent_service = services.get("intent_service")
    ner_service = services.get("ner_service")
    retrieval_service = services.get("retrieval_service")
    dialog_service = services.get("dialog_service")

    answer_status = answer_service.get_status()

    intent_loaded = False
    ner_loaded = False
    vector_loaded = False
    index_loaded = False
    device = "unknown"
    faq_count = 0
    active_sessions = 0

    model_names: Dict[str, str] = {
        "bert_model": config.get("model.base_model_path", "bert-base-chinese"),
        "intent_model": config.get("model.intent_model_path", "saved_models/intent_model"),
        "ner_model": config.get("model.ner_model_path", "saved_models/ner_model"),
        "vector_model": config.get("retrieval.vector_model", "shibing624/text2vec-base-chinese"),
    }

    thresholds: Dict[str, Any] = {
        "intent_confidence": config.get("threshold.intent_confidence", 0.7),
        "intent_margin": config.get("threshold.intent_margin", 0.1),
        "retrieval_top_k": config.get("retrieval.top_k", 5),
        "vector_weight": 0.7,
        "bm25_weight": 0.3,
        "retrieval_score_threshold": config.get("dialog.retrieval_score_threshold", 0.3),
        "low_confidence_threshold": config.get("dialog.low_confidence_threshold", 2),
        "no_result_threshold": config.get("dialog.no_result_threshold", 3),
        "session_timeout_seconds": config.get("dialog.timeout_seconds", 1800),
    }

    vector_dim = 768

    if intent_service is not None:
        intent_loaded = intent_service.is_model_loaded()
        if intent_service.device is not None:
            device = _get_device_str(intent_service.device)
        model_names["bert_model"] = getattr(intent_service, "base_model_path", model_names["bert_model"])
        model_names["intent_model"] = getattr(intent_service, "intent_model_path", model_names["intent_model"])
        thresholds["intent_confidence"] = getattr(intent_service, "confidence_threshold", thresholds["intent_confidence"])
        thresholds["intent_margin"] = getattr(intent_service, "margin_threshold", thresholds["intent_margin"])

    if ner_service is not None:
        ner_loaded = ner_service.is_model_loaded()
        if ner_service.device is not None and device == "unknown":
            device = _get_device_str(ner_service.device)
        model_names["ner_model"] = getattr(ner_service, "ner_model_path", model_names["ner_model"])

    if retrieval_service is not None:
        vector_loaded = retrieval_service.vector_model is not None
        index_loaded = (
            retrieval_service.faiss_index is not None
            and not retrieval_service.index_dirty
        )
        faq_count = len(retrieval_service.faqs)
        if retrieval_service.vector_model is not None:
            if device == "unknown" and hasattr(retrieval_service.vector_model, 'device'):
                device = _get_device_str(retrieval_service.vector_model.device)
            model_names["vector_model"] = getattr(
                retrieval_service.vector_model, 'model_name', model_names["vector_model"]
            )
        thresholds["vector_weight"] = getattr(retrieval_service, "VECTOR_WEIGHT", thresholds["vector_weight"])
        thresholds["bm25_weight"] = getattr(retrieval_service, "BM25_WEIGHT", thresholds["bm25_weight"])
        vector_dim = getattr(retrieval_service, "vector_dim", vector_dim)

    if dialog_service is not None:
        active_sessions = dialog_service.get_session_count()
        thresholds["retrieval_score_threshold"] = getattr(
            dialog_service, "retrieval_score_threshold", thresholds["retrieval_score_threshold"]
        )
        thresholds["low_confidence_threshold"] = getattr(
            dialog_service, "low_confidence_threshold", thresholds["low_confidence_threshold"]
        )
        thresholds["no_result_threshold"] = getattr(
            dialog_service, "no_result_threshold", thresholds["no_result_threshold"]
        )
        thresholds["session_timeout_seconds"] = getattr(
            dialog_service, "timeout_seconds", thresholds["session_timeout_seconds"]
        )

    all_loaded = intent_loaded and ner_loaded and vector_loaded and index_loaded

    status_data = {
        "answer_service": answer_status,
        "all_models_loaded": all_loaded,
        "intent_model_loaded": intent_loaded,
        "ner_model_loaded": ner_loaded,
        "vector_model_loaded": vector_loaded,
        "index_loaded": index_loaded,
        "device": device,
        "faq_count": faq_count,
        "active_sessions": active_sessions,
        "model_names": model_names,
        "thresholds": thresholds,
        "vector_dim": vector_dim,
    }

    return success_response(data=status_data, msg="获取模型状态成功")


@model_bp.route("/reload", methods=["POST"])
@handle_exceptions
def model_reload():
    """重新加载所有模型

    通过AnswerService.reload()统一重新加载所有模型，支持热加载。
    注意：模型重新加载可能需要较长时间，请耐心等待。

    Returns:
        JSON: 重新加载结果
    """
    try:
        answer_service = _get_answer_service()
        success = answer_service.reload()

        if success:
            return success_response(
                data={"success": True},
                msg="所有模型重新加载成功"
            )
        else:
            return success_response(
                data={"success": False},
                msg="部分模型重新加载完成，请检查状态"
            )

    except Exception as e:
        return server_error(msg=f"模型重新加载失败: {str(e)}")
