"""知识库管理API接口蓝图

提供知识库FAQ管理相关的接口，包括：
- GET /faq - 查询FAQ列表（分页、关键词搜索）
- POST /faq - 新增单条FAQ
- PUT /faq/<faq_id> - 更新FAQ
- DELETE /faq/<faq_id> - 删除FAQ
- POST /faq/batch - 批量导入FAQ
- GET /faq/<faq_id> - 获取单条FAQ详情
- POST /build_index - 重建向量索引
- GET /stats - 获取知识库统计信息
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from flask import Blueprint, request

from service.retrieval_service import RetrievalService
from utils.response import (
    success_response,
    error_response,
    param_error,
    not_found,
    server_error,
    handle_exceptions,
    ResponseCode,
)

kb_bp = Blueprint("kb", __name__, url_prefix="/api/kb")


def _get_json_data():
    """安全获取请求JSON数据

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


def _save_index_after_modification(retrieval_service: RetrievalService):
    """修改FAQ后重建并保存索引

    Args:
        retrieval_service: 检索服务实例
    """
    try:
        retrieval_service.build_index()
        retrieval_service.save_index()
    except Exception as e:
        from utils.logger import get_module_logger
        logger = get_module_logger(__name__)
        logger.warning(f"索引保存失败: {str(e)}")


@kb_bp.route("/faq", methods=["GET"])
@handle_exceptions
def kb_list_faqs():
    """查询FAQ列表（分页）

    Query Parameters:
        page (int): 页码，默认1
        page_size (int): 每页条数，默认20，最大100
        keyword (str): 搜索关键词，匹配问题/答案/分类/关键词，默认空

    Returns:
        JSON: 分页结果，包含total/page/page_size/total_pages/items
    """
    try:
        page = int(request.args.get("page", 1))
    except (TypeError, ValueError):
        return param_error(msg="page参数必须是正整数")

    try:
        page_size = int(request.args.get("page_size", 20))
    except (TypeError, ValueError):
        return param_error(msg="page_size参数必须是正整数")

    keyword = request.args.get("keyword", "").strip()

    if page < 1:
        page = 1
    if page_size < 1:
        page_size = 20
    if page_size > 100:
        page_size = 100

    retrieval_service = RetrievalService.get_instance()
    result = retrieval_service.get_faq(page=page, page_size=page_size, keyword=keyword)

    return success_response(data=result, msg="获取FAQ列表成功")


@kb_bp.route("/faq/<faq_id>", methods=["GET"])
@handle_exceptions
def kb_get_faq(faq_id: str):
    """获取单条FAQ详情

    Args:
        faq_id: FAQ ID（URL路径参数）

    Returns:
        JSON: FAQ详情
    """
    if not faq_id or not faq_id.strip():
        return param_error(msg="FAQ ID不能为空")

    retrieval_service = RetrievalService.get_instance()

    faq = retrieval_service.faqs.get(faq_id)
    if faq is None:
        return not_found(msg=f"FAQ {faq_id} 不存在")

    return success_response(data=faq, msg="获取FAQ详情成功")


@kb_bp.route("/faq", methods=["POST"])
@handle_exceptions
def kb_create_faq():
    """新增单条FAQ

    Request JSON:
        question (str, 必填): 问题
        answer (str, 必填): 答案
        category (str, 可选): 分类
        keywords (List[str], 可选): 关键词列表

    Returns:
        JSON: 新创建的FAQ信息（包含ID）
    """
    data, err = _get_json_data()
    if err:
        return err

    question = data.get("question", "").strip()
    answer = data.get("answer", "").strip()

    if not question:
        return param_error(msg="问题内容(question)不能为空")
    if not answer:
        return param_error(msg="答案内容(answer)不能为空")

    category = data.get("category", "").strip() if data.get("category") else ""
    keywords = data.get("keywords", [])

    if keywords is not None and not isinstance(keywords, list):
        keywords = [str(keywords)]
    if keywords is None:
        keywords = []

    keywords = [str(k).strip() for k in keywords if str(k).strip()]

    retrieval_service = RetrievalService.get_instance()

    try:
        faq_id = retrieval_service.add_faq(
            question=question,
            answer=answer,
            category=category,
            keywords=keywords,
        )
    except ValueError as e:
        return param_error(msg=str(e))

    _save_index_after_modification(retrieval_service)

    new_faq = retrieval_service.faqs.get(faq_id)

    return success_response(
        data=new_faq,
        msg="FAQ添加成功"
    )


@kb_bp.route("/faq/<faq_id>", methods=["PUT"])
@handle_exceptions
def kb_update_faq(faq_id: str):
    """更新指定FAQ

    Args:
        faq_id: FAQ ID（URL路径参数）

    Request JSON:
        question (str, 可选): 新问题
        answer (str, 可选): 新答案
        category (str, 可选): 新分类
        keywords (List[str], 可选): 新关键词列表

    Returns:
        JSON: 更新后的FAQ信息
    """
    if not faq_id or not faq_id.strip():
        return param_error(msg="FAQ ID不能为空")

    data, err = _get_json_data()
    if err:
        return err

    retrieval_service = RetrievalService.get_instance()

    if faq_id not in retrieval_service.faqs:
        return not_found(msg=f"FAQ {faq_id} 不存在")

    update_kwargs = {}

    if "question" in data:
        question = data.get("question", "").strip()
        if not question:
            return param_error(msg="问题内容(question)不能为空")
        update_kwargs["question"] = question

    if "answer" in data:
        answer = data.get("answer", "").strip()
        if not answer:
            return param_error(msg="答案内容(answer)不能为空")
        update_kwargs["answer"] = answer

    if "category" in data:
        category = data.get("category", "")
        update_kwargs["category"] = category.strip() if category else ""

    if "keywords" in data:
        keywords = data.get("keywords", [])
        if keywords is not None and not isinstance(keywords, list):
            keywords = [str(keywords)]
        if keywords is None:
            keywords = []
        keywords = [str(k).strip() for k in keywords if str(k).strip()]
        update_kwargs["keywords"] = keywords

    if not update_kwargs:
        return param_error(msg="请提供需要更新的字段(question/answer/category/keywords)")

    try:
        success = retrieval_service.update_faq(faq_id=faq_id, **update_kwargs)
    except ValueError as e:
        return param_error(msg=str(e))

    if not success:
        return not_found(msg=f"FAQ {faq_id} 不存在")

    _save_index_after_modification(retrieval_service)

    updated_faq = retrieval_service.faqs.get(faq_id)

    return success_response(
        data=updated_faq,
        msg="FAQ更新成功"
    )


@kb_bp.route("/faq/<faq_id>", methods=["DELETE"])
@handle_exceptions
def kb_delete_faq(faq_id: str):
    """删除指定FAQ

    Args:
        faq_id: FAQ ID（URL路径参数）

    Returns:
        JSON: 删除结果
    """
    if not faq_id or not faq_id.strip():
        return param_error(msg="FAQ ID不能为空")

    retrieval_service = RetrievalService.get_instance()

    success = retrieval_service.delete_faq(faq_id)
    if not success:
        return not_found(msg=f"FAQ {faq_id} 不存在")

    _save_index_after_modification(retrieval_service)

    return success_response(
        data={"faq_id": faq_id},
        msg="FAQ删除成功"
    )


@kb_bp.route("/faq/batch", methods=["POST"])
@handle_exceptions
def kb_batch_import_faqs():
    """批量导入FAQ

    Request JSON:
        faqs (List[Dict]): FAQ列表，每个元素包含:
            - question (str, 必填): 问题
            - answer (str, 必填): 答案
            - category (str, 可选): 分类
            - keywords (List[str], 可选): 关键词列表

    Returns:
        JSON: 导入结果，包含成功数量和新增的FAQ ID列表
    """
    data, err = _get_json_data()
    if err:
        return err

    faqs = data.get("faqs")
    if faqs is None:
        return param_error(msg="请提供faqs参数（FAQ列表）")
    if not isinstance(faqs, list):
        return param_error(msg="faqs参数必须是列表类型")
    if len(faqs) == 0:
        return param_error(msg="faqs列表不能为空")

    valid_faqs = []
    invalid_count = 0
    for idx, faq_data in enumerate(faqs):
        if not isinstance(faq_data, dict):
            invalid_count += 1
            continue

        question = str(faq_data.get("question", "")).strip()
        answer = str(faq_data.get("answer", "")).strip()

        if not question or not answer:
            invalid_count += 1
            continue

        category = str(faq_data.get("category", "")).strip() if faq_data.get("category") else ""
        keywords = faq_data.get("keywords", [])
        if keywords is not None and not isinstance(keywords, list):
            keywords = [str(keywords)]
        if keywords is None:
            keywords = []
        keywords = [str(k).strip() for k in keywords if str(k).strip()]

        valid_faqs.append({
            "question": question,
            "answer": answer,
            "category": category,
            "keywords": keywords,
        })

    if len(valid_faqs) == 0:
        return param_error(msg="没有有效的FAQ数据，请检查每条FAQ是否包含question和answer字段")

    retrieval_service = RetrievalService.get_instance()

    added_ids = retrieval_service.add_faqs(valid_faqs)

    _save_index_after_modification(retrieval_service)

    return success_response(
        data={
            "total_count": len(faqs),
            "success_count": len(added_ids),
            "failed_count": invalid_count + (len(valid_faqs) - len(added_ids)),
            "added_ids": added_ids,
        },
        msg=f"批量导入完成，成功导入{len(added_ids)}条FAQ"
    )


@kb_bp.route("/build_index", methods=["POST"])
@handle_exceptions
def kb_build_index():
    """重建向量索引

    手动触发索引重建操作，用于FAQ数据变更后重新构建检索索引。
    重建完成后会自动保存索引到本地。

    Returns:
        JSON: 重建结果
    """
    retrieval_service = RetrievalService.get_instance()

    try:
        retrieval_service.build_index()
        retrieval_service.save_index()
    except Exception as e:
        return server_error(msg=f"索引重建失败: {str(e)}")

    stats = retrieval_service.get_stats()

    return success_response(
        data=stats,
        msg="索引重建成功"
    )


@kb_bp.route("/stats", methods=["GET"])
@handle_exceptions
def kb_get_stats():
    """获取知识库统计信息

    Returns:
        JSON: 知识库统计信息，包括:
            - total_count: FAQ总条数
            - category_distribution: 分类分布
            - index_status: 索引状态
            - vector_dim: 向量维度
            - faiss_index_size: FAISS索引大小
            - bm25_corpus_size: BM25语料大小
    """
    retrieval_service = RetrievalService.get_instance()
    stats = retrieval_service.get_stats()

    return success_response(data=stats, msg="获取知识库统计成功")
