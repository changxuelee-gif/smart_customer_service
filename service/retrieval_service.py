"""知识库检索服务模块

提供FAQ知识库的混合检索功能，支持：
- 单例模式确保全局唯一服务实例
- FAISS向量检索（IndexFlatIP内积，即余弦相似度）
- BM25关键词检索（jieba分词 + rank_bm25）
- 混合检索（向量*0.7 + BM25*0.3，归一化到0-1）
- 支持三种向量化模式：
  1. sentence-transformers预训练模型（最佳效果）
  2. TF-IDF向量化（演示模式，无需下载模型）
- FAQ条目的增删改查和分页查询
- 索引的持久化保存与加载
- 自动从data/faq_data/faq.json加载默认FAQ数据
"""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import jieba
import numpy as np

from utils.config import get_config
from utils.logger import get_module_logger


class RetrievalService:
    """知识库检索服务类（单例模式）

    提供FAQ知识库的管理和混合检索功能，负责：
    - 向量模型加载和管理（支持transformer/TF-IDF fallback）
    - FAISS向量索引的构建、查询、持久化
    - BM25关键词索引的构建和查询
    - FAQ条目的增删改查
    - 自动加载默认FAQ数据
    - 混合检索和结果融合

    使用线程安全的单例模式，确保全局只有一个索引实例，避免重复加载占用内存。
    """

    _instance: Optional[RetrievalService] = None
    _lock: threading.Lock = threading.Lock()
    _initialized: bool = False

    VECTOR_WEIGHT: float = 0.7
    BM25_WEIGHT: float = 0.3

    def __new__(cls, *args: Any, **kwargs: Any) -> RetrievalService:
        """创建单例实例（线程安全）"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def get_instance(cls) -> RetrievalService:
        """获取检索服务单例实例

        Returns:
            RetrievalService单例实例
        """
        return cls()

    def __init__(self) -> None:
        """初始化检索服务

        如果实例尚未初始化，则执行以下初始化操作：
        1. 加载配置和日志模块
        2. 加载文本向量化模型（自动fallback到TF-IDF）
        3. 尝试从本地加载FAISS索引和元数据
        4. 如果本地索引不存在，自动加载默认FAQ数据并构建索引
        5. 初始化BM25索引状态
        """
        if self._initialized:
            return

        self.logger = get_module_logger(__name__)
        self.config = get_config()

        self.faqs: Dict[str, Dict[str, Any]] = {}
        self.faq_list: List[Dict[str, Any]] = []
        self.id_to_index: Dict[str, int] = {}

        self.vector_model: Any = None
        self.faiss_index: Any = None
        self.vectors: Optional[np.ndarray] = None

        self.bm25: Any = None
        self.tokenized_corpus: List[List[str]] = []

        self.index_dirty: bool = False
        self.mode: str = "bm25"

        self.vector_db_path = self._get_vector_db_path()

        self._load_vector_model()
        self._init_index()

        try:
            self.load_index()
            self.logger.info("从本地加载索引成功")
        except FileNotFoundError:
            self.logger.info("本地索引不存在，尝试加载默认FAQ数据...")
            self._load_default_faqs()
            if len(self.faqs) > 0:
                self.build_index()
                try:
                    self.save_index()
                except Exception:
                    pass
        except Exception as e:
            self.logger.warning(f"加载本地索引失败: {str(e)}，尝试加载默认FAQ")
            self._load_default_faqs()
            if len(self.faqs) > 0:
                self.build_index()

        if len(self.faqs) == 0:
            self.logger.warning("未加载到任何FAQ数据，知识库为空")

        RetrievalService._initialized = True
        self.logger.info(f"检索服务初始化完成，模式={self.mode}, FAQ数量={len(self.faqs)}")

    def _get_project_root(self) -> Path:
        """获取项目根目录"""
        current_file = Path(__file__).resolve()
        return current_file.parent.parent

    def _get_vector_db_path(self) -> Path:
        """获取向量数据库目录路径"""
        project_root = self._get_project_root()
        vector_db_path = project_root / "vector_db"
        vector_db_path.mkdir(parents=True, exist_ok=True)
        return vector_db_path

    def _load_vector_model(self) -> None:
        """加载文本向量化模型

        加载流程：
        1. 尝试加载sentence-transformers模型
        2. 失败则自动fallback到TF-IDF（Text2Vec内部处理）
        3. 设置vector_dim和mode
        """
        try:
            self.logger.info("开始加载文本向量化模型...")
            model_name = self.config.get(
                "retrieval.vector_model",
                "shibing624/text2vec-base-chinese"
            )
            from models.text2vec import Text2Vec
            self.vector_model = Text2Vec(model_name=model_name, verbose=True)
            self.vector_dim = self.vector_model.get_embedding_dimension()
            vec_mode = self.vector_model.get_mode()
            if vec_mode == "transformer":
                self.mode = "hybrid"
                self.logger.info(f"文本向量化模型加载完成，模式=transformer, 向量维度: {self.vector_dim}")
            elif vec_mode == "tfidf":
                self.mode = "hybrid_tfidf"
                self.logger.info(f"文本向量化模型加载完成，模式=TF-IDF, 向量维度: {self.vector_dim}")
            else:
                self.mode = "bm25"
                self.logger.warning(f"向量化模型不可用，将使用纯BM25检索")
        except Exception as e:
            self.logger.error(f"文本向量化模型加载失败: {str(e)}", exc_info=True)
            self.vector_model = None
            self.vector_dim = 128
            self.mode = "bm25"
            self.logger.warning("=" * 60)
            self.logger.warning("🎯 向量模型不可用，启用【纯BM25关键词检索】模式")
            self.logger.warning("   - 无需下载任何模型，开箱即用")
            self.logger.warning("   - 仅使用BM25关键词匹配检索")
            self.logger.warning("=" * 60)

    def _load_default_faqs(self) -> None:
        """自动加载默认FAQ数据

        从data/faq_data/faq.json加载FAQ数据，确保开箱即用。
        """
        try:
            project_root = self._get_project_root()
            faq_path = project_root / "data" / "faq_data" / "faq.json"

            if not faq_path.exists():
                self.logger.warning(f"默认FAQ文件不存在: {faq_path}")
                return

            self.logger.info(f"加载默认FAQ数据: {faq_path}")
            with open(faq_path, 'r', encoding='utf-8') as f:
                faq_list = json.load(f)

            if not isinstance(faq_list, list):
                self.logger.warning("FAQ数据格式错误，应为列表")
                return

            added_count = 0
            for faq_data in faq_list:
                try:
                    question = faq_data.get('question', '').strip()
                    answer = faq_data.get('answer', '').strip()
                    if not question or not answer:
                        continue
                    faq_id = faq_data.get('id') or self._generate_id()
                    faq_item = {
                        "id": faq_id,
                        "question": question,
                        "answer": answer,
                        "category": faq_data.get('category', ''),
                        "keywords": faq_data.get('keywords', []),
                    }
                    self.faqs[faq_id] = faq_item
                    added_count += 1
                except Exception as e:
                    self.logger.warning(f"加载FAQ条目失败: {e}")
                    continue

            self.logger.info(f"默认FAQ加载完成，共加载{added_count}条")

        except Exception as e:
            self.logger.error(f"加载默认FAQ失败: {str(e)}", exc_info=True)

    def _init_index(self) -> None:
        """初始化空的FAISS索引

        创建一个空的IndexFlatIP索引（内积索引），用于余弦相似度检索。
        因为向量已经过L2归一化，内积等于余弦相似度。
        如果FAISS不可用，设置为None，后续使用纯BM25检索。
        """
        self.faiss_index = None
        self.vectors = None

        if self.vector_model is None or self.mode == "bm25":
            self.logger.debug("向量模型不可用，跳过FAISS索引初始化")
            return

        try:
            import faiss
            self.faiss_index = faiss.IndexFlatIP(self.vector_dim)
            self.vectors = np.zeros((0, self.vector_dim), dtype=np.float32)
            self.logger.debug(f"初始化空FAISS索引，维度: {self.vector_dim}")
        except Exception as e:
            self.logger.warning(f"FAISS初始化失败: {e}, 将使用纯BM25检索")
            self.mode = "bm25"

    def _tokenize(self, text: str) -> List[str]:
        """对文本进行jieba分词"""
        return list(jieba.cut(text))

    def _generate_id(self) -> str:
        """生成新的FAQ ID"""
        return f"faq_{uuid.uuid4().hex[:12]}"

    def add_faq(
        self,
        question: str,
        answer: str,
        category: str = "",
        keywords: Optional[List[str]] = None,
    ) -> str:
        """添加单条FAQ条目"""
        if not question.strip():
            raise ValueError("问题文本不能为空")
        if not answer.strip():
            raise ValueError("答案文本不能为空")
        if keywords is None:
            keywords = []

        faq_id = self._generate_id()

        faq_item = {
            "id": faq_id,
            "question": question.strip(),
            "answer": answer.strip(),
            "category": category.strip() if category else "",
            "keywords": list(keywords),
        }

        self.faqs[faq_id] = faq_item
        self.index_dirty = True

        self.logger.info(f"添加FAQ成功: {faq_id}, 问题: {question[:50]}...")
        return faq_id

    def add_faqs(self, faq_list: List[Dict[str, Any]]) -> List[str]:
        """批量添加FAQ条目"""
        if not isinstance(faq_list, list):
            raise ValueError("faq_list必须是列表类型")

        added_ids = []
        for faq_data in faq_list:
            try:
                faq_id = self.add_faq(
                    question=faq_data.get("question", ""),
                    answer=faq_data.get("answer", ""),
                    category=faq_data.get("category", ""),
                    keywords=faq_data.get("keywords", None),
                )
                added_ids.append(faq_id)
            except ValueError as e:
                self.logger.warning(f"跳过无效FAQ条目: {str(e)}")
                continue

        if added_ids:
            self.build_index()
            self.logger.info(f"批量添加FAQ完成，成功添加{len(added_ids)}条")

        return added_ids

    def delete_faq(self, faq_id: str) -> bool:
        """删除指定FAQ条目"""
        if faq_id not in self.faqs:
            self.logger.warning(f"删除FAQ失败，ID不存在: {faq_id}")
            return False

        del self.faqs[faq_id]
        self.index_dirty = True
        self.logger.info(f"删除FAQ成功: {faq_id}")
        return True

    def update_faq(
        self,
        faq_id: str,
        question: Optional[str] = None,
        answer: Optional[str] = None,
        category: Optional[str] = None,
        keywords: Optional[List[str]] = None,
    ) -> bool:
        """更新指定FAQ条目"""
        if faq_id not in self.faqs:
            self.logger.warning(f"更新FAQ失败，ID不存在: {faq_id}")
            return False

        faq_item = self.faqs[faq_id]

        if question is not None:
            if not question.strip():
                raise ValueError("问题文本不能为空")
            faq_item["question"] = question.strip()

        if answer is not None:
            if not answer.strip():
                raise ValueError("答案文本不能为空")
            faq_item["answer"] = answer.strip()

        if category is not None:
            faq_item["category"] = category.strip() if category else ""

        if keywords is not None:
            faq_item["keywords"] = list(keywords)

        self.index_dirty = True
        self.logger.info(f"更新FAQ成功: {faq_id}")
        return True

    def get_faq(
        self,
        page: int = 1,
        page_size: int = 20,
        keyword: str = "",
    ) -> Dict[str, Any]:
        """分页查询FAQ列表"""
        if page < 1:
            page = 1
        if page_size < 1:
            page_size = 20
        if page_size > 100:
            page_size = 100

        all_faqs = list(self.faqs.values())

        if keyword.strip():
            keyword_lower = keyword.strip().lower()
            filtered_faqs = []
            for faq in all_faqs:
                if (
                    keyword_lower in faq["question"].lower()
                    or keyword_lower in faq["answer"].lower()
                    or keyword_lower in faq["category"].lower()
                    or any(keyword_lower in kw.lower() for kw in faq["keywords"])
                ):
                    filtered_faqs.append(faq)
            all_faqs = filtered_faqs

        total = len(all_faqs)
        total_pages = (total + page_size - 1) // page_size if total > 0 else 0

        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        page_items = all_faqs[start_idx:end_idx]

        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "items": page_items,
        }

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """混合检索FAQ

        检索流程：
        1. 如果索引为空，直接返回空列表
        2. 如果索引脏，先重建索引
        3. 根据当前模式选择检索策略：
           - hybrid/hybrid_tfidf: 向量检索 + BM25混合
           - bm25: 纯BM25检索
        4. 返回Top-K结果

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            检索结果列表
        """
        if not query.strip():
            return []

        if len(self.faqs) == 0:
            self.logger.warning("知识库为空，返回空结果")
            return []

        if self.index_dirty:
            self.logger.debug("索引有更新，正在重建...")
            self.build_index()

        if self.bm25 is None and self.mode == "bm25":
            self._build_bm25_only()

        effective_top_k = min(top_k * 3, len(self.faq_list))

        if self.mode in ["hybrid", "hybrid_tfidf"] and self.vector_model is not None and self.faiss_index is not None:
            return self._hybrid_search(query, top_k, effective_top_k)
        else:
            return self._bm25_search(query, top_k)

    def _hybrid_search(self, query: str, top_k: int, effective_top_k: int) -> List[Dict[str, Any]]:
        """混合检索（向量+BM25）"""
        try:
            query_vector = self.vector_model.encode(query.strip())
            query_vector = query_vector.reshape(1, -1).astype(np.float32)

            import faiss
            vector_scores, vector_indices = self.faiss_index.search(
                query_vector, min(effective_top_k, self.faiss_index.ntotal)
            )

            tokenized_query = self._tokenize(query.strip())
            bm25_scores = self.bm25.get_scores(tokenized_query)

            vector_score_map: Dict[int, float] = {}
            for i, idx in enumerate(vector_indices[0]):
                if idx >= 0:
                    vector_score_map[idx] = float(max(0, vector_scores[0][i]))

            max_bm25 = np.max(bm25_scores) if len(bm25_scores) > 0 and np.max(bm25_scores) > 0 else 1.0
            normalized_bm25 = bm25_scores / max_bm25 if max_bm25 > 0 else bm25_scores

            all_indices = set(vector_score_map.keys())
            all_indices.update(range(len(self.faq_list)))

            fused_results: List[Tuple[int, float, float, float]] = []
            for idx in all_indices:
                if idx >= len(self.faq_list):
                    continue

                vec_score = vector_score_map.get(idx, 0.0)
                bm25_score = float(normalized_bm25[idx]) if idx < len(normalized_bm25) else 0.0

                fused_score = vec_score * self.VECTOR_WEIGHT + bm25_score * self.BM25_WEIGHT
                fused_score = max(0.0, min(1.0, fused_score))

                fused_results.append((idx, fused_score, vec_score, bm25_score))

            fused_results.sort(key=lambda x: x[1], reverse=True)

            results = []
            for idx, fused_score, vec_score, bm25_score in fused_results[:top_k]:
                faq = self.faq_list[idx]
                results.append({
                    "id": faq["id"],
                    "question": faq["question"],
                    "answer": faq["answer"],
                    "category": faq["category"],
                    "keywords": faq["keywords"],
                    "score": round(fused_score, 4),
                    "vector_score": round(vec_score, 4),
                    "bm25_score": round(bm25_score, 4),
                })

            return results

        except Exception as e:
            self.logger.error(f"混合检索失败: {e}, 回退到BM25检索", exc_info=True)
            return self._bm25_search(query, top_k)

    def _bm25_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """纯BM25检索（fallback）"""
        try:
            if self.bm25 is None:
                self._build_bm25_only()

            tokenized_query = self._tokenize(query.strip())
            bm25_scores = self.bm25.get_scores(tokenized_query)

            max_bm25 = np.max(bm25_scores) if len(bm25_scores) > 0 and np.max(bm25_scores) > 0 else 1.0
            normalized_scores = bm25_scores / max_bm25 if max_bm25 > 0 else bm25_scores

            scored_indices = [(i, float(normalized_scores[i])) for i in range(len(self.faq_list))]
            scored_indices.sort(key=lambda x: x[1], reverse=True)

            results = []
            for idx, score in scored_indices[:top_k]:
                faq = self.faq_list[idx]
                results.append({
                    "id": faq["id"],
                    "question": faq["question"],
                    "answer": faq["answer"],
                    "category": faq["category"],
                    "keywords": faq["keywords"],
                    "score": round(score, 4),
                    "vector_score": 0.0,
                    "bm25_score": round(score, 4),
                })

            return results

        except Exception as e:
            self.logger.error(f"BM25检索失败: {e}", exc_info=True)
            return []

    def _build_bm25_only(self) -> None:
        """仅构建BM25索引（用于fallback模式）"""
        if len(self.faqs) == 0:
            return

        self.faq_list = list(self.faqs.values())
        self.id_to_index = {faq["id"]: i for i, faq in enumerate(self.faq_list)}

        questions = [faq["question"] for faq in self.faq_list]
        self.tokenized_corpus = [self._tokenize(q) for q in questions]

        try:
            from rank_bm25 import BM25Okapi
            self.bm25 = BM25Okapi(self.tokenized_corpus)
        except Exception as e:
            self.logger.warning(f"BM25初始化失败: {e}")
            self.bm25 = None

    def build_index(self) -> None:
        """重建FAISS向量索引和BM25索引

        从当前内存中的所有FAQ条目重新构建索引：
        1. 重新生成faq_list和id_to_index映射
        2. 根据模式构建索引：
           - hybrid/hybrid_tfidf: 构建FAISS + BM25
           - bm25: 仅构建BM25
        3. 清除索引脏标记
        """
        self.logger.info("开始重建索引...")

        self.faq_list = list(self.faqs.values())
        self.id_to_index = {faq["id"]: i for i, faq in enumerate(self.faq_list)}

        if len(self.faq_list) == 0:
            self._init_index()
            self.bm25 = None
            self.tokenized_corpus = []
            self.index_dirty = False
            self.logger.info("索引重建完成（知识库为空）")
            return

        questions = [faq["question"] for faq in self.faq_list]

        self.logger.info(f"开始构建BM25索引...")
        self.tokenized_corpus = [self._tokenize(q) for q in questions]
        try:
            from rank_bm25 import BM25Okapi
            self.bm25 = BM25Okapi(self.tokenized_corpus)
        except Exception as e:
            self.logger.warning(f"BM25构建失败: {e}")
            self.bm25 = None

        if self.mode in ["hybrid", "hybrid_tfidf"] and self.vector_model is not None:
            try:
                self.logger.info(f"开始对{len(questions)}条问题进行向量化...")
                self.vectors = self.vector_model.encode(questions, batch_size=32)
                self.vectors = self.vectors.astype(np.float32)

                if self.faiss_index is not None:
                    import faiss
                    self.faiss_index = faiss.IndexFlatIP(self.vector_dim)
                    self.faiss_index.add(self.vectors)
                    self.logger.info(f"FAISS索引构建完成，大小: {self.faiss_index.ntotal}")
            except Exception as e:
                self.logger.error(f"向量索引构建失败: {e}, 将使用BM25模式", exc_info=True)
                self.mode = "bm25"
                self.faiss_index = None
                self.vectors = None

        self.index_dirty = False
        self.logger.info(
            f"索引重建完成，共{len(self.faq_list)}条FAQ，模式={self.mode}"
        )

    def save_index(self) -> bool:
        """保存索引到本地文件"""
        try:
            if self.index_dirty:
                self.build_index()

            if self.mode == "bm25":
                self.logger.info("BM25模式下仅保存元数据")

            index_path = self.vector_db_path / "faiss.index"
            metadata_path = self.vector_db_path / "metadata.json"

            if self.faiss_index is not None and self.vectors is not None:
                import faiss
                self.logger.info(f"保存FAISS索引到: {index_path}")
                faiss.write_index(self.faiss_index, str(index_path))

            metadata = {
                "version": "1.0",
                "vector_dim": self.vector_dim,
                "total_count": len(self.faq_list),
                "mode": self.mode,
                "faqs": self.faq_list,
            }

            self.logger.info(f"保存元数据到: {metadata_path}")
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)

            self.logger.info(f"索引保存成功，共{len(self.faq_list)}条FAQ")
            return True

        except Exception as e:
            self.logger.error(f"保存索引失败: {str(e)}", exc_info=True)
            return False

    def load_index(self) -> None:
        """从本地文件加载索引"""
        metadata_path = self.vector_db_path / "metadata.json"
        index_path = self.vector_db_path / "faiss.index"

        if not metadata_path.exists():
            raise FileNotFoundError(f"元数据文件不存在: {metadata_path}")

        self.logger.info(f"从{metadata_path}加载元数据...")
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        self.faq_list = metadata.get("faqs", [])
        self.vector_dim = metadata.get("vector_dim", getattr(self, 'vector_dim', 128))
        saved_mode = metadata.get("mode", "hybrid")
        self.faqs = {faq["id"]: faq for faq in self.faq_list}
        self.id_to_index = {faq["id"]: i for i, faq in enumerate(self.faq_list)}

        if len(self.faq_list) > 0:
            self.logger.info("重建BM25索引...")
            questions = [faq["question"] for faq in self.faq_list]
            self.tokenized_corpus = [self._tokenize(q) for q in questions]
            try:
                from rank_bm25 import BM25Okapi
                self.bm25 = BM25Okapi(self.tokenized_corpus)
            except Exception as e:
                self.logger.warning(f"BM25加载失败: {e}")
                self.bm25 = None

            if index_path.exists() and self.mode in ["hybrid", "hybrid_tfidf"]:
                try:
                    import faiss
                    self.logger.info(f"从{index_path}加载FAISS索引...")
                    self.faiss_index = faiss.read_index(str(index_path))
                    self.vectors = np.zeros((len(self.faq_list), self.vector_dim), dtype=np.float32)
                    if self.faiss_index.ntotal == len(self.faq_list):
                        for i in range(len(self.faq_list)):
                            self.vectors[i] = self.faiss_index.reconstruct(i)
                except Exception as e:
                    self.logger.warning(f"FAISS索引加载失败: {e}, 将使用BM25检索")
                    self.faiss_index = None
                    self.vectors = None
            else:
                self.faiss_index = None
                self.vectors = None
                if self.mode not in ["bm25"]:
                    self.mode = "bm25" if self.bm25 is not None else "bm25"
        else:
            self.bm25 = None
            self.tokenized_corpus = []
            self.vectors = None
            self.faiss_index = None

        self.index_dirty = False
        self.logger.info(
            f"索引加载完成，共{len(self.faq_list)}条FAQ，模式={self.mode}"
        )

    def get_stats(self) -> Dict[str, Any]:
        """获取知识库统计信息"""
        category_dist: Dict[str, int] = {}
        for faq in self.faqs.values():
            cat = faq["category"] if faq["category"] else "未分类"
            category_dist[cat] = category_dist.get(cat, 0) + 1

        return {
            "total_count": len(self.faqs),
            "category_distribution": category_dist,
            "index_status": "dirty" if self.index_dirty else "ready",
            "vector_dim": getattr(self, "vector_dim", 128),
            "faiss_index_size": self.faiss_index.ntotal if self.faiss_index else 0,
            "bm25_corpus_size": len(self.tokenized_corpus),
            "vector_db_path": str(self.vector_db_path),
            "mode": self.mode,
        }

    def clear_all(self) -> None:
        """清空所有FAQ和索引"""
        self.faqs.clear()
        self.faq_list.clear()
        self.id_to_index.clear()
        self.tokenized_corpus.clear()
        self.bm25 = None
        self._init_index()
        self.index_dirty = False
        self.logger.info("知识库已清空")

    def get_mode(self) -> str:
        """获取当前检索模式"""
        return self.mode
