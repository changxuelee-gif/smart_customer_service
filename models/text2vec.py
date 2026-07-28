"""文本向量化模块

基于sentence-transformers封装中文文本向量化功能，支持：
- 使用shibing624/text2vec-base-chinese预训练模型
- TF-IDF fallback模式（无需下载任何模型，开箱即用）
- 自动检测计算设备（CUDA/MPS/CPU）
- 单条文本和批量文本编码
- L2归一化输出numpy向量
- 详细的中文注释和类型提示

向量归一化说明：
- 输出向量经过L2归一化，即每个向量的模长为1
- 归一化后的向量内积等于余弦相似度，范围[-1, 1]
- 对于语义匹配任务，通常相似度在[0, 1]范围内
"""

from __future__ import annotations

from typing import List, Union

import numpy as np

from utils.logger import get_module_logger


class Text2Vec:
    """中文文本向量化类

    封装SentenceTransformer模型或TF-IDF向量化，提供文本到向量的转换功能。
    输出向量经过L2归一化，可直接用于余弦相似度计算。

    支持两种运行模式：
    - transformer: 使用sentence-transformers预训练模型，效果最佳
    - tfidf: 使用TF-IDF向量化，演示模式，无需下载任何模型

    Examples:
        >>> # 初始化向量化模型
        >>> vec_model = Text2Vec()
        >>>
        >>> # 单条文本编码
        >>> vec = vec_model.encode("如何申请退款？")
        >>> vec.shape
        (768,) 或 (n_features,)
        >>>
        >>> # 批量文本编码
        >>> vecs = vec_model.encode(["退款流程", "快递查询", "价格咨询"])
        >>> vecs.shape
        (3, 768) 或 (3, n_features)
    """

    def __init__(
        self,
        model_name: str = "shibing624/text2vec-base-chinese",
        device: str = "auto",
        verbose: bool = True,
    ) -> None:
        """初始化文本向量化模型

        加载流程（逐级降级）：
        1. 尝试加载sentence-transformers预训练模型 → mode=transformer
        2. 如果加载失败，使用TF-IDF向量化 → mode=tfidf（演示模式）

        Args:
            model_name: 预训练模型名称或路径，默认为shibing624/text2vec-base-chinese
            device: 计算设备，支持'auto'/'cuda'/'cuda:0'/'mps'/'cpu'，默认为'auto'
            verbose: 是否打印设备信息，默认为True

        Raises:
            无异常：TF-IDF模式确保总是可以初始化成功
        """
        self.logger = get_module_logger(__name__)
        self.model_name = model_name
        self.verbose = verbose
        self.mode: str = "tfidf"
        self.model = None
        self.tfidf_vectorizer = None
        self.embedding_dim: int = 128

        self.logger.info(f"开始加载文本向量化模型: {model_name}")

        try:
            import torch
            from sentence_transformers import SentenceTransformer
            from utils.device import auto_select_device

            self.device = auto_select_device(device) if verbose else self._select_device_silent(device)

            self.model = SentenceTransformer(
                model_name_or_path=model_name,
                device=self.device,
            )
            self.mode = "transformer"
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            self.logger.info(f"✅ 文本向量化模型加载完成，设备: {self.device}, 模式: {self.mode}")
            self.logger.info(f"向量维度: {self.embedding_dim}")

        except Exception as e:
            self.logger.warning(f"加载sentence-transformers模型失败: {str(e)}")
            self.logger.warning("网络问题或模型未下载，将使用TF-IDF向量化模式")
            self._init_tfidf_fallback()

    def _init_tfidf_fallback(self) -> None:
        """演示模式规则匹配，训练BERT后可替换

        初始化TF-IDF向量化作为fallback：
        1. 使用jieba分词
        2. 使用sklearn的TfidfVectorizer
        3. 需要先fit一些常见句子来建立词汇表
        4. 向量L2归一化
        """
        try:
            import jieba
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.logger.info("=" * 60)
            self.logger.info("🎯 启用【TF-IDF向量化】演示模式")
            self.logger.info("   - 无需下载任何模型，开箱即用")
            self.logger.info("   - 使用TF-IDF算法进行文本向量化")
            self.logger.info("   - 提示：下载sentence-transformers模型后可获得更好效果")
            self.logger.info("=" * 60)

            self.jieba = jieba

            sample_sentences = [
                "如何申请退款", "退款多久到账", "七天无理由退货",
                "怎么查物流", "快递什么时候到", "订单什么时候发货",
                "商品有质量问题怎么办", "怎么联系人工客服",
                "这个多少钱", "有什么优惠", "价格能便宜点吗",
                "这个功能怎么用", "商品参数是什么", "保修多久",
                "你好", "谢谢", "再见",
            ]

            def tokenize(text: str) -> List[str]:
                return list(jieba.cut(text))

            self.tfidf_vectorizer = TfidfVectorizer(
                tokenizer=tokenize,
                token_pattern=None,
                max_features=512,
                ngram_range=(1, 2),
            )
            self.tfidf_vectorizer.fit(sample_sentences)
            self.embedding_dim = len(self.tfidf_vectorizer.vocabulary_)
            self.mode = "tfidf"
            self.model = None
            self.device = None

            self.logger.info(f"TF-IDF向量化初始化完成，词汇表大小: {self.embedding_dim}")

        except Exception as e:
            self.logger.error(f"TF-IDF初始化也失败了: {e}", exc_info=True)
            self._init_random_fallback()

    def _init_random_fallback(self) -> None:
        """最后兜底：随机向量（仅保证接口可用）"""
        self.logger.warning("=" * 60)
        self.logger.warning("⚠️  TF-IDF初始化失败，使用随机向量兜底")
        self.logger.warning("   检索功能将不可用，但服务不会崩溃")
        self.logger.warning("=" * 60)
        self.mode = "random"
        self.embedding_dim = 64
        self.model = None
        self.tfidf_vectorizer = None

    def _select_device_silent(self, device: str):
        """静默选择设备（不打印信息）"""
        try:
            import torch
            if device == "auto":
                if torch.cuda.is_available():
                    return torch.device("cuda:0")
                elif torch.backends.mps.is_available():
                    return torch.device("mps")
                else:
                    return torch.device("cpu")
            elif device.startswith("cuda") and torch.cuda.is_available():
                return torch.device(device)
            elif device == "mps" and torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        except Exception:
            return "cpu"

    def _tokenize_for_tfidf(self, text: str) -> List[str]:
        """对文本进行分词用于TF-IDF"""
        if hasattr(self, 'jieba') and self.jieba is not None:
            return list(self.jieba.cut(text))
        return list(text)

    def _l2_normalize(self, vectors: np.ndarray) -> np.ndarray:
        """对向量进行L2归一化

        Args:
            vectors: 输入向量数组

        Returns:
            L2归一化后的向量数组
        """
        if vectors.ndim == 1:
            norm = np.linalg.norm(vectors)
            if norm > 0:
                vectors = vectors / norm
            return vectors.astype(np.float32)
        else:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vectors = vectors / norms
            return vectors.astype(np.float32)

    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        """将文本编码为向量

        根据当前模式选择编码方式：
        - transformer: 使用sentence-transformers编码
        - tfidf: 使用TF-IDF向量化
        - random: 返回随机向量（兜底）

        Args:
            texts: 输入文本字符串或字符串列表
            batch_size: 批量编码大小，默认为32
            show_progress_bar: 是否显示进度条，默认为False
            normalize_embeddings: 是否对向量进行L2归一化，默认为True

        Returns:
            numpy数组，形状为：
            - 单条文本: (embedding_dim,)
            - 批量文本: (num_texts, embedding_dim)
        """
        if isinstance(texts, str):
            if not texts.strip():
                return np.zeros(self.embedding_dim, dtype=np.float32)
            texts = [texts]
            single_input = True
        else:
            if len(texts) == 0:
                return np.zeros((0, self.embedding_dim), dtype=np.float32)
            single_input = False

        if self.mode == "transformer" and self.model is not None:
            try:
                embeddings = self.model.encode(
                    sentences=texts,
                    batch_size=batch_size,
                    show_progress_bar=show_progress_bar,
                    normalize_embeddings=normalize_embeddings,
                    convert_to_numpy=True,
                )
                embeddings = embeddings.astype(np.float32)
                if single_input:
                    return embeddings[0]
                return embeddings
            except Exception as e:
                self.logger.error(f"Transformer编码失败: {e}, 回退到TF-IDF")
                self.mode = "tfidf"
                self.model = None
                if self.tfidf_vectorizer is None:
                    self._init_tfidf_fallback()

        if self.mode == "tfidf" and self.tfidf_vectorizer is not None:
            try:
                tfidf_matrix = self.tfidf_vectorizer.transform(texts)
                embeddings = tfidf_matrix.toarray().astype(np.float32)
                if embeddings.shape[1] < self.embedding_dim:
                    padding = np.zeros((embeddings.shape[0], self.embedding_dim - embeddings.shape[1]), dtype=np.float32)
                    embeddings = np.hstack([embeddings, padding])
                elif embeddings.shape[1] > self.embedding_dim:
                    embeddings = embeddings[:, :self.embedding_dim]
                if normalize_embeddings:
                    embeddings = self._l2_normalize(embeddings)
                if single_input:
                    return embeddings[0]
                return embeddings
            except Exception as e:
                self.logger.error(f"TF-IDF编码失败: {e}, 使用随机向量")
                self.mode = "random"

        np.random.seed(42)
        embeddings = np.random.randn(len(texts), self.embedding_dim).astype(np.float32)
        if normalize_embeddings:
            embeddings = self._l2_normalize(embeddings)
        if single_input:
            return embeddings[0]
        return embeddings

    def similarity(
        self,
        text1: Union[str, List[str]],
        text2: Union[str, List[str]],
    ) -> Union[float, np.ndarray]:
        """计算文本间的余弦相似度

        基于向量内积计算余弦相似度（因为向量已归一化，内积=余弦相似度）。

        Args:
            text1: 第一个文本或文本列表
            text2: 第二个文本或文本列表

        Returns:
            - 两个单文本: 相似度分数（float）
            - 一个单文本和一个列表: 相似度数组 (numpy array)
            - 两个列表: 相似度矩阵 (numpy array)
        """
        vec1 = self.encode(text1)
        vec2 = self.encode(text2)

        if vec1.ndim == 1 and vec2.ndim == 1:
            return float(np.dot(vec1, vec2))
        elif vec1.ndim == 1:
            return np.dot(vec2, vec1)
        elif vec2.ndim == 1:
            return np.dot(vec1, vec2)
        else:
            return np.dot(vec1, vec2.T)

    def get_embedding_dimension(self) -> int:
        """获取向量维度

        Returns:
            向量维度
        """
        return self.embedding_dim

    def get_mode(self) -> str:
        """获取当前运行模式

        Returns:
            str: 当前模式 transformer/tfidf/random
        """
        return self.mode
