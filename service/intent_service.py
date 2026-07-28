"""意图识别服务模块

提供意图识别的业务服务层，封装模型加载、推理逻辑和置信度策略。
主要功能：
- 单例模式确保全局唯一服务实例
- 自动检测并选择计算设备（GPU/CPU）
- 支持三种模式：
  1. 加载训练好的BERT意图分类模型（最佳效果）
  2. 加载bert-base-chinese零样本预测（演示模式）
  3. 关键词规则匹配fallback（零样本演示模式，无需下载模型）
- 实现置信度阈值策略和类别间margin判断
- 友好的模型加载失败处理
- 批量文本意图预测

置信度策略说明：
1. 当top1类别置信度 < confidence_threshold时，返回chat（闲聊）作为兜底
2. 当top1与top2类别概率差 < margin_threshold时，标记为低置信度
3. 否则返回预测的意图类别
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from utils.config import get_config
from utils.device import auto_select_device
from utils.logger import get_module_logger


INTENT_LABELS: List[str] = [
    "product_consult",
    "refund",
    "logistics",
    "price_consult",
    "transfer_human",
    "chat",
]

INTENT_NAME_MAP: Dict[str, str] = {
    "product_consult": "商品咨询",
    "refund": "售后退款",
    "logistics": "物流查询",
    "price_consult": "价格咨询",
    "transfer_human": "人工转接",
    "chat": "闲聊",
}


class IntentService:
    """意图识别服务类（单例模式）

    提供意图识别的高层服务接口，负责模型生命周期管理和推理策略执行。
    使用线程安全的单例模式，确保全局只有一个模型实例，避免重复加载占用内存。

    支持三种运行模式：
    - trained: 加载了训练好的模型，效果最佳
    - zeroshot: 使用bert-base-chinese零样本预测，效果一般
    - rule: 关键词规则匹配，演示模式，无需下载任何模型

    Examples:
        >>> # 获取服务实例
        >>> service = IntentService.get_instance()
        >>>
        >>> # 单条预测
        >>> result = service.predict("我要退款")
        >>> print(result['intent'])  # 'refund'
        >>>
        >>> # 批量预测
        >>> results = service.predict(["这个多少钱？", "我的快递到哪了？"])
    """

    _instance: Optional[IntentService] = None
    _lock: threading.Lock = threading.Lock()
    _initialized: bool = False

    def __new__(cls, *args: Any, **kwargs: Any) -> IntentService:
        """创建单例实例（线程安全）

        使用双重检查锁定机制确保线程安全的单例创建。

        Returns:
            IntentService单例实例
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """初始化意图服务

        如果实例尚未初始化，则执行模型加载等初始化操作。
        已初始化的实例再次调用__init__不会重复加载。
        """
        if self._initialized:
            return

        self.logger = get_module_logger(__name__)
        self.config = get_config()

        self.model: Any = None
        self.tokenizer: Any = None
        self.device = None
        self.model_loaded: bool = False
        self.mode: str = "rule"
        self._model_inference_failures: int = 0
        self._max_inference_failures: int = 2

        self.confidence_threshold: float = self.config.get(
            "threshold.intent_confidence", 0.5
        )
        self.margin_threshold: float = self.config.get(
            "threshold.intent_margin", 0.1
        )

        self.base_model_path: str = self.config.get(
            "model.base_model_path", "bert-base-chinese"
        )
        self.intent_model_path: str = self.config.get(
            "model.intent_model_path", "saved_models/intent_model"
        )
        self.max_seq_length: int = self.config.get(
            "model.max_seq_length", 128
        )
        self.batch_size: int = self.config.get(
            "model.batch_size", 32
        )

        self._init_rule_keywords()
        self._load_model()
        IntentService._initialized = True

    def _init_rule_keywords(self) -> None:
        """初始化规则匹配的关键词词典

        定义6类意图的关键词规则：
        - product_consult: 商品咨询
        - refund: 退款退货
        - logistics: 物流查询
        - price_consult: 价格咨询
        - transfer_human: 转人工
        - chat: 闲聊（兜底）
        """
        self.rule_keywords: Dict[str, List[str]] = {
            "product_consult": [
                "怎么用", "功能", "介绍", "参数", "保修", "质量", "怎么样",
                "怎么使", "使用方法", "说明书", "配置", "规格", "性能",
                "特点", "好不好", "耐用", "售后", "保障",
            ],
            "refund": [
                "退款", "退货", "退钱", "退订", "申请退", "退换", "退回去",
                "退款申请", "退货流程", "七天无理由", "退定金", "退差价",
                "拒收", "取消订单",
            ],
            "logistics": [
                "物流", "快递", "发货", "到货", "配送", "运输", "查一下",
                "什么时候到", "几天到", "多久到", "到哪了", "物流信息",
                "快递单号", "送货", "签收", "派件", "在途", "寄回",
                "收货地址", "改地址",
            ],
            "price_consult": [
                "多少钱", "价格", "优惠", "折扣", "便宜", "活动", "划算",
                "几块钱", "贵不贵", "最低价", "促销", "满减", "优惠券",
                "券", "打折", "秒杀", "拼团", "预售", "定金",
            ],
            "transfer_human": [
                "转人工", "人工客服", "找客服", "真人", "人工服务",
                "找人工", "活人", "客服电话", "投诉", "人工台",
            ],
            "chat": [
                "你好", "您好", "谢谢", "再见", "哈哈", "嗯", "好的",
                "hi", "hello", "嗨", "哈喽", "早上好", "下午好", "晚上好",
                "感谢", "多谢", "拜拜", "在吗", "在不在", "早上好",
            ],
        }

        self.chat_patterns = [
            re.compile(r"^[你好您好hihello嗨哈喽\s~!！?？。.]+$", re.IGNORECASE),
            re.compile(r"^(谢谢|感谢|多谢|thx|thanks).*$", re.IGNORECASE),
            re.compile(r"^(再见|拜拜|bye|88).*$", re.IGNORECASE),
            re.compile(r"^(嗯|哦|好|好的|行|可以|ok).*$", re.IGNORECASE),
        ]

    @classmethod
    def get_instance(cls) -> IntentService:
        """获取意图服务单例实例

        这是获取服务实例的推荐方式，自动创建并初始化服务。

        Returns:
            IntentService单例实例
        """
        return cls()

    def _load_model(self) -> None:
        """加载模型和Tokenizer

        加载流程（逐级降级）：
        1. 自动选择计算设备
        2. 尝试从saved_models加载已训练模型 → mode=trained
        3. 如果已训练模型不存在，尝试加载bert-base-chinese预训练模型 → mode=zeroshot
        4. 如果bert-base-chinese也加载失败，使用关键词规则匹配 → mode=rule（演示模式）

        任何加载失败都不会崩溃，最终回退到规则模式确保服务可用。
        """
        self.model_loaded = False
        self.mode = "rule"

        try:
            self.logger.info("开始加载意图识别模型...")

            device_type = self.config.get("device.type", "auto")
            self.device = auto_select_device(device_type) if device_type != "cpu" else None

            model_path = Path(self.intent_model_path)
            config_path = model_path / "config.json"
            weights_path = model_path / "pytorch_model.bin"

            if config_path.exists() and weights_path.exists():
                self.logger.info("=" * 60)
                self.logger.info("✅ 检测到训练好的意图模型，正在加载...")
                self.logger.info(f"   模型路径: {model_path}")
                self.logger.info("=" * 60)
                try:
                    from transformers import BertTokenizer
                    from models.bert_intent import IntentClassifier
                    self.model, model_config = IntentClassifier.load(
                        model_path, device=self.device
                    )
                    self.base_model_path = model_config.model_name
                    self.tokenizer = BertTokenizer.from_pretrained(self.base_model_path)
                    self.model_loaded = True
                    self.mode = "trained"
                    self.logger.info("✅ 训练好的意图识别模型加载完成！")
                except Exception as e:
                    self.logger.warning(f"加载训练模型失败: {e}")
                    self.logger.warning("尝试加载基础预训练模型...")

            if not self.model_loaded:
                self.logger.info("=" * 60)
                self.logger.info("⚠️  未找到训练好的意图模型")
                self.logger.info("   尝试加载bert-base-chinese预训练模型进行零样本预测...")
                self.logger.info("=" * 60)
                try:
                    from transformers import BertTokenizer
                    from models.bert_intent import IntentClassifier, IntentClassifierConfig
                    model_config = IntentClassifierConfig(
                        model_name=self.base_model_path,
                        max_seq_length=self.max_seq_length,
                    )
                    self.model = IntentClassifier(model_config)
                    if self.device is not None:
                        self.model = self.model.to(self.device)
                    self.model.eval()
                    self.tokenizer = BertTokenizer.from_pretrained(self.base_model_path)
                    self.model_loaded = True
                    self.mode = "zeroshot"
                    self.logger.warning("=" * 60)
                    self.logger.warning("⚠️  当前为零样本演示模式（使用基础BERT，未微调）")
                    self.logger.warning("   预测准确率可能较低，建议运行训练脚本:")
                    self.logger.warning("   python tools/train_intent.py")
                    self.logger.warning("=" * 60)
                except Exception as e:
                    self.logger.warning(f"加载bert-base-chinese失败: {e}")
                    self.logger.warning("网络问题或模型未下载，将使用关键词规则匹配模式")

        except Exception as e:
            self.logger.warning(f"模型加载过程出错: {str(e)}")

        if not self.model_loaded:
            self.logger.info("=" * 60)
            self.logger.info("🎯 启用【关键词规则匹配】演示模式")
            self.logger.info("   - 无需下载任何模型，开箱即用")
            self.logger.info("   - 基于关键词规则进行意图识别")
            self.logger.info("   - 覆盖常见6类意图：商品咨询/退款/物流/价格/转人工/闲聊")
            self.logger.info("   - 提示：训练BERT模型后可获得更准确的识别效果")
            self.logger.info("=" * 60)
            self.mode = "rule"
            self.model = None
            self.tokenizer = None

        self.logger.info(
            f"意图识别服务初始化完成，模式={self.mode}, "
            f"置信度阈值={self.confidence_threshold}, margin阈值={self.margin_threshold}"
        )

    def _rule_predict(self, text: str) -> Dict[str, float]:
        """演示模式规则匹配，训练BERT后可替换

        使用关键词规则匹配进行意图识别：
        1. 遍历每个意图类别的关键词列表
        2. 统计文本中包含的关键词数量
        3. 匹配到最多关键词的类别作为预测结果
        4. 闲聊类特殊处理（短句、问候语等）
        5. 规则匹配置信度设为0.7左右

        Args:
            text: 输入文本

        Returns:
            各类别的概率字典
        """
        text_lower = text.lower().strip()
        scores: Dict[str, float] = {label: 0.0 for label in INTENT_LABELS}

        for pattern in self.chat_patterns:
            if pattern.match(text_lower):
                scores["chat"] = 0.9
                return self._normalize_scores(scores)

        for intent, keywords in self.rule_keywords.items():
            if intent == "chat":
                continue
            match_count = 0
            for kw in keywords:
                if kw in text_lower:
                    match_count += 1
            if match_count > 0:
                scores[intent] = 0.5 + min(0.4, match_count * 0.15)

        max_score = max(scores.values())
        if max_score < 0.5:
            scores["chat"] = 0.7
        else:
            total = sum(scores.values())
            if total > 0:
                for k in scores:
                    scores[k] = scores[k] / total
                scores[max(scores, key=scores.get)] = max(scores[max(scores, key=scores.get)], 0.7)

        return self._normalize_scores(scores)

    def _normalize_scores(self, scores: Dict[str, float]) -> Dict[str, float]:
        """归一化分数到概率分布

        Args:
            scores: 原始分数字典

        Returns:
            归一化后的概率字典
        """
        total = sum(scores.values())
        if total <= 0:
            return {label: 1.0 / len(INTENT_LABELS) for label in INTENT_LABELS}
        return {k: v / total for k, v in scores.items()}

    def reload_model(self) -> bool:
        """重新加载模型

        可用于模型更新后热加载新模型，重新加载成功后会替换旧模型。

        Returns:
            bool: 重新加载是否成功
        """
        self.logger.info("重新加载意图识别模型...")
        old_model = self.model
        old_tokenizer = self.tokenizer
        old_loaded = self.model_loaded
        old_mode = self.mode

        self.model = None
        self.tokenizer = None
        self.model_loaded = False
        self.mode = "rule"

        try:
            self._load_model()
            self.logger.info(f"模型重新加载成功，模式: {self.mode}")
            return True
        except Exception as e:
            self.logger.error(f"模型重新加载失败，回滚到旧模式: {str(e)}")
            self.model = old_model
            self.tokenizer = old_tokenizer
            self.model_loaded = old_loaded
            self.mode = old_mode
            return False

    def _apply_confidence_strategy(
        self, raw_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """应用置信度策略

        对模型原始预测结果应用置信度策略：
        1. 按概率从高到低排序
        2. 检查top1置信度是否低于阈值
        3. 检查top1与top2的margin是否低于阈值
        4. 低置信度时返回chat（闲聊）并标记

        Args:
            raw_result: 模型原始预测结果字典

        Returns:
            应用策略后的结果字典
        """
        probs = raw_result["probabilities"]
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        top1_label, top1_prob = sorted_probs[0]
        top2_prob = sorted_probs[1][1] if len(sorted_probs) > 1 else 0.0

        is_low_confidence = False
        final_intent = top1_label

        if self.mode == "rule":
            final_intent = top1_label
            if top1_prob < 0.6:
                is_low_confidence = True
        else:
            if top1_prob < self.confidence_threshold:
                final_intent = "chat"
                is_low_confidence = True
                self.logger.debug(
                    f"置信度{top1_prob:.4f} < 阈值{self.confidence_threshold}，"
                    f"兜底为chat"
                )
            elif (top1_prob - top2_prob) < self.margin_threshold:
                is_low_confidence = True
                self.logger.debug(
                    f"Margin {top1_prob - top2_prob:.4f} < 阈值{self.margin_threshold}，"
                    f"标记为低置信度，top1={top1_label}({top1_prob:.4f}), "
                    f"top2={sorted_probs[1][0]}({top2_prob:.4f})"
                )

        result = {
            "intent": final_intent,
            "confidence": top1_prob,
            "probabilities": probs,
            "is_low_confidence": is_low_confidence,
            "raw_intent": top1_label,
            "top2_label": sorted_probs[1][0] if len(sorted_probs) > 1 else None,
            "top2_confidence": top2_prob,
            "mode": self.mode,
        }

        return result

    def predict(
        self,
        texts: Union[str, List[str]],
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """预测文本意图

        对输入文本进行意图识别，应用置信度策略后返回结果。
        支持单条文本和批量文本输入。

        根据当前运行模式选择预测方式：
        - trained/zeroshot: 使用BERT模型预测
        - rule: 使用关键词规则匹配

        Args:
            texts: 输入文本字符串或字符串列表

        Returns:
            单条输入返回单个结果字典，批量输入返回结果字典列表。
        """
        single_input = isinstance(texts, str)
        if single_input:
            texts = [texts]

        all_results = []

        for text in texts:
            try:
                use_model = (
                    self.mode in ["trained", "zeroshot"]
                    and self.model_loaded
                    and self.model is not None
                    and self.tokenizer is not None
                    and self._model_inference_failures < self._max_inference_failures
                )

                if use_model:
                    raw_results = self.model.predict(
                        texts=[text],
                        tokenizer=self.tokenizer,
                        device=self.device,
                        batch_size=1,
                    )
                    raw_result = raw_results[0]
                    self._model_inference_failures = 0
                else:
                    if self._model_inference_failures >= self._max_inference_failures and self.mode != "rule":
                        self.logger.warning("=" * 60)
                        self.logger.warning("🎯 BERT模型推理连续失败，自动切换到【关键词规则匹配】演示模式")
                        self.logger.warning("   提示：训练BERT模型后可获得更准确的识别效果")
                        self.logger.warning("=" * 60)
                        self.mode = "rule"
                    probs = self._rule_predict(text)
                    raw_result = {"probabilities": probs}

                processed = self._apply_confidence_strategy(raw_result)
                all_results.append(processed)

            except Exception as e:
                self.logger.error(f"意图预测失败: {str(e)}")
                self._model_inference_failures += 1
                self.logger.warning(f"模型推理失败次数: {self._model_inference_failures}/{self._max_inference_failures}")
                probs = self._rule_predict(text)
                raw_result = {"probabilities": probs}
                processed = self._apply_confidence_strategy(raw_result)
                all_results.append(processed)

        if single_input:
            return all_results[0]
        return all_results

    def _get_single_fallback_result(self) -> Dict[str, Any]:
        """获取单条兜底结果

        Returns:
            兜底结果字典
        """
        labels = INTENT_LABELS
        fallback_probs = {label: 0.0 for label in labels}
        fallback_probs["chat"] = 1.0

        return {
            "intent": "chat",
            "confidence": 0.5 if self.mode == "rule" else 0.0,
            "probabilities": fallback_probs,
            "is_low_confidence": True,
            "raw_intent": "chat",
            "mode": self.mode,
            "model_loaded": self.model_loaded,
        }

    def _get_fallback_result(
        self,
        texts: Union[str, List[str]],
        single_input: Optional[bool] = None,
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """获取降级/兜底结果

        Args:
            texts: 输入文本
            single_input: 是否为单条输入

        Returns:
            兜底结果字典或列表
        """
        if single_input is None:
            single_input = isinstance(texts, str)

        if single_input:
            return self._get_single_fallback_result()
        return [self._get_single_fallback_result() for _ in (texts if isinstance(texts, list) else [texts])]

    def is_model_loaded(self) -> bool:
        """检查模型是否已加载

        Returns:
            bool: 模型是否成功加载（规则模式也算可用）
        """
        return self.mode in ["trained", "zeroshot", "rule"]

    def get_mode(self) -> str:
        """获取当前运行模式

        Returns:
            str: 当前模式 trained/zeroshot/rule
        """
        return self.mode

    def get_labels(self) -> List[str]:
        """获取所有意图标签列表

        Returns:
            意图标签名称列表
        """
        return INTENT_LABELS.copy()

    def get_thresholds(self) -> Dict[str, float]:
        """获取当前置信度阈值配置

        Returns:
            包含confidence_threshold和margin_threshold的字典
        """
        return {
            "confidence_threshold": self.confidence_threshold,
            "margin_threshold": self.margin_threshold,
        }

    def set_thresholds(
        self,
        confidence_threshold: Optional[float] = None,
        margin_threshold: Optional[float] = None,
    ) -> None:
        """动态设置置信度阈值

        Args:
            confidence_threshold: 置信度阈值（0-1之间）
            margin_threshold: 类别间margin阈值（0-1之间）
        """
        if confidence_threshold is not None:
            if 0 <= confidence_threshold <= 1:
                self.confidence_threshold = confidence_threshold
                self.logger.info(f"更新置信度阈值为: {confidence_threshold}")
            else:
                self.logger.warning(f"置信度阈值{confidence_threshold}不在[0,1]范围内，已忽略")

        if margin_threshold is not None:
            if 0 <= margin_threshold <= 1:
                self.margin_threshold = margin_threshold
                self.logger.info(f"更新margin阈值为: {margin_threshold}")
            else:
                self.logger.warning(f"Margin阈值{margin_threshold}不在[0,1]范围内，已忽略")
