"""答案聚合服务模块

提供统一的答案聚合入口，整合意图识别、实体提取、向量检索和对话管理能力。
主要功能：
- 单例模式确保全局唯一服务实例
- 子服务延迟加载（首次调用时才加载模型，加快服务启动速度）
- 单轮问答（无状态）：意图识别 -> NER -> 检索 -> 答案选择
- 多轮对话（有状态）：意图识别 -> NER -> 检索 -> DialogService多轮逻辑
- 预设回复话术库（问候、感谢、道歉、转人工、兜底）
- 模型加载容错处理，降级返回友好提示
- 服务状态查询和模型热重载

使用说明：
1. 启动时只创建AnswerService实例，不会立即加载大模型
2. 第一次调用answer_single/answer_conversation时会触发模型加载
3. 可通过后台线程预加载模型，减少首次请求等待时间
4. 模型加载失败不会导致服务崩溃，而是返回降级回复
"""

from __future__ import annotations

import random
import threading
import time
from typing import Any, Dict, List, Optional

from utils.config import get_config
from utils.logger import get_module_logger


class AnswerService:
    """答案聚合服务类（单例模式）

    统一封装所有AI能力子服务，提供简洁的问答接口给API层调用。
    采用延迟加载策略，避免服务启动时加载所有大模型导致启动过慢。

    设计要点：
    - 子服务实例初始化为None，首次访问时才创建（触发模型加载）
    - 使用线程锁保证懒加载的线程安全
    - 模型加载过程中其他请求会等待，避免重复加载
    - 每个子服务独立容错，单个服务加载失败不影响整体服务可用性

    Examples:
        >>> # 获取服务实例（此时不会加载模型）
        >>> service = AnswerService.get_instance()
        >>>
        >>> # 单轮问答（首次调用会加载模型）
        >>> result = service.answer_single("你好")
        >>> print(result['answer'])
        >>>
        >>> # 多轮对话
        >>> result = service.answer_conversation("我的快递到哪了？")
        >>> session_id = result['session_id']
    """

    _instance: Optional[AnswerService] = None
    _lock: threading.Lock = threading.Lock()
    _initialized: bool = False

    INTENT_NAME_MAP: Dict[str, str] = {
        "product_consult": "商品咨询",
        "refund": "售后退款",
        "logistics": "物流查询",
        "price_consult": "价格咨询",
        "transfer_human": "人工转接",
        "chat": "闲聊",
    }

    GREETING_MESSAGES: List[str] = [
        "您好！请问有什么可以帮您？",
        "你好呀！我是智能客服小助手，很高兴为您服务~",
        "您好！欢迎咨询，请问您想了解什么？",
        "Hi！有什么我可以帮助您的吗？",
    ]

    THANKS_REPLIES: List[str] = [
        "不客气！很高兴能帮到您，祝您生活愉快！",
        "不用谢！如果还有其他问题，随时欢迎咨询~",
        "您的满意就是我们最大的动力！还有什么可以帮您的吗？",
    ]

    APOLOGY_MESSAGES: List[str] = [
        "非常抱歉给您带来不便，我们会尽快为您解决问题。",
        "对不起让您久等了，请您谅解。",
        "非常抱歉，关于这个问题我需要进一步为您核实。",
    ]

    TRANSFER_HUMAN_MESSAGES: List[str] = [
        "正在为您转接人工客服，请稍候...",
        "好的，马上为您联系人工客服，请您耐心等待。",
        "已收到您的转人工请求，正在为您接入人工服务...",
    ]

    FALLBACK_MESSAGES: List[str] = [
        "抱歉，我暂时无法回答您的问题，请您换一种方式描述，或者联系人工客服。",
        "不好意思，这个问题我还在学习中，建议您咨询人工客服获取更准确的帮助。",
        "抱歉未能理解您的问题，您可以描述得更详细一些吗？或者输入\"转人工\"联系客服。",
    ]

    CHAT_DEFAULT_REPLIES: List[str] = [
        "嗯嗯，我在的~请问有什么可以帮您？",
        "好的呢！还有什么想了解的吗？",
        "感谢您的咨询，祝您生活愉快！如果还有问题随时来找我哦~",
    ]

    def __new__(cls, *args: Any, **kwargs: Any) -> AnswerService:
        """创建单例实例（线程安全）

        使用双重检查锁定机制确保线程安全的单例创建。

        Returns:
            AnswerService单例实例
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """初始化答案聚合服务

        初始化时只创建基本属性，不会加载任何大模型。
        各个子服务（意图、NER、检索、对话）采用延迟加载策略，
        首次访问时才会真正实例化并加载模型。

        已初始化的实例再次调用__init__不会重复初始化。
        """
        if self._initialized:
            return

        self.logger = get_module_logger(__name__)
        self.config = get_config()

        self._intent_service: Any = None
        self._ner_service: Any = None
        self._retrieval_service: Any = None
        self._dialog_service: Any = None

        self._services_loading: bool = False
        self._services_load_error: Optional[str] = None
        self._load_lock: threading.Lock = threading.Lock()

        self._is_loaded: bool = False
        self._load_start_time: Optional[float] = None
        self._load_end_time: Optional[float] = None

        self.top_k: int = self.config.get("retrieval.top_k", 5)
        self.retrieval_score_threshold: float = self.config.get(
            "dialog.retrieval_score_threshold", 0.3
        )

        AnswerService._initialized = True
        self.logger.info("答案聚合服务初始化完成（子服务延迟加载）")

    @classmethod
    def get_instance(cls) -> AnswerService:
        """获取答案聚合服务单例实例

        这是获取服务实例的推荐方式，自动创建并初始化服务对象。
        注意：此方法不会加载模型，首次调用问答接口时才会加载。

        Returns:
            AnswerService单例实例
        """
        return cls()

    def _ensure_services_loaded(self) -> None:
        """确保所有子服务已加载（核心懒加载逻辑）

        这是实现延迟加载的核心方法：
        1. 如果服务已加载，直接返回
        2. 如果正在加载中，等待加载完成
        3. 如果未加载，获取锁并开始加载各个子服务
        4. 加载过程中捕获异常，记录错误但不崩溃
        5. 任何子服务加载失败，服务仍然可用（降级模式）

        线程安全设计：
        - 使用_load_lock保证同一时间只有一个线程执行加载
        - 其他线程会等待加载完成后继续执行
        - 加载失败后下次调用会重试
        """
        if self._is_loaded:
            return

        with self._load_lock:
            if self._is_loaded:
                return

            if self._services_loading:
                while self._services_loading:
                    time.sleep(0.1)
                return

            self._services_loading = True
            self._services_load_error = None
            self._load_start_time = time.time()
            self.logger.info("=" * 60)
            self.logger.info("开始加载所有AI子服务（首次加载可能需要几分钟，请耐心等待...）")
            self.logger.info("=" * 60)

            try:
                self._load_intent_service()
                self._load_ner_service()
                self._load_retrieval_service()
                self._load_dialog_service()

                self._is_loaded = True
                self._load_end_time = time.time()
                elapsed = self._load_end_time - self._load_start_time
                self.logger.info("=" * 60)
                self.logger.info(f"所有AI子服务加载完成！耗时: {elapsed:.2f}秒")
                self.logger.info("=" * 60)

            except Exception as e:
                self._services_load_error = str(e)
                self.logger.error(f"服务加载过程中发生错误: {str(e)}", exc_info=True)
                self.logger.warning("服务将以降级模式运行，部分功能可能不可用")
            finally:
                self._services_loading = False

    def _load_intent_service(self) -> None:
        """加载意图识别服务

        从service.intent_service导入IntentService并创建实例。
        IntentService的__init__会加载BERT意图分类模型。
        如果加载失败，记录错误但不抛出异常，服务继续运行（降级模式）。
        """
        try:
            self.logger.info("[1/4] 正在加载意图识别服务...")
            from service.intent_service import IntentService
            self._intent_service = IntentService.get_instance()
            if self._intent_service.is_model_loaded():
                self.logger.info("[1/4] 意图识别服务加载成功")
            else:
                self.logger.warning("[1/4] 意图识别模型加载失败，意图识别将返回兜底结果")
        except Exception as e:
            self.logger.error(f"[1/4] 意图识别服务加载异常: {str(e)}", exc_info=True)
            self._intent_service = None

    def _load_ner_service(self) -> None:
        """加载命名实体识别服务

        从service.ner_service导入NERService并创建实例。
        NERService的__init__会加载BERT-CRF NER模型。
        如果加载失败，记录错误但不抛出异常，实体识别将返回空列表。
        """
        try:
            self.logger.info("[2/4] 正在加载命名实体识别服务...")
            from service.ner_service import NERService
            self._ner_service = NERService.get_instance()
            if self._ner_service.is_model_loaded():
                self.logger.info("[2/4] 命名实体识别服务加载成功")
            else:
                self.logger.warning("[2/4] NER模型加载失败，实体识别将返回空列表")
        except Exception as e:
            self.logger.error(f"[2/4] 命名实体识别服务加载异常: {str(e)}", exc_info=True)
            self._ner_service = None

    def _load_retrieval_service(self) -> None:
        """加载知识库检索服务

        从service.retrieval_service导入RetrievalService并创建实例。
        RetrievalService的__init__会加载文本向量化模型和FAISS索引。
        如果加载失败，记录错误但不抛出异常，检索将返回空结果。
        """
        try:
            self.logger.info("[3/4] 正在加载知识库检索服务...")
            from service.retrieval_service import RetrievalService
            self._retrieval_service = RetrievalService.get_instance()
            stats = self._retrieval_service.get_stats()
            self.logger.info(
                f"[3/4] 知识库检索服务加载成功，知识库共{stats['total_count']}条FAQ"
            )
        except Exception as e:
            self.logger.error(f"[3/4] 知识库检索服务加载异常: {str(e)}", exc_info=True)
            self._retrieval_service = None

    def _load_dialog_service(self) -> None:
        """加载对话状态管理服务

        从service.dialog_service导入DialogService并创建实例。
        DialogService本身不需要加载大模型，只初始化内存存储。
        """
        try:
            self.logger.info("[4/4] 正在加载对话状态管理服务...")
            from service.dialog_service import DialogService
            self._dialog_service = DialogService.get_instance()
            self.logger.info("[4/4] 对话状态管理服务加载成功")
        except Exception as e:
            self.logger.error(f"[4/4] 对话状态管理服务加载异常: {str(e)}", exc_info=True)
            self._dialog_service = None

    def _convert_ner_entities_for_dialog(
        self,
        ner_entities: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """将NER服务返回的实体格式转换为DialogService期望的格式

        NER服务返回格式:
            {"text": "123456", "type": "order_id", "start": 5, "end": 11, "type_name": "订单号"}

        DialogService期望格式:
            {"entity": "order_id", "value": "123456", ...}

        Args:
            ner_entities: NER服务返回的实体列表

        Returns:
            转换后的实体列表，包含DialogService需要的entity和value字段
        """
        converted = []
        for ent in ner_entities:
            converted.append({
                "entity": ent.get("type", ""),
                "value": ent.get("text", ""),
                "text": ent.get("text", ""),
                "type": ent.get("type", ""),
                "start": ent.get("start", 0),
                "end": ent.get("end", 0),
                "type_name": ent.get("type_name", ""),
            })
        return converted

    def _select_chat_response(self, question: str) -> str:
        """为闲聊意图选择合适的回复

        根据用户输入的关键词判断闲聊类型，返回对应的预设回复。
        简单的关键词匹配规则：
        - 包含"你好"/"hi"/"hello"/"嗨" -> 问候语
        - 包含"谢谢"/"感谢"/"多谢" -> 感谢回复
        - 包含"对不起"/"抱歉"/"不好意思" -> 道歉回复
        - 其他 -> 默认闲聊回复

        Args:
            question: 用户输入文本

        Returns:
            选择的闲聊回复文本（随机选择同类型回复中的一条）
        """
        question_lower = question.lower().strip()

        greeting_keywords = ["你好", "您好", "hi", "hello", "嗨", "哈喽", "早上好", "下午好", "晚上好"]
        thanks_keywords = ["谢谢", "感谢", "多谢", "thanks", "thank you", "thx"]
        apology_keywords = ["对不起", "抱歉", "不好意思", "打扰了", "麻烦了"]

        for kw in greeting_keywords:
            if kw in question_lower:
                return random.choice(self.GREETING_MESSAGES)

        for kw in thanks_keywords:
            if kw in question_lower:
                return random.choice(self.THANKS_REPLIES)

        for kw in apology_keywords:
            if kw in question_lower:
                return random.choice(self.APOLOGY_MESSAGES)

        return random.choice(self.CHAT_DEFAULT_REPLIES)

    def _get_fallback_answer(self) -> str:
        """获取兜底回复

        当无法回答用户问题时（无检索结果、低置信度、服务降级等），
        返回预设的兜底话术，引导用户换种方式提问或转人工。

        Returns:
            随机选择的兜底回复文本
        """
        return random.choice(self.FALLBACK_MESSAGES)

    def _get_transfer_human_message(self) -> str:
        """获取转人工回复

        当用户意图为transfer_human时，返回转接人工客服的话术。

        Returns:
            随机选择的转人工回复文本
        """
        return random.choice(self.TRANSFER_HUMAN_MESSAGES)

    def answer_single(self, question: str) -> Dict[str, Any]:
        """单轮问答（无状态）

        处理用户的单次提问，不保存对话状态。完整处理流程：
        1. 确保所有子服务已加载（懒加载）
        2. 调用意图识别服务获取intent和confidence
        3. 调用NER服务提取实体
        4. 如果意图是transfer_human，直接返回转接话术
        5. 调用向量检索获取相关FAQ
        6. 根据意图和检索结果选择答案：
           - 闲聊意图(chat)：返回预设礼貌回复
           - 其他意图：有检索结果取Top1的answer；无结果返回兜底回复
        7. 返回完整结果字典

        异常处理：
        - 任何步骤发生异常，返回兜底回复，不抛出异常给上层
        - 单个子服务不可用（如模型加载失败），其他服务继续工作

        Args:
            question: 用户问题文本

        Returns:
            结果字典，包含：
            - answer (str): 机器人回复文本
            - intent (str): 意图标识
            - intent_name (str): 意图中文名称
            - confidence (float): 意图置信度（0-1）
            - entities (List[Dict]): 提取到的实体列表
            - retrieval_results (List[Dict]): 检索到的FAQ列表（Top-K）
            - is_fallback (bool): 是否为兜底回复
        """
        if not question or not question.strip():
            return {
                "answer": self._get_fallback_answer(),
                "intent": "chat",
                "intent_name": self.INTENT_NAME_MAP["chat"],
                "confidence": 0.0,
                "entities": [],
                "retrieval_results": [],
                "is_fallback": True,
            }

        question = question.strip()

        try:
            self._ensure_services_loaded()
        except Exception as e:
            self.logger.error(f"加载服务失败: {str(e)}", exc_info=True)
            return {
                "answer": self._get_fallback_answer(),
                "intent": "chat",
                "intent_name": self.INTENT_NAME_MAP["chat"],
                "confidence": 0.0,
                "entities": [],
                "retrieval_results": [],
                "is_fallback": True,
            }

        intent_result = self._predict_intent(question)
        entities = self._predict_entities(question)

        intent = intent_result.get("intent", "chat")
        confidence = intent_result.get("confidence", 0.0)
        intent_name = self.INTENT_NAME_MAP.get(intent, intent)
        is_low_confidence = intent_result.get("is_low_confidence", False)

        if intent == "transfer_human":
            return {
                "answer": self._get_transfer_human_message(),
                "intent": intent,
                "intent_name": intent_name,
                "confidence": confidence,
                "entities": entities,
                "retrieval_results": [],
                "is_fallback": False,
            }

        retrieval_results = self._do_retrieval(question)

        answer: str
        is_fallback: bool = False

        if intent == "chat":
            answer = self._select_chat_response(question)
        else:
            if retrieval_results and len(retrieval_results) > 0:
                top_result = retrieval_results[0]
                top_score = top_result.get("score", 0.0)
                if top_score >= self.retrieval_score_threshold:
                    answer = top_result.get("answer", self._get_fallback_answer())
                else:
                    answer = self._get_fallback_answer()
                    is_fallback = True
            else:
                answer = self._get_fallback_answer()
                is_fallback = True

        if is_low_confidence and intent != "chat" and not is_fallback:
            if retrieval_results and len(retrieval_results) > 0:
                if self._dialog_service is not None:
                    answer = f"{answer}\n\n{self._dialog_service.LOW_CONFIDENCE_SUFFIX}"

        return {
            "answer": answer,
            "intent": intent,
            "intent_name": intent_name,
            "confidence": confidence,
            "entities": entities,
            "retrieval_results": retrieval_results,
            "is_fallback": is_fallback,
        }

    def answer_conversation(
        self,
        question: str,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """多轮对话（有状态）

        处理用户的多轮对话，维护会话状态，支持上下文理解、槽位继承、追问和转人工。
        完整处理流程：
        1. 确保所有子服务已加载（懒加载）
        2. 调用意图识别服务获取intent和confidence
        3. 调用NER服务提取实体
        4. 调用向量检索获取相关FAQ
        5. 调用DialogService.process_turn()处理多轮对话逻辑
        6. 返回DialogService处理结果

        Args:
            question: 用户问题文本
            session_id: 会话ID，不传或不存在时自动创建新会话

        Returns:
            结果字典，包含：
            - answer (str): 机器人回复文本
            - session_id (str): 会话ID（后续对话需携带）
            - intent (str): 意图标识
            - intent_name (str): 意图中文名称
            - confidence (float): 意图置信度
            - entities (List[Dict]): 提取到的实体列表（原始NER格式）
            - slots (Dict): 当前槽位状态
            - need_human (bool): 是否需要转人工
            - retrieval_results (List[Dict]): 检索结果
            - is_follow_up (bool): 是否是追问
        """
        if not question or not question.strip():
            fallback_result = {
                "answer": self._get_fallback_answer(),
                "session_id": session_id or "",
                "intent": "chat",
                "intent_name": self.INTENT_NAME_MAP["chat"],
                "confidence": 0.0,
                "entities": [],
                "slots": {},
                "need_human": False,
                "retrieval_results": [],
                "is_follow_up": False,
            }
            if self._dialog_service is not None or session_id:
                try:
                    self._ensure_services_loaded()
                    if not session_id:
                        session_id = self._dialog_service.create_session()
                    fallback_result["session_id"] = session_id
                except Exception:
                    pass
            return fallback_result

        question = question.strip()

        try:
            self._ensure_services_loaded()
        except Exception as e:
            self.logger.error(f"加载服务失败: {str(e)}", exc_info=True)
            return {
                "answer": self._get_fallback_answer(),
                "session_id": session_id or "",
                "intent": "chat",
                "intent_name": self.INTENT_NAME_MAP["chat"],
                "confidence": 0.0,
                "entities": [],
                "slots": {},
                "need_human": False,
                "retrieval_results": [],
                "is_follow_up": False,
            }

        intent_result = self._predict_intent(question)
        entities_raw = self._predict_entities(question)
        entities_for_dialog = self._convert_ner_entities_for_dialog(entities_raw)
        retrieval_results = self._do_retrieval(question)

        if self._dialog_service is None:
            intent = intent_result.get("intent", "chat")
            intent_name = self.INTENT_NAME_MAP.get(intent, intent)
            answer = self._get_fallback_answer()
            if retrieval_results and len(retrieval_results) > 0:
                answer = retrieval_results[0].get("answer", answer)
            return {
                "answer": answer,
                "session_id": session_id or "",
                "intent": intent,
                "intent_name": intent_name,
                "confidence": intent_result.get("confidence", 0.0),
                "entities": entities_raw,
                "slots": {},
                "need_human": intent == "transfer_human",
                "retrieval_results": retrieval_results,
                "is_follow_up": False,
            }

        dialog_result = self._dialog_service.process_turn(
            user_input=question,
            intent_result=intent_result,
            entities=entities_for_dialog,
            retrieval_results=retrieval_results,
            session_id=session_id,
        )

        dialog_result["entities"] = entities_raw

        return dialog_result

    def _predict_intent(self, question: str) -> Dict[str, Any]:
        """调用意图识别服务预测意图（内部方法，带容错）

        Args:
            question: 用户问题文本

        Returns:
            意图识别结果字典，失败时返回兜底结果
        """
        if self._intent_service is None:
            return {
                "intent": "chat",
                "confidence": 0.0,
                "probabilities": {},
                "is_low_confidence": True,
                "raw_intent": "chat",
            }
        try:
            return self._intent_service.predict(question)
        except Exception as e:
            self.logger.error(f"意图预测失败: {str(e)}", exc_info=True)
            return {
                "intent": "chat",
                "confidence": 0.0,
                "probabilities": {},
                "is_low_confidence": True,
                "raw_intent": "chat",
            }

    def _predict_entities(self, question: str) -> List[Dict[str, Any]]:
        """调用NER服务提取实体（内部方法，带容错）

        Args:
            question: 用户问题文本

        Returns:
            实体列表，失败时返回空列表
        """
        if self._ner_service is None:
            return []
        try:
            return self._ner_service.predict(question)
        except Exception as e:
            self.logger.error(f"实体提取失败: {str(e)}", exc_info=True)
            return []

    def _do_retrieval(self, question: str) -> List[Dict[str, Any]]:
        """调用检索服务进行FAQ检索（内部方法，带容错）

        Args:
            question: 用户问题文本

        Returns:
            检索结果列表，失败时返回空列表
        """
        if self._retrieval_service is None:
            return []
        try:
            return self._retrieval_service.search(question, top_k=self.top_k)
        except Exception as e:
            self.logger.error(f"知识检索失败: {str(e)}", exc_info=True)
            return []

    def get_services(self) -> Dict[str, Any]:
        """获取所有子服务实例（供API层查询状态使用）

        Returns:
            字典，包含各子服务实例：
            - intent_service: 意图识别服务（可能为None）
            - ner_service: NER服务（可能为None）
            - retrieval_service: 检索服务（可能为None）
            - dialog_service: 对话服务（可能为None）
        """
        return {
            "intent_service": self._intent_service,
            "ner_service": self._ner_service,
            "retrieval_service": self._retrieval_service,
            "dialog_service": self._dialog_service,
        }

    def reload(self) -> bool:
        """重新加载所有模型服务

        重新加载所有子服务的模型，可用于模型更新后热加载。
        采用重置状态后重新走懒加载流程的方式，简单可靠。
        加载过程中服务暂时不可用，加载完成后恢复。

        Returns:
            bool: 重新加载是否成功
        """
        self.logger.info("开始重新加载所有模型服务...")

        with self._load_lock:
            self._intent_service = None
            self._ner_service = None
            self._retrieval_service = None
            self._dialog_service = None
            self._is_loaded = False
            self._services_loading = False
            self._services_load_error = None

            try:
                self._ensure_services_loaded()
                success = self._is_loaded and self._services_load_error is None

                if success:
                    self.logger.info("所有模型服务重新加载成功！")
                else:
                    self.logger.warning("部分模型服务重新加载失败，服务将以降级模式运行")

                return success

            except Exception as e:
                self.logger.error(f"重新加载过程中发生异常: {str(e)}", exc_info=True)
                return False

    def preload(self, blocking: bool = False) -> None:
        """预加载所有模型服务

        可以在服务启动后后台调用此方法预加载模型，
        减少第一次用户请求时的等待时间。

        Args:
            blocking: 是否阻塞等待加载完成。
                      False（默认）：启动后台线程加载，立即返回
                      True：阻塞当前线程直到加载完成
        """
        if self._is_loaded:
            self.logger.info("模型已加载，无需预加载")
            return

        if blocking:
            self._ensure_services_loaded()
        else:
            def _preload_worker():
                try:
                    self.logger.info("后台预加载线程启动...")
                    self._ensure_services_loaded()
                    self.logger.info("后台预加载完成！")
                except Exception as e:
                    self.logger.error(f"后台预加载失败: {str(e)}", exc_info=True)

            thread = threading.Thread(target=_preload_worker, daemon=True)
            thread.start()
            self.logger.info("已启动后台预加载线程，首次请求如果模型未加载完仍会等待")

    @property
    def is_loaded(self) -> bool:
        """检查模型是否已加载完成

        Returns:
            bool: 模型是否已成功加载
        """
        return self._is_loaded

    def get_status(self) -> Dict[str, Any]:
        """获取服务加载状态信息

        Returns:
            状态字典，包含：
            - is_loaded: 是否已加载
            - is_loading: 是否正在加载中
            - load_error: 加载错误信息（如果有）
            - services: 各子服务的加载状态
            - load_time: 加载耗时（秒）
        """
        services_status = {}

        intent_loaded = self._intent_service is not None
        if intent_loaded and hasattr(self._intent_service, 'is_model_loaded'):
            intent_loaded = self._intent_service.is_model_loaded()
        services_status["intent"] = intent_loaded

        ner_loaded = self._ner_service is not None
        if ner_loaded and hasattr(self._ner_service, 'is_model_loaded'):
            ner_loaded = self._ner_service.is_model_loaded()
        services_status["ner"] = ner_loaded

        retrieval_loaded = self._retrieval_service is not None
        services_status["retrieval"] = retrieval_loaded

        dialog_loaded = self._dialog_service is not None
        services_status["dialog"] = dialog_loaded

        load_time = None
        if self._load_start_time and self._load_end_time:
            load_time = round(self._load_end_time - self._load_start_time, 2)

        return {
            "is_loaded": self._is_loaded,
            "is_loading": self._services_loading,
            "load_error": self._services_load_error,
            "services": services_status,
            "load_time_seconds": load_time,
        }
