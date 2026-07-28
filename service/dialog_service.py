"""对话状态管理服务模块

提供多轮对话的状态跟踪和管理功能，支持：
- 单例模式确保全局唯一服务实例
- 内存会话存储，惰性清理超时会话
- 对话历史记录（最近10轮）
- 槽位填充与继承机制
- 低置信度和无结果连续轮次计数
- 智能追问策略（必填槽位缺失时追问）
- 自动转人工策略
- 会话管理API（创建/获取/清除/列表）

对话状态(DialogState)数据结构：
{
    "session_id": str,                    # 会话唯一标识
    "history": [                          # 对话历史（最近10轮）
        {
            "user": str,                  # 用户输入
            "bot": str,                   # 机器人回复
            "timestamp": float,           # 时间戳
            "intent": str,                # 识别到的意图
            "entities": list              # 提取到的实体
        }
    ],
    "current_intent": str,                # 当前意图
    "slots": {                            # 槽位信息
        "order_id": str | None,           # 订单号
        "product": str | None,            # 商品
        "time": str | None,               # 时间
        "amount": str | None,             # 金额
        "issue": str | None               # 问题描述
    },
    "low_confidence_count": int,          # 连续低置信度轮次计数
    "no_result_count": int,               # 连续无检索结果轮次计数
    "turn_count": int,                    # 对话轮次计数
    "last_active_time": float,            # 最后活跃时间戳
    "need_human": bool                    # 是否已触发转人工
}

转人工触发条件：
1. 用户明确表达转人工意图（transfer_human）
2. 连续2轮及以上低置信度
3. 连续3轮及以上无检索结果

追问规则：
- logistics（物流查询）：需要order_id
- refund（售后退款）：需要order_id和issue
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from utils.config import get_config
from utils.logger import get_module_logger


@dataclass
class DialogState:
    """对话状态数据类

    存储单个会话的完整状态信息，包括对话历史、槽位、计数器等。

    Attributes:
        session_id: 会话唯一标识
        history: 对话历史列表，每轮包含user/bot/timestamp/intent/entities
        current_intent: 当前识别到的意图
        slots: 槽位字典，存储提取到的实体信息
        low_confidence_count: 连续低置信度轮次计数
        no_result_count: 连续无检索结果轮次计数
        turn_count: 总对话轮次
        last_active_time: 最后活跃时间戳（time.time()）
        need_human: 是否已触发转人工
    """

    session_id: str
    history: List[Dict[str, Any]] = field(default_factory=list)
    current_intent: str = ""
    slots: Dict[str, Optional[str]] = field(
        default_factory=lambda: {
            "order_id": None,
            "product": None,
            "time": None,
            "amount": None,
            "issue": None,
        }
    )
    low_confidence_count: int = 0
    no_result_count: int = 0
    turn_count: int = 0
    last_active_time: float = field(default_factory=time.time)
    need_human: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式

        Returns:
            包含所有状态字段的字典
        """
        return {
            "session_id": self.session_id,
            "history": self.history.copy(),
            "current_intent": self.current_intent,
            "slots": self.slots.copy(),
            "low_confidence_count": self.low_confidence_count,
            "no_result_count": self.no_result_count,
            "turn_count": self.turn_count,
            "last_active_time": self.last_active_time,
            "need_human": self.need_human,
        }

    def is_expired(self, timeout_seconds: int) -> bool:
        """检查会话是否已超时

        Args:
            timeout_seconds: 超时时间（秒）

        Returns:
            True表示已超时，False表示仍活跃
        """
        return (time.time() - self.last_active_time) > timeout_seconds


class DialogService:
    """对话状态管理服务类（单例模式）

    提供多轮对话的状态管理功能，包括会话创建、状态跟踪、
    槽位继承、追问策略、转人工判断等核心对话逻辑。

    使用线程安全的单例模式，采用惰性清理策略避免后台线程，
    每次访问会话时检查超时，创建会话时批量清理一部分过期会话。

    Examples:
        >>> # 获取服务实例
        >>> service = DialogService.get_instance()
        >>>
        >>> # 创建新会话
        >>> session_id = service.create_session()
        >>>
        >>> # 处理一轮对话
        >>> result = service.process_turn(
        ...     user_input="我的快递到哪了？",
        ...     intent_result={"intent": "logistics", "confidence": 0.95, "is_low_confidence": False},
        ...     entities=[],
        ...     retrieval_results=[{"answer": "您可以在订单详情页查看物流...", "score": 0.85}],
        ...     session_id=session_id
        ... )
        >>> print(result['answer'])
    """

    _instance: Optional[DialogService] = None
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

    REQUIRED_SLOTS: Dict[str, List[str]] = {
        "logistics": ["order_id"],
        "refund": ["order_id", "issue"],
    }

    FOLLOW_UP_TEMPLATES: Dict[str, str] = {
        "order_id": "请问您的订单号是多少？",
        "issue": "请问您遇到了什么问题呢？请详细描述一下。",
        "product": "请问您咨询的是哪款商品？",
        "time": "请问您想查询哪个时间段的信息？",
        "amount": "请问涉及的金额是多少？",
    }

    TRANSFER_HUMAN_MESSAGES: Dict[str, str] = {
        "explicit": "正在为您转接人工客服，请稍候...",
        "low_confidence": "抱歉我没太理解您的问题，请问需要转接人工客服吗？",
        "no_result": "这个问题我暂时无法解答，正在为您转接人工客服，请稍候...",
        "already_transferred": "正在为您转接人工客服，请稍候...",
    }

    LOW_CONFIDENCE_SUFFIX: str = "以上信息供您参考，如需更详细帮助请转人工"

    DEFAULT_ANSWER: str = "抱歉，我暂时无法回答您的问题，请您换一种方式描述，或者联系人工客服。"

    def __new__(cls, *args: Any, **kwargs: Any) -> DialogService:
        """创建单例实例（线程安全）

        使用双重检查锁定机制确保线程安全的单例创建。

        Returns:
            DialogService单例实例
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """初始化对话服务

        如果实例尚未初始化，则执行以下初始化操作：
        1. 加载配置和日志模块
        2. 初始化会话存储字典
        3. 读取超时时间、历史轮数限制、阈值等配置

        已初始化的实例再次调用__init__不会重复初始化。
        """
        if self._initialized:
            return

        self.logger = get_module_logger(__name__)
        self.config = get_config()

        self.sessions: Dict[str, DialogState] = {}

        self.timeout_seconds: int = self.config.get(
            "dialog.timeout_seconds",
            self.config.get("threshold.conversation_timeout", 1800)
        )
        self.max_history_turns: int = self.config.get(
            "dialog.max_history_turns", 10
        )
        self.low_confidence_threshold: int = self.config.get(
            "dialog.low_confidence_threshold", 2
        )
        self.no_result_threshold: int = self.config.get(
            "dialog.no_result_threshold", 3
        )
        self.retrieval_score_threshold: float = self.config.get(
            "dialog.retrieval_score_threshold", 0.3
        )
        self.low_answer_confidence_threshold: float = self.config.get(
            "dialog.low_answer_confidence_threshold", 0.5
        )
        self.cleanup_batch_size: int = self.config.get(
            "dialog.cleanup_batch_size", 10
        )

        DialogService._initialized = True
        self.logger.info(
            f"对话服务初始化完成，超时时间={self.timeout_seconds}秒，"
            f"最大历史轮数={self.max_history_turns}，"
            f"低置信度阈值={self.low_confidence_threshold}轮，"
            f"无结果阈值={self.no_result_threshold}轮"
        )

    @classmethod
    def get_instance(cls) -> DialogService:
        """获取对话服务单例实例

        这是获取服务实例的推荐方式，自动创建并初始化服务。

        Returns:
            DialogService单例实例
        """
        return cls()

    def _generate_session_id(self) -> str:
        """生成新的会话ID

        使用UUID4生成唯一的会话标识符。

        Returns:
            唯一的会话ID字符串
        """
        return str(uuid.uuid4())

    def create_session(self) -> str:
        """创建新会话

        创建一个新的对话会话，返回唯一的session_id。
        创建时会触发惰性清理，清理一部分过期会话。

        Returns:
            新创建的会话ID

        Examples:
            >>> service = DialogService.get_instance()
            >>> session_id = service.create_session()
            >>> len(session_id) > 0
            True
        """
        self._clean_expired_sessions()

        session_id = self._generate_session_id()
        self.sessions[session_id] = DialogState(session_id=session_id)

        self.logger.info(f"创建新会话: {session_id}，当前活跃会话数: {len(self.sessions)}")
        return session_id

    def get_session(self, session_id: str) -> Optional[DialogState]:
        """获取会话状态

        根据session_id获取会话状态，如果会话不存在或已超时则返回None。
        超时的会话会被自动删除（惰性清理）。

        Args:
            session_id: 会话ID

        Returns:
            DialogState对象如果会话存在且未超时，否则返回None

        Examples:
            >>> service = DialogService.get_instance()
            >>> sid = service.create_session()
            >>> state = service.get_session(sid)
            >>> state is not None
            True
        """
        if not session_id or session_id not in self.sessions:
            return None

        state = self.sessions[session_id]

        if state.is_expired(self.timeout_seconds):
            self.logger.info(f"会话已超时，自动清理: {session_id}")
            del self.sessions[session_id]
            return None

        return state

    def _merge_slots(
        self,
        old_slots: Dict[str, Optional[str]],
        new_entities: List[Dict[str, Any]]
    ) -> Dict[str, Optional[str]]:
        """合并槽位（槽位继承逻辑）

        新提取到的实体不为None时覆盖旧值，否则保留旧值。
        实现多轮对话中的槽位继承机制。

        Args:
            old_slots: 上一轮的槽位字典
            new_entities: 本轮新提取到的实体列表，每个实体包含entity和value字段

        Returns:
            合并后的槽位字典

        Examples:
            >>> service = DialogService.get_instance()
            >>> old = {"order_id": "123", "issue": None}
            >>> new = [{"entity": "issue", "value": "商品破损"}]
            >>> merged = service._merge_slots(old, new)
            >>> merged["order_id"]
            '123'
            >>> merged["issue"]
            '商品破损'
        """
        merged = old_slots.copy()

        entity_type_map = {
            "ORDER_ID": "order_id",
            "PRODUCT": "product",
            "TIME": "time",
            "AMOUNT": "amount",
        }

        for entity in new_entities:
            entity_type = entity.get("entity", entity.get("type", ""))
            entity_value = entity.get("value", "")

            if not entity_value:
                continue

            slot_key = entity_type_map.get(entity_type.upper(), entity_type.lower())

            if slot_key in merged and entity_value is not None:
                if merged[slot_key] != entity_value:
                    self.logger.debug(f"槽位更新: {slot_key} = {entity_value} (旧值: {merged[slot_key]})")
                merged[slot_key] = entity_value

        if any(entity.get("entity", "").upper() in ["B-ISSUE", "I-ISSUE"] or
               "issue" in entity.get("entity", "").lower() for entity in new_entities):
            issue_text_parts = []
            for entity in new_entities:
                if "issue" in entity.get("entity", "").lower():
                    issue_text_parts.append(entity.get("value", ""))
            if issue_text_parts:
                merged["issue"] = "".join(issue_text_parts)

        return merged

    def _check_missing_slots(
        self,
        intent: str,
        slots: Dict[str, Optional[str]]
    ) -> Optional[str]:
        """检查是否缺少必填槽位

        根据意图对应的必填槽位规则，检查是否有缺失的槽位。
        如果有缺失，返回对应的追问话术；如果都已填写，返回None。

        Args:
            intent: 当前意图
            slots: 当前槽位字典

        Returns:
            追问话术字符串如果缺少必填槽位，否则返回None
        """
        required_slots = self.REQUIRED_SLOTS.get(intent, [])

        for slot_name in required_slots:
            if slots.get(slot_name) is None or not str(slots.get(slot_name, "")).strip():
                follow_up_msg = self.FOLLOW_UP_TEMPLATES.get(
                    slot_name,
                    f"请提供{slot_name}信息。"
                )
                self.logger.debug(f"意图{intent}缺少必填槽位{slot_name}，返回追问")
                return follow_up_msg

        return None

    def _update_counters(
        self,
        state: DialogState,
        intent_result: Dict[str, Any],
        retrieval_results: List[Dict[str, Any]]
    ) -> None:
        """更新连续轮次计数器

        更新低置信度计数和无结果计数：
        - 如果当前轮低置信度，计数+1；否则重置为0
        - 如果当前轮无有效检索结果，计数+1；否则重置为0

        Args:
            state: 当前对话状态
            intent_result: 意图识别结果
            retrieval_results: 检索结果列表
        """
        is_low_confidence = intent_result.get("is_low_confidence", False)
        if is_low_confidence:
            state.low_confidence_count += 1
            self.logger.debug(f"低置信度计数+1，当前: {state.low_confidence_count}")
        else:
            state.low_confidence_count = 0

        has_result = False
        if retrieval_results and len(retrieval_results) > 0:
            top_score = retrieval_results[0].get("score", 0.0)
            if top_score >= self.retrieval_score_threshold:
                has_result = True

        if not has_result:
            state.no_result_count += 1
            self.logger.debug(f"无结果计数+1，当前: {state.no_result_count}")
        else:
            state.no_result_count = 0

    def _check_human_transfer(
        self,
        state: DialogState,
        intent: str
    ) -> Optional[str]:
        """检查是否需要转人工

        根据以下条件判断是否需要转接人工客服：
        1. 用户明确表达转人工意图（transfer_human）
        2. 连续低置信度轮次 >= 阈值（默认2轮）
        3. 连续无结果轮次 >= 阈值（默认3轮）

        Args:
            state: 当前对话状态
            intent: 当前意图

        Returns:
            转人工话术字符串如果需要转人工，否则返回None
        """
        if intent == "transfer_human":
            state.need_human = True
            self.logger.info(f"会话{state.session_id}触发转人工：用户明确要求")
            return self.TRANSFER_HUMAN_MESSAGES["explicit"]

        if state.low_confidence_count >= self.low_confidence_threshold:
            state.need_human = True
            self.logger.info(
                f"会话{state.session_id}触发转人工：连续低置信度"
                f"{state.low_confidence_count}轮"
            )
            return self.TRANSFER_HUMAN_MESSAGES["low_confidence"]

        if state.no_result_count >= self.no_result_threshold:
            state.need_human = True
            self.logger.info(
                f"会话{state.session_id}触发转人工：连续无结果"
                f"{state.no_result_count}轮"
            )
            return self.TRANSFER_HUMAN_MESSAGES["no_result"]

        return None

    def _select_answer(
        self,
        retrieval_results: List[Dict[str, Any]],
        intent_result: Dict[str, Any]
    ) -> str:
        """选择最终答案

        根据检索结果选择答案：
        1. 正常情况取Top1的answer
        2. 如果Top1置信度低于阈值（默认0.5），追加提示语
        3. 如果没有检索结果，返回默认兜底回复

        Args:
            retrieval_results: 检索结果列表
            intent_result: 意图识别结果

        Returns:
            最终答案字符串
        """
        if not retrieval_results or len(retrieval_results) == 0:
            return self.DEFAULT_ANSWER

        top_result = retrieval_results[0]
        answer = top_result.get("answer", self.DEFAULT_ANSWER)
        score = top_result.get("score", 0.0)

        if score < self.low_answer_confidence_threshold:
            answer = f"{answer}\n\n{self.LOW_CONFIDENCE_SUFFIX}"
            self.logger.debug(f"答案置信度{score:.4f}较低，追加人工提示")

        return answer

    def _add_to_history(
        self,
        state: DialogState,
        user_input: str,
        bot_response: str,
        intent: str,
        entities: List[Dict[str, Any]]
    ) -> None:
        """添加本轮对话到历史记录

        将本轮用户输入和机器人回复添加到对话历史，
        只保留最近的max_history_turns轮（默认10轮）。

        Args:
            state: 当前对话状态
            user_input: 用户输入文本
            bot_response: 机器人回复文本
            intent: 识别到的意图
            entities: 提取到的实体列表
        """
        history_item = {
            "user": user_input,
            "bot": bot_response,
            "timestamp": time.time(),
            "intent": intent,
            "entities": entities.copy() if entities else [],
        }

        state.history.append(history_item)

        if len(state.history) > self.max_history_turns:
            state.history = state.history[-self.max_history_turns:]
            self.logger.debug(f"历史记录超过{self.max_history_turns}轮，截断旧记录")

    def process_turn(
        self,
        user_input: str,
        intent_result: Dict[str, Any],
        entities: List[Dict[str, Any]],
        retrieval_results: List[Dict[str, Any]],
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """处理一轮对话（核心方法）

        处理用户的一轮输入，执行完整的对话状态管理流程：
        1. 获取或创建会话
        2. 检查是否已转人工
        3. 更新活跃时间和轮次计数
        4. 继承并更新槽位
        5. 更新意图和计数器
        6. 检查是否需要追问（必填槽位）
        7. 检查是否需要转人工
        8. 选择答案
        9. 记录对话历史
        10. 返回处理结果

        Args:
            user_input: 用户输入文本
            intent_result: 意图识别结果，包含intent/confidence/is_low_confidence等字段
            entities: 提取到的实体列表
            retrieval_results: 检索结果列表，每个结果包含answer/score等字段
            session_id: 会话ID，为空或不存在时创建新会话

        Returns:
            处理结果字典，包含：
            - answer: 机器人回复文本
            - session_id: 会话ID
            - intent: 意图标识
            - intent_name: 意图中文名称
            - confidence: 意图置信度
            - entities: 提取到的实体列表
            - slots: 当前槽位状态
            - need_human: 是否需要转人工
            - retrieval_results: 检索结果列表
            - is_follow_up: 是否是追问

        Examples:
            >>> service = DialogService.get_instance()
            >>> result = service.process_turn(
            ...     user_input="你好",
            ...     intent_result={"intent": "chat", "confidence": 0.9, "is_low_confidence": False},
            ...     entities=[],
            ...     retrieval_results=[{"answer": "您好！", "score": 0.9}]
            ... )
            >>> result['session_id'] is not None
            True
        """
        if not session_id or session_id not in self.sessions:
            session_id = self.create_session()

        state = self.get_session(session_id)
        if state is None:
            session_id = self.create_session()
            state = self.sessions[session_id]

        intent = intent_result.get("intent", "chat")
        confidence = intent_result.get("confidence", 0.0)
        intent_name = self.INTENT_NAME_MAP.get(intent, intent)

        if state.need_human:
            self.logger.debug(f"会话{session_id}已转人工，直接返回转接话术")
            return {
                "answer": self.TRANSFER_HUMAN_MESSAGES["already_transferred"],
                "session_id": session_id,
                "intent": intent,
                "intent_name": intent_name,
                "confidence": confidence,
                "entities": entities,
                "slots": state.slots.copy(),
                "need_human": True,
                "retrieval_results": retrieval_results,
                "is_follow_up": False,
            }

        state.last_active_time = time.time()
        state.turn_count += 1

        state.slots = self._merge_slots(state.slots, entities)
        state.current_intent = intent

        self._update_counters(state, intent_result, retrieval_results)

        answer: str
        is_follow_up: bool = False

        follow_up_msg = self._check_missing_slots(intent, state.slots)
        if follow_up_msg:
            answer = follow_up_msg
            is_follow_up = True
            self.logger.info(f"会话{session_id}触发追问: {follow_up_msg}")
        else:
            human_msg = self._check_human_transfer(state, intent)
            if human_msg:
                answer = human_msg
            else:
                answer = self._select_answer(retrieval_results, intent_result)

        self._add_to_history(state, user_input, answer, intent, entities)

        self.logger.info(
            f"会话{session_id}第{state.turn_count}轮处理完成，"
            f"意图={intent_name}({intent})，置信度={confidence:.4f}，"
            f"低置信度计数={state.low_confidence_count}，"
            f"无结果计数={state.no_result_count}，"
            f"转人工={state.need_human}，追问={is_follow_up}"
        )

        return {
            "answer": answer,
            "session_id": session_id,
            "intent": intent,
            "intent_name": intent_name,
            "confidence": confidence,
            "entities": entities,
            "slots": state.slots.copy(),
            "need_human": state.need_human,
            "retrieval_results": retrieval_results,
            "is_follow_up": is_follow_up,
        }

    def get_history(self, session_id: str) -> List[Dict[str, Any]]:
        """获取对话历史

        获取指定会话的对话历史记录。

        Args:
            session_id: 会话ID

        Returns:
            对话历史列表，如果会话不存在返回空列表

        Examples:
            >>> service = DialogService.get_instance()
            >>> sid = service.create_session()
            >>> history = service.get_history(sid)
            >>> isinstance(history, list)
            True
        """
        state = self.get_session(session_id)
        if state is None:
            return []
        return state.history.copy()

    def clear_session(self, session_id: str) -> bool:
        """清除指定会话

        删除指定的会话及其所有状态数据。

        Args:
            session_id: 要清除的会话ID

        Returns:
            清除是否成功（会话存在且被删除返回True，不存在返回False）

        Examples:
            >>> service = DialogService.get_instance()
            >>> sid = service.create_session()
            >>> service.clear_session(sid)
            True
        """
        if session_id in self.sessions:
            del self.sessions[session_id]
            self.logger.info(f"清除会话: {session_id}，剩余活跃会话: {len(self.sessions)}")
            return True
        self.logger.warning(f"清除会话失败，ID不存在: {session_id}")
        return False

    def get_all_sessions(self) -> List[Dict[str, Any]]:
        """获取所有活跃会话列表

        返回所有未超时的活跃会话信息，用于管理后台展示。
        调用时会先清理过期会话。

        Returns:
            活跃会话信息列表，每个会话包含session_id/turn_count/last_active_time/current_intent等信息

        Examples:
            >>> service = DialogService.get_instance()
            >>> sessions = service.get_all_sessions()
            >>> isinstance(sessions, list)
            True
        """
        self._clean_expired_sessions()

        session_list = []
        for session_id, state in self.sessions.items():
            session_list.append({
                "session_id": session_id,
                "turn_count": state.turn_count,
                "last_active_time": state.last_active_time,
                "current_intent": state.current_intent,
                "intent_name": self.INTENT_NAME_MAP.get(state.current_intent, state.current_intent),
                "need_human": state.need_human,
                "slots": state.slots.copy(),
                "history_count": len(state.history),
            })

        session_list.sort(key=lambda x: x["last_active_time"], reverse=True)
        return session_list

    def _clean_expired_sessions(self) -> int:
        """清理所有超时会话（惰性调用）

        遍历会话字典，删除已超时的会话。
        为避免单次清理过多影响性能，每次最多清理cleanup_batch_size个。
        此方法为惰性调用，在创建会话和获取会话列表时触发。

        Returns:
            清理掉的会话数量
        """
        expired_ids = []
        current_time = time.time()

        for session_id, state in self.sessions.items():
            if (current_time - state.last_active_time) > self.timeout_seconds:
                expired_ids.append(session_id)
                if len(expired_ids) >= self.cleanup_batch_size:
                    break

        for session_id in expired_ids:
            del self.sessions[session_id]

        if expired_ids:
            self.logger.info(
                f"惰性清理{len(expired_ids)}个超时会话，"
                f"剩余活跃会话: {len(self.sessions)}"
            )

        return len(expired_ids)

    def get_session_count(self) -> int:
        """获取当前活跃会话数量

        Returns:
            活跃会话数量

        Examples:
            >>> service = DialogService.get_instance()
            >>> count = service.get_session_count()
            >>> count >= 0
            True
        """
        return len(self.sessions)

    def get_intent_name(self, intent: str) -> str:
        """获取意图的中文名称

        Args:
            intent: 意图标识字符串

        Returns:
            意图的中文名称

        Examples:
            >>> service = DialogService.get_instance()
            >>> service.get_intent_name("refund")
            '售后退款'
        """
        return self.INTENT_NAME_MAP.get(intent, intent)
