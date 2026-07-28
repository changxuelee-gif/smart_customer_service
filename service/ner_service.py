"""命名实体识别服务模块

提供实体识别的业务服务层，封装模型加载、推理逻辑和实体聚合。
主要功能：
- 单例模式确保全局唯一服务实例
- 支持三种模式：
  1. 加载训练好的BERT-CRF NER模型（最佳效果）
  2. 加载bert-base-chinese零样本预测（演示模式）
  3. 正则+规则提取fallback（零样本演示模式，无需下载模型）
- 正确处理BERT WordPiece分词后的token到原文字符的offset映射
- BIO标签序列聚合为实体span
- 友好的模型加载失败处理，返回规则提取的实体而非空列表

实体类型说明（共5类）：
- order_id: 订单号（如：1234567890、DD20240115001）
- product: 产品名（如：iPhone 15 Pro、无线蓝牙耳机）
- time: 时间（如：昨天下午三点、2024年1月15日、三天前）
- amount: 金额（如：99元、199.00、五百块）
- issue: 问题类型（如：无法开机、物流延迟、申请退款）
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from utils.config import get_config
from utils.device import auto_select_device
from utils.logger import get_module_logger


ENTITY_TYPE_NAMES: Dict[str, str] = {
    "order_id": "订单号",
    "product": "产品名",
    "time": "时间",
    "amount": "金额",
    "issue": "问题类型",
}


class NERService:
    """命名实体识别服务类（单例模式）

    提供实体识别的高层服务接口，负责模型生命周期管理和实体span聚合。
    使用线程安全的单例模式，确保全局只有一个模型实例，避免重复加载占用内存。

    支持三种运行模式：
    - trained: 加载了训练好的模型，效果最佳
    - zeroshot: 使用bert-base-chinese零样本预测，效果一般
    - rule: 正则+规则提取，演示模式，无需下载任何模型
    """

    _instance: Optional[NERService] = None
    _lock: threading.Lock = threading.Lock()
    _initialized: bool = False

    def __new__(cls, *args: Any, **kwargs: Any) -> NERService:
        """创建单例实例（线程安全）"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """初始化NER服务"""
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

        self.base_model_path: str = self.config.get(
            "model.base_model_path", "bert-base-chinese"
        )
        self.ner_model_path: str = self.config.get(
            "model.ner_model_path", "saved_models/ner_model"
        )
        self.max_seq_length: int = self.config.get(
            "model.max_seq_length", 128
        )
        self.batch_size: int = self.config.get(
            "model.batch_size", 32
        )

        self._init_rule_patterns()
        self._load_model()
        NERService._initialized = True

    def _init_rule_patterns(self) -> None:
        """演示模式规则匹配，训练BERT后可替换

        初始化正则规则模式和词典：
        - order_id: 8位以上连续数字、或DD开头+数字的订单号格式
        - time: 中文时间表达、日期格式
        - amount: 金额表达（数字+元/块、中文数字+元/块）
        - product: 常见商品名词典
        - issue: 常见问题词典
        """
        self.order_id_patterns = [
            re.compile(r"(?:订单号?|单号)?\s*([A-Z]{2,}\d{8,})", re.IGNORECASE),
            re.compile(r"(?:订单号?|单号)?\s*(\d{10,})"),
            re.compile(r"(?:订单号?|单号)?\s*([A-Za-z0-9]{12,})"),
        ]

        self.time_patterns = [
            re.compile(r"(今天|明天|后天|大后天|前天|昨天)"),
            re.compile(r"(\d{1,2}\s*[月/.-]\s*\d{1,2}\s*[日号]?)"),
            re.compile(r"(\d{4}\s*[年/.-]\s*\d{1,2}\s*[月/.-]\s*\d{1,2}\s*[日号]?)"),
            re.compile(r"(\d{1,2}\s*点(?:\d{1,2}\s*分)?(?:\s*[上下]午)?)"),
            re.compile(r"(\d+\s*[天周小时分钟秒](?:前后|左右|之内)?(?:后)?)"),
            re.compile(r"(上午|下午|中午|早上|晚上|凌晨|傍晚)"),
            re.compile(r"(周[一二三四五六日天]|星期[一二三四五六日天])"),
        ]

        self.amount_patterns = [
            re.compile(r"(\d+(?:\.\d+)?)\s*[元块]"),
            re.compile(r"([一二三四五六七八九十百千万零两]+)\s*[元块]"),
            re.compile(r"￥\s*(\d+(?:\.\d+)?)"),
            re.compile(r"(\d+(?:\.\d+)?)\s*RMB", re.IGNORECASE),
        ]

        self.product_dict = [
            "手机", "电脑", "笔记本", "平板", "耳机", "蓝牙", "无线耳机",
            "充电器", "数据线", "充电宝", "手机壳", "钢化膜",
            "衣服", "鞋子", "裤子", "裙子", "外套", "T恤", "衬衫",
            "帽子", "围巾", "袜子", "内衣", "内裤",
            "包", "背包", "手提包", "钱包", "行李箱",
            "手表", "手环", "眼镜", "太阳镜",
            "化妆品", "护肤品", "面膜", "口红", "粉底",
            "零食", "饮料", "水果", "牛奶", "咖啡", "茶叶",
            "书籍", "文具", "笔记本电脑", "键盘", "鼠标", "显示器",
            "空调", "冰箱", "洗衣机", "电视", "热水器",
            "相机", "摄像机", "无人机", "游戏机",
        ]

        self.issue_dict = [
            "质量问题", "坏了", "发错", "损坏", "破损", "尺寸不对", "不想要",
            "开不了机", "无法开机", "死机", "卡顿", "闪退", "没反应",
            "物流慢", "快递慢", "没收到", "丢件", "漏发", "少发",
            "错发", "色差", "褪色", "起球", "脱线", "开裂",
            "不亮", "没声音", "声音小", "杂音", "噪音",
            "不制冷", "不制热", "漏水", "漏电", "充不上电",
            "退款", "退货", "换货", "维修", "售后",
            "假货", "山寨", "盗版", "质量差", "不好用",
        ]

    @classmethod
    def get_instance(cls) -> NERService:
        """获取NER服务单例实例"""
        return cls()

    def _load_model(self) -> None:
        """加载模型和Tokenizer

        加载流程（逐级降级）：
        1. 自动选择计算设备
        2. 尝试从saved_models加载已训练模型 → mode=trained
        3. 如果已训练模型不存在，尝试加载bert-base-chinese预训练模型 → mode=zeroshot
        4. 如果bert-base-chinese也加载失败，使用正则+规则提取 → mode=rule（演示模式）
        """
        self.model_loaded = False
        self.mode = "rule"

        try:
            self.logger.info("开始加载命名实体识别模型...")

            device_type = self.config.get("device.type", "auto")
            self.device = auto_select_device(device_type) if device_type != "cpu" else None

            model_path = Path(self.ner_model_path)
            config_path = model_path / "config.json"
            weights_path = model_path / "pytorch_model.bin"

            if config_path.exists() and weights_path.exists():
                self.logger.info("=" * 60)
                self.logger.info("✅ 检测到训练好的NER模型，正在加载...")
                self.logger.info(f"   模型路径: {model_path}")
                self.logger.info("=" * 60)
                try:
                    import torch
                    from transformers import AutoTokenizer
                    from models.bert_ner import BERTNER
                    self.model, model_config = BERTNER.load(
                        model_path, device=self.device
                    )
                    self.base_model_path = model_config.model_name
                    try:
                        self.tokenizer = AutoTokenizer.from_pretrained(
                            self.base_model_path, use_fast=True,
                        )
                    except Exception:
                        from transformers import BertTokenizer
                        self.tokenizer = BertTokenizer.from_pretrained(self.base_model_path)
                    self.model_loaded = True
                    self.mode = "trained"
                    self.logger.info("✅ 训练好的NER模型加载完成！")
                except Exception as e:
                    self.logger.warning(f"加载训练模型失败: {e}")
                    self.logger.warning("尝试加载基础预训练模型...")

            if not self.model_loaded:
                self.logger.info("=" * 60)
                self.logger.info("⚠️  未找到训练好的NER模型")
                self.logger.info("   尝试加载bert-base-chinese预训练模型...")
                self.logger.info("=" * 60)
                try:
                    import torch
                    from transformers import AutoTokenizer, BertTokenizer
                    from models.bert_ner import BERTNER, NERConfig
                    model_config = NERConfig(
                        model_name=self.base_model_path,
                        max_seq_length=self.max_seq_length,
                    )
                    self.model = BERTNER(model_config)
                    if self.device is not None:
                        self.model = self.model.to(self.device)
                    self.model.eval()
                    try:
                        self.tokenizer = AutoTokenizer.from_pretrained(
                            self.base_model_path, use_fast=True,
                        )
                    except Exception:
                        self.tokenizer = BertTokenizer.from_pretrained(self.base_model_path)
                    self.model_loaded = True
                    self.mode = "zeroshot"
                    self.logger.warning("=" * 60)
                    self.logger.warning("⚠️  当前为零样本演示模式（使用基础BERT，未微调）")
                    self.logger.warning("   实体识别准确率可能较低，建议运行训练脚本:")
                    self.logger.warning("   python tools/train_ner.py")
                    self.logger.warning("=" * 60)
                except Exception as e:
                    self.logger.warning(f"加载bert-base-chinese失败: {e}")
                    self.logger.warning("网络问题或模型未下载，将使用正则规则提取模式")

        except Exception as e:
            self.logger.warning(f"模型加载过程出错: {str(e)}")

        if not self.model_loaded:
            self.logger.info("=" * 60)
            self.logger.info("🎯 启用【正则规则提取】演示模式")
            self.logger.info("   - 无需下载任何模型，开箱即用")
            self.logger.info("   - 基于正则表达式和词典提取实体")
            self.logger.info("   - 支持提取：订单号/时间/金额/商品/问题类型")
            self.logger.info("   - 提示：训练BERT NER模型后可获得更准确的识别效果")
            self.logger.info("=" * 60)
            self.mode = "rule"
            self.model = None
            self.tokenizer = None

        self.logger.info(f"NER服务初始化完成，模式={self.mode}")
        self.logger.info(f"支持的实体类型: {list(ENTITY_TYPE_NAMES.keys())}")

    def _rule_extract(self, text: str) -> List[Dict[str, Any]]:
        """演示模式规则匹配，训练BERT后可替换

        使用正则表达式和词典提取实体：
        1. 按顺序匹配各类实体的正则模式
        2. 使用词典匹配商品名和问题类型
        3. 避免实体重叠
        4. 返回统一格式的实体列表

        Args:
            text: 输入文本

        Returns:
            实体列表，格式与模型预测一致
        """
        entities: List[Dict[str, Any]] = []
        occupied_spans: List[Tuple[int, int]] = []

        def _is_occupied(start: int, end: int) -> bool:
            for s, e in occupied_spans:
                if not (end <= s or start >= e):
                    return True
            return False

        def _add_entity(entity_type: str, start: int, end: int, entity_text: str) -> None:
            if start >= end or _is_occupied(start, end):
                return
            entity = {
                "text": entity_text,
                "type": entity_type,
                "start": start,
                "end": end,
                "type_name": ENTITY_TYPE_NAMES.get(entity_type, entity_type),
            }
            entities.append(entity)
            occupied_spans.append((start, end))

        for pattern in self.order_id_patterns:
            for match in pattern.finditer(text):
                entity_text = match.group(1)
                start = match.start(1)
                end = match.end(1)
                _add_entity("order_id", start, end, entity_text)

        for pattern in self.time_patterns:
            for match in pattern.finditer(text):
                entity_text = match.group(1)
                start = match.start(1)
                end = match.end(1)
                _add_entity("time", start, end, entity_text)

        for pattern in self.amount_patterns:
            for match in pattern.finditer(text):
                full_match = match.group(0)
                entity_text = match.group(1) + full_match[-1] if full_match[-1] in "元块" else match.group(1)
                start = match.start()
                end = match.end()
                if full_match[-1] in "元块RMB" or "￥" in full_match:
                    _add_entity("amount", start, end, entity_text)

        for product in sorted(self.product_dict, key=len, reverse=True):
            start = 0
            while True:
                idx = text.find(product, start)
                if idx == -1:
                    break
                _add_entity("product", idx, idx + len(product), product)
                start = idx + len(product)

        for issue in sorted(self.issue_dict, key=len, reverse=True):
            start = 0
            while True:
                idx = text.find(issue, start)
                if idx == -1:
                    break
                _add_entity("issue", idx, idx + len(issue), issue)
                start = idx + len(issue)

        entities.sort(key=lambda x: x["start"])
        return entities

    def reload_model(self) -> bool:
        """重新加载模型"""
        self.logger.info("重新加载命名实体识别模型...")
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

    def _tokenize_and_get_offsets(
        self,
        texts: List[str],
    ) -> Dict[str, Any]:
        """对文本进行分词，并获取offset_mapping"""
        is_fast = getattr(self.tokenizer, "is_fast", False)

        if is_fast:
            import torch
            encodings = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
                return_offsets_mapping=True,
                return_special_tokens_mask=True,
            )
            return encodings
        else:
            return self._tokenize_with_manual_offsets(texts)

    def _tokenize_with_manual_offsets(
        self,
        texts: List[str],
    ) -> Dict[str, Any]:
        """使用基础Tokenizer分词并手动计算offset_mapping"""
        import torch

        all_input_ids = []
        all_attention_mask = []
        all_offset_mapping = []
        all_special_tokens_mask = []

        max_len = 0
        batch_data = []

        cls_token_id = self.tokenizer.cls_token_id
        sep_token_id = self.tokenizer.sep_token_id
        pad_token_id = self.tokenizer.pad_token_id

        for text in texts:
            tokens = self.tokenizer.tokenize(text)

            if len(tokens) > self.max_seq_length - 2:
                tokens = tokens[:self.max_seq_length - 2]

            token_ids = self.tokenizer.convert_tokens_to_ids(tokens)

            input_ids = [cls_token_id] + token_ids + [sep_token_id]
            attention_mask = [1] * len(input_ids)

            offset_mapping = [(0, 0)]
            special_tokens_mask = [1]

            current_pos = 0
            for token in tokens:
                clean_token = token.replace("##", "")
                pos = text.find(clean_token, current_pos)
                if pos == -1:
                    offset_mapping.append((0, 0))
                    special_tokens_mask.append(1)
                else:
                    offset_mapping.append((pos, pos + len(clean_token)))
                    special_tokens_mask.append(0)
                    current_pos = pos + len(clean_token)

            offset_mapping.append((0, 0))
            special_tokens_mask.append(1)

            batch_data.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "offset_mapping": offset_mapping,
                "special_tokens_mask": special_tokens_mask,
            })
            max_len = max(max_len, len(input_ids))

        for data in batch_data:
            pad_len = max_len - len(data["input_ids"])
            data["input_ids"] = data["input_ids"] + [pad_token_id] * pad_len
            data["attention_mask"] = data["attention_mask"] + [0] * pad_len
            data["offset_mapping"] = data["offset_mapping"] + [(0, 0)] * pad_len
            data["special_tokens_mask"] = data["special_tokens_mask"] + [1] * pad_len

            all_input_ids.append(data["input_ids"])
            all_attention_mask.append(data["attention_mask"])
            all_offset_mapping.append(data["offset_mapping"])
            all_special_tokens_mask.append(data["special_tokens_mask"])

        return {
            "input_ids": torch.tensor(all_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(all_attention_mask, dtype=torch.long),
            "offset_mapping": all_offset_mapping,
            "special_tokens_mask": all_special_tokens_mask,
        }

    def _extract_valid_token_info(
        self,
        pred_tag_ids: List[int],
        offset_mapping: List[Tuple[int, int]],
        special_tokens_mask: Optional[List[int]] = None,
    ) -> List[Tuple[int, int, int]]:
        """从预测结果和offset_mapping中提取有效token的标签和字符位置"""
        valid_tokens: List[Tuple[int, int, int]] = []

        for idx, (tag_id, offset) in enumerate(zip(pred_tag_ids, offset_mapping)):
            start_char, end_char = offset

            if start_char == 0 and end_char == 0:
                if special_tokens_mask is not None and idx < len(special_tokens_mask):
                    if special_tokens_mask[idx] == 1:
                        continue
                else:
                    continue

            if start_char < 0 or end_char < 0:
                continue

            if start_char >= end_char:
                continue

            valid_tokens.append((tag_id, start_char, end_char))

        return valid_tokens

    def _aggregate_entities(
        self,
        text: str,
        token_info_list: List[Tuple[int, int, int]],
    ) -> List[Dict[str, Any]]:
        """将BIO标签序列聚合为实体span列表"""
        entities: List[Dict[str, Any]] = []
        current_entity: Optional[Dict[str, Any]] = None

        id2label: Dict[int, str] = {0: "O"}
        label_list = self.get_bio_labels()
        for i, label in enumerate(label_list):
            id2label[i] = label

        for tag_id, start_char, end_char in token_info_list:
            tag_name = id2label.get(tag_id, "O")

            if tag_name == "O":
                if current_entity is not None:
                    self._finalize_current_entity(current_entity, entities, text)
                    current_entity = None
                continue

            if tag_name.startswith("B-"):
                new_entity_type = tag_name[2:]

                if current_entity is not None:
                    self._finalize_current_entity(current_entity, entities, text)

                current_entity = {
                    "type": new_entity_type,
                    "start": start_char,
                    "end": end_char,
                }

            elif tag_name.startswith("I-"):
                new_entity_type = tag_name[2:]

                if current_entity is not None and current_entity["type"] == new_entity_type:
                    current_entity["end"] = max(current_entity["end"], end_char)
                else:
                    if current_entity is not None:
                        self._finalize_current_entity(current_entity, entities, text)

                    current_entity = {
                        "type": new_entity_type,
                        "start": start_char,
                        "end": end_char,
                    }

        if current_entity is not None:
            self._finalize_current_entity(current_entity, entities, text)

        return entities

    def _finalize_current_entity(
        self,
        entity: Dict[str, Any],
        entities: List[Dict[str, Any]],
        text: str,
    ) -> None:
        """完成并添加一个实体到结果列表"""
        start = entity["start"]
        end = entity["end"]
        entity_type = entity["type"]

        start = max(0, start)
        end = min(len(text), end)

        if start >= end:
            return

        entity_text = text[start:end]

        if not entity_text.strip():
            return

        complete_entity = {
            "text": entity_text,
            "type": entity_type,
            "start": start,
            "end": end,
            "type_name": ENTITY_TYPE_NAMES.get(entity_type, entity_type),
        }

        entities.append(complete_entity)

    def predict(
        self,
        texts: Union[str, List[str]],
    ) -> Union[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
        """预测文本中的命名实体

        根据当前运行模式选择预测方式：
        - trained/zeroshot: 使用BERT模型预测
        - rule: 使用正则规则提取
        """
        single_input = isinstance(texts, str)
        if single_input:
            texts = [texts]

        use_model = (
            self.mode in ["trained", "zeroshot"]
            and self.model_loaded
            and self.model is not None
            and self.tokenizer is not None
            and self._model_inference_failures < self._max_inference_failures
        )

        if not use_model:
            if self._model_inference_failures >= self._max_inference_failures and self.mode != "rule":
                self.logger.warning("=" * 60)
                self.logger.warning("🎯 NER模型推理连续失败，自动切换到【正则规则提取】演示模式")
                self.logger.warning("   提示：训练BERT-CRF模型后可获得更准确的实体识别")
                self.logger.warning("=" * 60)
                self.mode = "rule"
            all_results = [self._rule_extract(text) for text in texts]
            if single_input:
                return all_results[0]
            return all_results

        try:
            import torch
            all_results: List[List[Dict[str, Any]]] = []

            for batch_start in range(0, len(texts), self.batch_size):
                batch_texts = texts[batch_start:batch_start + self.batch_size]

                encodings = self._tokenize_and_get_offsets(batch_texts)

                input_ids = encodings["input_ids"].to(self.device)
                attention_mask = encodings["attention_mask"].to(self.device)
                token_type_ids = encodings.get("token_type_ids", None)
                if token_type_ids is not None:
                    token_type_ids = token_type_ids.to(self.device)

                pred_tags_batch = self.model.predict(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )

                offset_mapping_batch = encodings["offset_mapping"]
                special_tokens_mask_batch = encodings.get("special_tokens_mask", None)

                for batch_idx, (text, pred_tag_ids) in enumerate(zip(batch_texts, pred_tags_batch)):
                    seq_offset_mapping = offset_mapping_batch[batch_idx]
                    seq_special_mask = None
                    if special_tokens_mask_batch is not None:
                        seq_special_mask = special_tokens_mask_batch[batch_idx]

                    pred_tag_ids = pred_tag_ids[:len(seq_offset_mapping)]

                    valid_tokens = self._extract_valid_token_info(
                        pred_tag_ids=pred_tag_ids,
                        offset_mapping=seq_offset_mapping,
                        special_tokens_mask=seq_special_mask,
                    )

                    entities = self._aggregate_entities(text, valid_tokens)
                    all_results.append(entities)

            self._model_inference_failures = 0

            if single_input:
                return all_results[0]
            return all_results

        except Exception as e:
            self.logger.error(f"NER预测过程中发生错误: {str(e)}", exc_info=True)
            self._model_inference_failures += 1
            self.logger.warning(f"模型推理失败次数: {self._model_inference_failures}/{self._max_inference_failures}")
            all_results = [self._rule_extract(text) for text in texts]
            if single_input:
                return all_results[0]
            return all_results

    def _get_fallback_result(
        self,
        texts: Union[str, List[str]],
        single_input: Optional[bool] = None,
    ) -> Union[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
        """获取降级/兜底结果"""
        if single_input is None:
            single_input = isinstance(texts, str)

        if single_input:
            if isinstance(texts, str):
                return self._rule_extract(texts)
            return []
        if isinstance(texts, list):
            return [self._rule_extract(t) if isinstance(t, str) else [] for t in texts]
        return [[]]

    def is_model_loaded(self) -> bool:
        """检查模型是否已成功加载"""
        return self.mode in ["trained", "zeroshot", "rule"]

    def get_mode(self) -> str:
        """获取当前运行模式"""
        return self.mode

    def get_entity_type_names(self) -> Dict[str, str]:
        """获取支持的实体类型英文标识到中文名称的映射"""
        return ENTITY_TYPE_NAMES.copy()

    def get_bio_labels(self) -> List[str]:
        """获取所有BIO标签名称列表"""
        default_labels = ["O"]
        for etype in ENTITY_TYPE_NAMES.keys():
            default_labels.append(f"B-{etype}")
            default_labels.append(f"I-{etype}")
        return default_labels
