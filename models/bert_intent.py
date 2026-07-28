"""BERT意图分类模型模块

基于预训练BERT模型实现中文意图分类，支持：
- 使用bert-base-chinese预训练权重
- 自定义分类头：BERT + Dropout + Linear
- 模型保存与加载（包含权重、标签映射、配置）
- 批量推理与单条预测
- 返回意图ID、置信度、各类别概率分布

意图类别定义（6类）：
- product_consult: 产品咨询
- refund: 售后退款
- logistics: 物流查询
- price_consult: 价格咨询
- transfer_human: 人工转接
- chat: 闲聊
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, BertTokenizer


@dataclass
class IntentClassifierConfig:
    """意图分类器配置类

    存储模型的所有配置参数，用于模型初始化和保存。

    Attributes:
        model_name: 预训练BERT模型名称或路径
        num_labels: 分类标签数量
        max_seq_length: 最大序列长度
        dropout_rate: Dropout比率
        id2label: ID到标签名称的映射
        label2id: 标签名称到ID的映射
    """
    model_name: str = "bert-base-chinese"
    num_labels: int = 6
    max_seq_length: int = 128
    dropout_rate: float = 0.1
    id2label: Dict[int, str] = None
    label2id: Dict[str, int] = None

    def __post_init__(self):
        """初始化后处理：设置默认标签映射"""
        if self.id2label is None or self.label2id is None:
            default_labels = [
                "product_consult",
                "refund",
                "logistics",
                "price_consult",
                "transfer_human",
                "chat"
            ]
            self.id2label = {i: label for i, label in enumerate(default_labels)}
            self.label2id = {label: i for i, label in enumerate(default_labels)}
            self.num_labels = len(default_labels)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式

        Returns:
            配置参数字典
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> IntentClassifierConfig:
        """从字典创建配置对象

        Args:
            config_dict: 配置参数字典

        Returns:
            IntentClassifierConfig实例
        """
        return cls(**config_dict)

    def save(self, save_path: Union[str, Path]) -> None:
        """保存配置到JSON文件

        Args:
            save_path: 保存路径（目录或文件路径）
        """
        save_path = Path(save_path)
        if save_path.is_dir():
            save_path = save_path / "config.json"

        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, load_path: Union[str, Path]) -> IntentClassifierConfig:
        """从JSON文件加载配置

        Args:
            load_path: 加载路径（目录或文件路径）

        Returns:
            IntentClassifierConfig实例

        Raises:
            FileNotFoundError: 配置文件不存在
        """
        load_path = Path(load_path)
        if load_path.is_dir():
            load_path = load_path / "config.json"

        if not load_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {load_path}")

        with open(load_path, "r", encoding="utf-8") as f:
            config_dict = json.load(f)

        return cls.from_dict(config_dict)


class IntentClassifier(nn.Module):
    """BERT意图分类模型

    基于BERT预训练模型，添加Dropout和Linear分类头，实现中文意图分类。
    模型结构：
        BERT (bert-base-chinese) → Dropout → Linear → Softmax

    Examples:
        >>> # 创建模型
        >>> config = IntentClassifierConfig()
        >>> model = IntentClassifier(config)
        >>>
        >>> # 预测
        >>> tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
        >>> result = model.predict("这个产品怎么用？", tokenizer)
        >>> print(result)
    """

    def __init__(self, config: IntentClassifierConfig):
        """初始化意图分类模型

        Args:
            config: 模型配置对象
        """
        super().__init__()
        self.config = config

        self.bert = BertModel.from_pretrained(config.model_name)
        self.dropout = nn.Dropout(config.dropout_rate)
        self.classifier = nn.Linear(self.bert.config.hidden_size, config.num_labels)

        self._init_weights()

    def _init_weights(self):
        """初始化分类头权重

        使用正态分布初始化Linear层权重，偏置初始化为0。
        BERT层的权重保持预训练状态，不重新初始化。
        """
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """前向传播

        Args:
            input_ids: 输入token ID张量，形状 [batch_size, seq_len]
            attention_mask: 注意力掩码张量，形状 [batch_size, seq_len]
            token_type_ids: token类型ID张量，形状 [batch_size, seq_len]

        Returns:
            logits张量，形状 [batch_size, num_labels]，未经过Softmax的原始输出
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        return logits

    @torch.no_grad()
    def predict(
        self,
        texts: Union[str, List[str]],
        tokenizer: BertTokenizer,
        device: Optional[torch.device] = None,
        batch_size: int = 32,
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """预测文本意图

        对输入文本进行意图分类，返回预测结果包含：
        - intent_id: 预测的意图ID
        - intent_label: 预测的意图名称
        - confidence: 预测置信度（top1概率）
        - probabilities: 所有类别的概率分布

        Args:
            texts: 输入文本字符串或字符串列表
            tokenizer: BERT分词器
            device: 计算设备，如不指定则使用模型当前设备
            batch_size: 批量推理大小，默认为32

        Returns:
            单条文本输入返回单个结果字典，批量输入返回结果字典列表
        """
        self.eval()

        if device is None:
            device = next(self.parameters()).device

        single_input = isinstance(texts, str)
        if single_input:
            texts = [texts]

        all_results = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]

            encodings = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.config.max_seq_length,
                return_tensors="pt"
            )

            input_ids = encodings["input_ids"].to(device)
            attention_mask = encodings["attention_mask"].to(device)
            token_type_ids = encodings.get("token_type_ids", None)
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)

            logits = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

            probabilities = F.softmax(logits, dim=-1)
            confidences, predictions = torch.max(probabilities, dim=-1)

            for j in range(len(batch_texts)):
                pred_id = predictions[j].item()
                conf = confidences[j].item()
                probs = probabilities[j].cpu().numpy().tolist()

                result = {
                    "intent_id": pred_id,
                    "intent_label": self.config.id2label[pred_id],
                    "confidence": conf,
                    "probabilities": {
                        self.config.id2label[k]: v
                        for k, v in enumerate(probs)
                    }
                }
                all_results.append(result)

        if single_input:
            return all_results[0]
        return all_results

    def save(self, save_dir: Union[str, Path]) -> None:
        """保存模型到指定目录

        保存内容包括：
        - pytorch_model.bin: 模型权重文件
        - config.json: 模型配置文件（包含标签映射）

        Args:
            save_dir: 保存目录路径
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        self.config.save(save_dir / "config.json")

        model_path = save_dir / "pytorch_model.bin"
        torch.save(self.state_dict(), model_path)

    @classmethod
    def load(
        cls,
        load_dir: Union[str, Path],
        device: Optional[torch.device] = None,
    ) -> Tuple[IntentClassifier, IntentClassifierConfig]:
        """从目录加载模型

        Args:
            load_dir: 模型目录路径
            device: 加载到的设备，默认为None（使用CPU）

        Returns:
            (model, config) 元组：加载后的模型和配置对象

        Raises:
            FileNotFoundError: 模型文件不存在
        """
        load_dir = Path(load_dir)

        config_path = load_dir / "config.json"
        model_path = load_dir / "pytorch_model.bin"

        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        if not model_path.exists():
            raise FileNotFoundError(f"模型权重文件不存在: {model_path}")

        config = IntentClassifierConfig.load(config_path)
        model = cls(config)

        state_dict = torch.load(model_path, map_location=device or torch.device("cpu"))
        model.load_state_dict(state_dict)

        if device is not None:
            model = model.to(device)

        model.eval()
        return model, config

    def get_num_labels(self) -> int:
        """获取标签数量

        Returns:
            分类标签总数
        """
        return self.config.num_labels

    def get_labels(self) -> List[str]:
        """获取所有标签名称列表

        Returns:
            标签名称列表，按ID顺序排列
        """
        return [self.config.id2label[i] for i in range(self.config.num_labels)]
