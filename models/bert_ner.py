"""BERT-CRF命名实体识别模型模块

基于预训练BERT模型结合CRF层实现中文命名实体识别，支持：
- 使用bert-base-chinese预训练权重
- BIO标注方案，支持5类实体：订单号、产品名、时间、金额、问题类型
- 优先使用pytorch-crf库，自动fallback到纯PyTorch实现的简化CRF
- 正确处理attention_mask，忽略CLS/SEP/PAD位置
- 模型保存与加载（包含权重、配置、标签映射）
- Viterbi解码获取最优标签序列

实体类型说明（BIO标注方案，共11个标签）：
- O: 非实体
- B-order_id / I-order_id: 订单号实体
- B-product / I-product: 产品名实体
- B-time / I-time: 时间实体
- B-amount / I-amount: 金额实体
- B-issue / I-issue: 问题类型实体
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from transformers import BertModel

try:
    from torchcrf import CRF as TorchCRF
    USE_PYTORCH_CRF = True
except ImportError:
    USE_PYTORCH_CRF = False


@dataclass
class NERConfig:
    """命名实体识别配置类

    存储NER模型的所有配置参数，用于模型初始化和保存。

    Attributes:
        model_name: 预训练BERT模型名称或路径
        num_tags: 标签数量（BIO标注共11个标签）
        max_seq_length: 最大序列长度
        dropout_rate: Dropout比率
        id2label: ID到标签名称的映射
        label2id: 标签名称到ID的映射
        entity_types: 实体类型列表（不含B-/I-前缀）
    """
    model_name: str = "bert-base-chinese"
    num_tags: int = 11
    max_seq_length: int = 128
    dropout_rate: float = 0.1
    id2label: Dict[int, str] = None
    label2id: Dict[str, int] = None
    entity_types: List[str] = None

    def __post_init__(self):
        """初始化后处理：设置默认标签映射

        BIO标注方案说明：
        - O: 非实体（Outside）
        - B-Xxx: 实体Xxx的开始（Begin）
        - I-Xxx: 实体Xxx的内部（Inside）
        """
        if self.entity_types is None:
            self.entity_types = ["order_id", "product", "time", "amount", "issue"]

        if self.id2label is None or self.label2id is None:
            labels = ["O"]
            for etype in self.entity_types:
                labels.append(f"B-{etype}")
                labels.append(f"I-{etype}")

            self.id2label = {i: label for i, label in enumerate(labels)}
            self.label2id = {label: i for i, label in enumerate(labels)}
            self.num_tags = len(labels)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式

        Returns:
            配置参数字典
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> NERConfig:
        """从字典创建配置对象

        Args:
            config_dict: 配置参数字典

        Returns:
            NERConfig实例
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
    def load(cls, load_path: Union[str, Path]) -> NERConfig:
        """从JSON文件加载配置

        Args:
            load_path: 加载路径（目录或文件路径）

        Returns:
            NERConfig实例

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


class SimpleCRF(nn.Module):
    """简化版CRF层（纯PyTorch实现，作为pytorch-crf的fallback）

    实现线性链条件随机场（Linear-Chain CRF），用于序列标注任务。
    CRF考虑标签之间的转移约束，通过训练学习合法的标签转移模式。

    CRF核心思想：
    - 发射分数（emissions）：来自BERT+Linear层，每个位置对应每个标签的分数
    - 转移分数（transitions）：从标签i转移到标签j的分数，是可学习参数
    - 目标：最大化正确标签序列的对数似然，预测时用Viterbi算法找最优路径

    BIO标注约束通过训练数据学习，模型自动学习合法的转移模式。
    """

    def __init__(self, num_tags: int, batch_first: bool = True):
        """初始化简化CRF层

        Args:
            num_tags: 标签数量
            batch_first: 是否batch维度在前（True: [batch, seq_len, num_tags]）
        """
        super().__init__()
        self.num_tags = num_tags
        self.batch_first = batch_first

        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))

        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    def _compute_normalizer(
        self, emissions: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """计算归一化因子（所有可能路径的分数之和，对数空间）

        使用前向算法（Forward Algorithm）计算配分函数Z，用于计算对数似然。
        这里使用log-sum-exp技巧避免数值溢出。

        前向算法递推公式：
        α(t, j) = log Σ exp(α(t-1, i) + trans(i,j) + emit(t,j))

        Args:
            emissions: 发射分数，形状 [batch_size, seq_len, num_tags]
            mask: 注意力掩码，形状 [batch_size, seq_len]，1为有效位置，0为padding

        Returns:
            归一化因子的对数值，形状 [batch_size]
        """
        if not self.batch_first:
            emissions = emissions.transpose(0, 1)
            mask = mask.transpose(0, 1)

        batch_size, seq_len, num_tags = emissions.shape

        alpha = self.start_transitions + emissions[:, 0]

        for i in range(1, seq_len):
            emit_score = emissions[:, i].unsqueeze(1)
            trans_score = self.transitions.unsqueeze(0)
            next_alpha = alpha.unsqueeze(-1) + trans_score + emit_score
            next_alpha = torch.logsumexp(next_alpha, dim=1)

            mask_i = mask[:, i].unsqueeze(-1).float()
            alpha = next_alpha * mask_i + alpha * (1 - mask_i)

        alpha = alpha + self.end_transitions.unsqueeze(0)

        return torch.logsumexp(alpha, dim=1)

    def _compute_score(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """计算正确标签序列的分数

        路径分数 = start_trans[tag0] + Σ(emit(t,tag_t) + trans(tag_{t-1},tag_t)) + end_trans[tag_last]

        Args:
            emissions: 发射分数，形状 [batch_size, seq_len, num_tags]
            tags: 真实标签序列，形状 [batch_size, seq_len]
            mask: 注意力掩码，形状 [batch_size, seq_len]

        Returns:
            正确路径的分数，形状 [batch_size]
        """
        if not self.batch_first:
            emissions = emissions.transpose(0, 1)
            tags = tags.transpose(0, 1)
            mask = mask.transpose(0, 1)

        batch_size, seq_len, num_tags = emissions.shape

        score = self.start_transitions[tags[:, 0]]
        score += emissions[:, 0].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)

        for i in range(1, seq_len):
            trans_score = self.transitions[tags[:, i - 1], tags[:, i]]
            emit_score = emissions[:, i].gather(1, tags[:, i].unsqueeze(1)).squeeze(1)
            score += (trans_score + emit_score) * mask[:, i].float()

        seq_lens = mask.long().sum(dim=1) - 1
        batch_indices = torch.arange(batch_size, device=emissions.device)
        last_tags = tags[batch_indices, seq_lens]
        score += self.end_transitions[last_tags]

        return score

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """计算CRF的负对数似然损失

        对数似然 = log(P(y|x)) = gold_score - log(Z)
        loss = -log(P(y|x)) = log(Z) - gold_score

        注意：pytorch-crf库的forward返回的是对数似然（llh），
        训练时需要取负值作为损失，因此这里返回的是负对数似然（nll）。

        Args:
            emissions: 发射分数，形状 [batch_size, seq_len, num_tags]
            tags: 真实标签序列，形状 [batch_size, seq_len]
            mask: 注意力掩码，形状 [batch_size, seq_len]
            reduction: 损失归约方式（'mean'/'sum'/'none'）

        Returns:
            负对数似然损失
        """
        if mask is None:
            mask = torch.ones(
                emissions.shape[:2], dtype=torch.bool, device=emissions.device
            )

        mask = mask.to(torch.bool)

        gold_score = self._compute_score(emissions, tags, mask)
        normalizer = self._compute_normalizer(emissions, mask)
        llh = gold_score - normalizer
        nll = -llh

        if reduction == "mean":
            return nll.mean()
        elif reduction == "sum":
            return nll.sum()
        else:
            return nll

    def decode(
        self, emissions: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> List[List[int]]:
        """使用Viterbi算法解码最优标签序列

        Viterbi算法是一种动态规划算法，用于在CRF中找到分数最高的标签序列。
        算法流程：
        1. 初始化：第0个位置的分数 = start_transitions + 发射分数
        2. 递推：对每个后续位置，记录到每个标签的最优路径和分数
           viterbi[t][j] = max_i(viterbi[t-1][i] + trans[i][j]) + emit[t][j]
           backpointer[t][j] = argmax_i(viterbi[t-1][i] + trans[i][j])
        3. 终止：找到最后一个有效位置 + end_transitions的最优标签
        4. 回溯：从后往前根据backpointer还原最优标签序列

        Args:
            emissions: 发射分数，形状 [batch_size, seq_len, num_tags]
            mask: 注意力掩码，形状 [batch_size, seq_len]

        Returns:
            最优标签序列列表，每个元素是一个标签ID列表（仅包含有效token）
        """
        if mask is None:
            mask = torch.ones(
                emissions.shape[:2], dtype=torch.bool, device=emissions.device
            )

        mask = mask.to(torch.bool)

        if not self.batch_first:
            emissions = emissions.transpose(0, 1)
            mask = mask.transpose(0, 1)

        batch_size, seq_len, num_tags = emissions.shape

        viterbi_scores = self.start_transitions + emissions[:, 0]
        backpointers: List[torch.Tensor] = []

        for i in range(1, seq_len):
            next_tag_scores = (
                viterbi_scores.unsqueeze(-1)
                + self.transitions.unsqueeze(0)
                + emissions[:, i].unsqueeze(1)
            )
            best_scores, best_tags = next_tag_scores.max(dim=1)
            backpointers.append(best_tags)

            mask_i = mask[:, i].unsqueeze(-1).float()
            viterbi_scores = best_scores * mask_i + viterbi_scores * (1 - mask_i)

        best_paths: List[List[int]] = []

        for b in range(batch_size):
            seq_len_b = mask[b].sum().item()

            if seq_len_b == 0:
                best_paths.append([])
                continue

            last_pos = seq_len_b - 1
            last_scores = viterbi_scores[b] + self.end_transitions
            _, best_last_tag = last_scores.max(dim=0)

            tags_b = [best_last_tag.item()]
            for backpointer in reversed(backpointers[:last_pos]):
                best_last_tag = backpointer[b, best_last_tag]
                tags_b.append(best_last_tag.item())
            tags_b.reverse()

            best_paths.append(tags_b)

        return best_paths


class BERTNER(nn.Module):
    """BERT-CRF命名实体识别模型

    基于BERT预训练模型，添加Dropout、Linear分类层和CRF层，实现中文命名实体识别。
    模型结构：
        BERT (bert-base-chinese) → Dropout → Linear(hidden_size, num_tags) → CRF

    CRF层的作用：
    - 学习标签之间的转移规则（如B-product后不能直接接I-order_id）
    - Viterbi解码得到全局最优的标签序列，而非逐位置贪心选择

    Examples:
        >>> # 创建模型
        >>> config = NERConfig()
        >>> model = BERTNER(config)
        >>>
        >>> # 前向传播计算loss
        >>> loss = model(input_ids, attention_mask=attention_mask, labels=tags)
        >>>
        >>> # 预测标签序列
        >>> pred_tags = model.predict(input_ids, attention_mask=attention_mask)
    """

    def __init__(self, config: NERConfig):
        """初始化NER模型

        Args:
            config: NER模型配置对象
        """
        super().__init__()
        self.config = config

        self.bert = BertModel.from_pretrained(config.model_name)
        self.dropout = nn.Dropout(config.dropout_rate)
        self.classifier = nn.Linear(self.bert.config.hidden_size, config.num_tags)

        if USE_PYTORCH_CRF:
            self.crf = TorchCRF(config.num_tags, batch_first=True)
        else:
            self.crf = SimpleCRF(config.num_tags, batch_first=True)

        self._init_weights()

    def _init_weights(self):
        """初始化分类头权重

        使用正态分布初始化Linear层权重，偏置初始化为0。
        BERT层和CRF层的权重保持各自的初始化方式。
        """
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """前向传播，计算CRF loss

        Args:
            input_ids: 输入token ID张量，形状 [batch_size, seq_len]
            attention_mask: 注意力掩码张量，形状 [batch_size, seq_len]
            token_type_ids: token类型ID张量，形状 [batch_size, seq_len]
            labels: 真实标签ID张量，形状 [batch_size, seq_len]，用于计算loss

        Returns:
            如果提供labels，返回CRF负对数似然loss（标量）；
            否则返回emissions（发射分数），形状 [batch_size, seq_len, num_tags]
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        sequence_output = outputs.last_hidden_state
        sequence_output = self.dropout(sequence_output)
        emissions = self.classifier(sequence_output)

        if labels is not None:
            if attention_mask is not None:
                crf_mask = attention_mask.to(torch.uint8)
            else:
                crf_mask = None

            if USE_PYTORCH_CRF:
                loss = -self.crf(emissions, labels, mask=crf_mask, reduction="mean")
            else:
                crf_mask_bool = crf_mask.bool() if crf_mask is not None else None
                loss = self.crf(emissions, labels, mask=crf_mask_bool, reduction="mean")
            return loss
        else:
            return emissions

    @torch.no_grad()
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> List[List[int]]:
        """使用Viterbi解码预测标签序列

        Args:
            input_ids: 输入token ID张量，形状 [batch_size, seq_len]
            attention_mask: 注意力掩码张量，形状 [batch_size, seq_len]
            token_type_ids: token类型ID张量，形状 [batch_size, seq_len]

        Returns:
            预测的标签ID序列列表，每个元素是一个标签ID列表（仅包含有效位置）
        """
        self.eval()

        emissions = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        if USE_PYTORCH_CRF:
            crf_mask = attention_mask.to(torch.uint8) if attention_mask is not None else None
        else:
            crf_mask = attention_mask.bool() if attention_mask is not None else None

        pred_tags = self.crf.decode(emissions, mask=crf_mask)

        return pred_tags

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

        label_map_path = save_dir / "label_map.json"
        label_map = {
            "id2label": {int(k): v for k, v in self.config.id2label.items()},
            "label2id": self.config.label2id,
            "entity_types": self.config.entity_types,
        }
        with open(label_map_path, "w", encoding="utf-8") as f:
            json.dump(label_map, f, ensure_ascii=False, indent=2)

        model_path = save_dir / "pytorch_model.bin"
        torch.save(self.state_dict(), model_path)

    @classmethod
    def load(
        cls,
        load_dir: Union[str, Path],
        device: Optional[torch.device] = None,
    ) -> Tuple[BERTNER, NERConfig]:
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

        config = NERConfig.load(config_path)
        model = cls(config)

        state_dict = torch.load(model_path, map_location=device or torch.device("cpu"))
        model.load_state_dict(state_dict, strict=False)

        if device is not None:
            model = model.to(device)

        model.eval()
        return model, config

    def get_num_tags(self) -> int:
        """获取标签数量

        Returns:
            标签总数
        """
        return self.config.num_tags

    def get_labels(self) -> List[str]:
        """获取所有标签名称列表（BIO标签）

        Returns:
            标签名称列表，按ID顺序排列
        """
        return [self.config.id2label[i] for i in range(self.config.num_tags)]

    def get_entity_types(self) -> List[str]:
        """获取实体类型列表（不含B-/I-前缀）

        Returns:
            实体类型名称列表
        """
        return self.config.entity_types.copy()
