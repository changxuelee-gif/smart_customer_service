#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BERT-CRF命名实体识别训练脚本
============================

本脚本用于训练基于BERT+CRF的中文命名实体识别模型，用于从用户文本中提取关键实体信息。

使用示例:
    # 使用默认参数训练
    python tools/train_ner.py

    # CPU环境小batch训练
    python tools/train_ner.py --batch_size 4 --epochs 5 --device cpu

    # 完整参数示例
    python tools/train_ner.py \\
        --data_dir data/ner_data \\
        --output_dir saved_models/ner \\
        --batch_size 8 \\
        --epochs 10 \\
        --lr 2e-5 \\
        --max_len 128 \\
        --device cuda:0

功能说明:
    - 自动从configs/default.yaml读取默认配置
    - 读取CoNLL格式标注数据
    - 正确处理BERT子词分词后的标签对齐（子词标签用-100 mask）
    - BERT-CRF模型训练
    - 实体级别P/R/F1评估（不是token级别！）
    - 早停机制（patience=3，按验证F1判断）
    - 保存F1最高的最优模型
    - tqdm进度条显示
    - 详细中文注释，适合学习

BIO标注方案说明:
    - O: 非实体（Outside）
    - B-Xxx: 实体Xxx的开始（Begin）
    - I-Xxx: 实体Xxx的内部（Inside）

    示例: "我的订单123456什么时候发货"
    我    O
    的    O
    订    B-order_id
    单    I-order_id
    1     I-order_id
    2     I-order_id
    ...
    什    O
    么    O
    ...

子词标签对齐说明（重点！）:
    BERT的WordPiece分词会把一些词拆成子词，例如：
    原句: "订单123456" → 分词后: ["订", "单", "123", "##45", "##6"]
    原标签: [B-order_id, I-order_id, I-order_id, I-order_id, I-order_id]
    对齐后: [B-order_id, I-order_id, I-order_id, -100, -100]
    子词（以##开头）的标签设为-100，PyTorch的CrossEntropyLoss会忽略这些位置的loss
"""

import sys
from pathlib import Path

# 将项目根目录添加到sys.path，确保能正确导入项目模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import random
import time
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup

from models.bert_ner import BERTNER, NERConfig
from utils.config import get_config
from utils.device import get_device


def set_seed(seed: int = 42) -> None:
    """
    设置所有随机种子，保证实验可复现

    Args:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_conll_file(file_path: Path) -> List[Tuple[List[str], List[str]]]:
    """
    读取CoNLL格式的标注数据

    CoNLL格式说明:
    - 每行: 字符 标签（用空格或制表符分隔）
    - 句子之间用空行分隔
    - 标签采用BIO标注方案

    示例:
        我 O
        的 O
        订 B-order_id
        单 I-order_id
        1 I-order_id
        （空行）
        明 B-time
        天 I-time
        发 O
        货 O

    Args:
        file_path: CoNLL文件路径

    Returns:
        列表，每个元素是一个句子的(tokens, labels)元组
    """
    sentences = []
    current_tokens = []
    current_labels = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()

            # 空行表示句子结束
            if not line:
                if current_tokens:
                    sentences.append((current_tokens, current_labels))
                    current_tokens = []
                    current_labels = []
                continue

            # 分词和标签，支持空格或制表符分隔
            parts = line.split()
            if len(parts) >= 2:
                token = parts[0]
                label = parts[-1]  # 取最后一列作为标签（兼容多列格式）
                current_tokens.append(token)
                current_labels.append(label)

    # 处理最后一个句子（文件末尾可能没有空行）
    if current_tokens:
        sentences.append((current_tokens, current_labels))

    return sentences


def align_labels_with_tokens(
    tokens: List[str],
    labels: List[str],
    tokenizer: BertTokenizer,
    max_len: int,
    label2id: Dict[str, int],
) -> Tuple[List[int], List[int], List[int]]:
    """
    BERT子词分词后的标签对齐（核心难点！）

    为什么需要对齐？
    原始数据是按字符/词标注的，但BERT会把一些词拆成子词（WordPiece）。
    我们需要给每个子词分配正确的标签，或者mask掉不需要计算loss的位置。

    对齐策略:
    1. 第一个token保留原始标签
    2. 后续子词（以##开头）的标签设为-100（PyTorch会忽略这些位置的loss）
    3. <[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>和[SEP]的标签也设为-100
    4. padding位置的标签设为-100

    举例说明:
    原始输入: ["订", "单", "123456"] → 标签: [B-order_id, I-order_id, I-order_id]
    BERT分词: ["<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>", "订", "单", "123", "##45", "##6", "[SEP]"]
    对齐后标签: [-100, B-order_id, I-order_id, I-order_id, -100, -100, -100]
    （剩余padding位置也都是-100）

    Args:
        tokens: 原始token列表（字符/词级别）
        labels: 原始标签列表（BIO格式）
        tokenizer: BERT分词器
        max_len: 最大序列长度
        label2id: 标签→ID映射

    Returns:
        input_ids: 分词后的token ID列表
        attention_mask: 注意力掩码列表
        aligned_label_ids: 对齐后的标签ID列表
    """
    # 先对每个原始token单独分词，记录对应关系
    bert_tokens = []
    aligned_labels = []

    for token, label in zip(tokens, labels):
        # 对单个token进行分词
        token_encoded = tokenizer.tokenize(token)

        # 如果分词结果为空（理论上不会，但做防御）
        if not token_encoded:
            token_encoded = [tokenizer.unk_token]

        # 第一个子词使用原始标签
        bert_tokens.append(token_encoded[0])
        aligned_labels.append(label)

        # 后续子词使用-100 mask（不计算loss）
        for sub_token in token_encoded[1:]:
            bert_tokens.append(sub_token)
            aligned_labels.append(-100)  # 特殊标记，loss计算时忽略

    # 截断到max_len - 2（给<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>和[SEP]留位置）
    if len(bert_tokens) > max_len - 2:
        bert_tokens = bert_tokens[:max_len - 2]
        aligned_labels = aligned_labels[:max_len - 2]

    # 添加特殊token: <[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>放在开头，[SEP]放在结尾
    bert_tokens = [tokenizer.cls_token] + bert_tokens + [tokenizer.sep_token]
    aligned_labels = [-100] + aligned_labels + [-100]  # CLS和SEP也mask掉

    # 转换为ID
    input_ids = tokenizer.convert_tokens_to_ids(bert_tokens)
    attention_mask = [1] * len(input_ids)

    # 将标签名称转换为ID（-100保持不变）
    label_ids = []
    for label in aligned_labels:
        if label == -100:
            label_ids.append(-100)
        else:
            label_ids.append(label2id.get(label, label2id.get('O', 0)))

    # Padding到max_len
    padding_length = max_len - len(input_ids)
    if padding_length > 0:
        input_ids += [tokenizer.pad_token_id] * padding_length
        attention_mask += [0] * padding_length
        label_ids += [-100] * padding_length

    return input_ids, attention_mask, label_ids


class NERDataset(Dataset):
    """
    命名实体识别数据集类

    负责:
    1. 读取CoNLL格式数据
    2. BERT分词和标签对齐
    3. 返回模型可接受的张量
    """

    def __init__(
        self,
        sentences: List[Tuple[List[str], List[str]]],
        tokenizer: BertTokenizer,
        max_len: int,
        label2id: Dict[str, int],
    ):
        """
        初始化NER数据集

        Args:
            sentences: 句子列表，每个元素是(tokens, labels)
            tokenizer: BERT分词器
            max_len: 最大序列长度
            label2id: 标签→ID映射
        """
        self.sentences = sentences
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.label2id = label2id

        # 预处理所有数据（提前处理好，避免__getitem__时重复计算）
        self.features = []
        for tokens, labels in sentences:
            input_ids, attention_mask, label_ids = align_labels_with_tokens(
                tokens, labels, tokenizer, max_len, label2id
            )
            self.features.append({
                'input_ids': torch.tensor(input_ids, dtype=torch.long),
                'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
                'labels': torch.tensor(label_ids, dtype=torch.long),
            })

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.features[idx]


def extract_entities(
    label_ids: List[int],
    id2label: Dict[int, str],
    attention_mask: List[int] = None,
) -> Set[Tuple[str, int, int]]:
    """
    从标签序列中提取实体（实体级别评估用）

    实体提取规则:
    - B-Xxx表示实体开始
    - 连续的I-Xxx属于同一个实体
    - 遇到O或其他B-Xxx表示实体结束

    Args:
        label_ids: 标签ID列表
        id2label: ID→标签名称映射
        attention_mask: 注意力掩码（可选，用于过滤padding位置）
    Returns:
        实体集合，每个实体是(实体类型, 起始位置, 结束位置)的元组
        使用集合是为了方便计算TP/FP/FN的交集
    """
    entities = set()
    current_entity = None
    start_pos = -1

    for i, label_id in enumerate(label_ids):
        # 如果有mask，跳过padding位置
        if attention_mask is not None and i < len(attention_mask) and attention_mask[i] == 0:
            continue

        # -100是mask掉的位置（子词、CLS、SEP、padding），跳过
        if label_id == -100:
            continue

        label = id2label.get(label_id, 'O')

        if label.startswith('B-'):
            # 如果之前有正在记录的实体，先保存
            if current_entity is not None:
                entities.add((current_entity, start_pos, i - 1))

            # 开始新实体
            current_entity = label[2:]  # 去掉'B-'前缀得到实体类型
            start_pos = i

        elif label.startswith('I-'):
            entity_type = label[2:]
            # I-标签只有在当前有实体且类型匹配时才继续
            if current_entity is not None and entity_type == current_entity:
                continue
            else:
                # 异常情况：I-标签没有匹配的B-，作为O处理
                # 这种情况在真实数据中可能出现（标注错误）
                if current_entity is not None:
                    entities.add((current_entity, start_pos, i - 1))
                current_entity = None
                start_pos = -1
        else:  # O标签
            # 实体结束
            if current_entity is not None:
                entities.add((current_entity, start_pos, i - 1))
                current_entity = None
                start_pos = -1

    # 处理句子最后一个实体
    if current_entity is not None:
        entities.add((current_entity, start_pos, len(label_ids) - 1))

    return entities


def compute_metrics(
    true_labels: List[List[int]],
    pred_labels: List[List[int]],
    id2label: Dict[int, str],
    attention_masks: List[List[int]] = None,
) -> Dict[str, float]:
    """
    计算实体级别的Precision、Recall、F1

    实体级别评估 vs Token级别评估:
    - Token级别: 每个token单独算对不对，容易高估（连续实体会被算多个对）
    - 实体级别: 实体的边界和类型都对才算对，更符合实际需求

    计算公式:
    - Precision = TP / (TP + FP)  预测出的实体中有多少是对的
    - Recall = TP / (TP + FN)     真实的实体中有多少被找出来了
    - F1 = 2 * P * R / (P + R)    P和R的调和平均

    Args:
        true_labels: 真实标签ID列表（batch）
        pred_labels: 预测标签ID列表（batch）
        id2label: ID→标签映射
        attention_masks: 注意力掩码列表

    Returns:
        包含precision, recall, f1的字典
    """
    true_entities = set()
    pred_entities = set()

    for i in range(len(true_labels)):
        mask = attention_masks[i] if attention_masks else None
        true_ent = extract_entities(true_labels[i], id2label, mask)
        pred_ent = extract_entities(pred_labels[i], id2label, mask)

        # 为了区分不同句子的实体，给每个实体加上句子索引
        for ent in true_ent:
            true_entities.add((i,) + ent)
        for ent in pred_ent:
            pred_entities.add((i,) + ent)

    # 计算TP、FP、FN
    tp = len(true_entities & pred_entities)  # 交集：预测对的
    fp = len(pred_entities - true_entities)  # 预测有但真实没有：误报
    fn = len(true_entities - pred_entities)  # 真实有但没预测到：漏报

    # 计算指标（加1e-10避免除零）
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'fn': fn,
    }


def load_ner_data(
    data_dir: Path,
    tokenizer: BertTokenizer,
    max_len: int,
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[Dataset, Dataset, List[str], Dict[str, int], Dict[int, str]]:
    """
    加载并预处理NER数据

    Args:
        data_dir: 数据目录
        tokenizer: BERT分词器
        max_len: 最大序列长度
        test_size: 验证集比例
        seed: 随机种子

    Returns:
        train_dataset, val_dataset, label_list, label2id, id2label
    """
    conll_path = data_dir / "train.conll"
    if not conll_path.exists():
        raise FileNotFoundError(f"训练数据文件不存在: {conll_path}")

    print(f"正在加载数据: {conll_path}")
    sentences = read_conll_file(conll_path)
    print(f"数据加载完成，共{len(sentences)}个句子")

    # 收集所有标签
    all_labels = set()
    for tokens, labels in sentences:
        all_labels.update(labels)

    # 构建标签映射
    # 确保O在第一个位置
    label_list = ['O']
    b_labels = sorted([l for l in all_labels if l.startswith('B-')])
    i_labels = sorted([l for l in all_labels if l.startswith('I-')])
    label_list.extend(b_labels)
    label_list.extend(i_labels)

    label2id = {label: idx for idx, label in enumerate(label_list)}
    id2label = {idx: label for label, idx in label2id.items()}

    print(f"标签类别数: {len(label_list)}")
    print(f"标签列表: {label_list}")

    # 划分训练/验证集
    random.seed(seed)
    random.shuffle(sentences)
    split_idx = int(len(sentences) * (1 - test_size))
    train_sentences = sentences[:split_idx]
    val_sentences = sentences[split_idx:]

    print(f"训练集: {len(train_sentences)}个句子")
    print(f"验证集: {len(val_sentences)}个句子")

    # 创建数据集
    train_dataset = NERDataset(train_sentences, tokenizer, max_len, label2id)
    val_dataset = NERDataset(val_sentences, tokenizer, max_len, label2id)

    return train_dataset, val_dataset, label_list, label2id, id2label


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
) -> float:
    """
    训练一个epoch

    Args:
        model: 模型
        dataloader: 训练数据加载器
        optimizer: 优化器
        scheduler: 学习率调度器
        device: 设备

    Returns:
        平均训练loss
    """
    model.train()
    total_loss = 0.0
    total_samples = 0

    pbar = tqdm(dataloader, desc="训练中", leave=False)
    for batch in pbar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()

        # CRF模型forward直接返回loss（负对数似然）
        loss = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * input_ids.size(0)
        total_samples += input_ids.size(0)

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'lr': f'{scheduler.get_last_lr()[0]:.2e}',
        })

    avg_loss = total_loss / total_samples
    return avg_loss


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    id2label: Dict[int, str],
) -> Tuple[float, Dict[str, float]]:
    """
    在验证集上评估

    Args:
        model: 模型
        dataloader: 验证数据加载器
        device: 设备
        id2label: ID→标签映射

    Returns:
        avg_loss: 平均loss
        metrics: P/R/F1指标字典
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0

    all_true_labels = []
    all_pred_labels = []
    all_attention_masks = []

    pbar = tqdm(dataloader, desc="验证中", leave=False)
    for batch in pbar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        # 计算loss
        loss = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        total_loss += loss.item() * input_ids.size(0)
        total_samples += input_ids.size(0)

        # 预测（Viterbi解码）
        pred_tags = model.predict(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # 收集真实标签和预测标签
        # 注意：CRF decode返回的是有效token的标签，需要对齐回原长度
        labels_cpu = labels.cpu().numpy()
        mask_cpu = attention_mask.cpu().numpy()

        for i in range(len(pred_tags)):
            true_seq = labels_cpu[i].tolist()
            mask_seq = mask_cpu[i].tolist()
            pred_seq = pred_tags[i]

            # 将预测结果填充回原长度（对齐）
            # pred_tags只包含有效token（CLS到最后一个有效token之前），需要补-100
            padded_pred = [-100] * len(true_seq)
            valid_positions = [j for j in range(len(mask_seq)) if mask_seq[j] == 1]
            for j, pos in enumerate(valid_positions[:len(pred_seq)]):
                padded_pred[pos] = pred_seq[j]

            all_true_labels.append(true_seq)
            all_pred_labels.append(padded_pred)
            all_attention_masks.append(mask_seq)

        pbar.set_postfix({'val_loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / total_samples

    # 计算实体级别指标
    metrics = compute_metrics(all_true_labels, all_pred_labels, id2label, all_attention_masks)

    return avg_loss, metrics


def main():
    """主训练函数"""
    config = get_config()

    # ==========================================
    # 第一步：解析命令行参数
    # ==========================================
    parser = argparse.ArgumentParser(
        description='BERT-CRF命名实体识别训练脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        '--data_dir', '--data-dir',
        type=str,
        default=str(PROJECT_ROOT / config.get('paths.ner_data_dir', 'data/ner_data')),
        help='训练数据目录'
    )
    parser.add_argument(
        '--output_dir', '--output-dir',
        type=str,
        default=str(PROJECT_ROOT / 'saved_models' / 'ner'),
        help='模型保存目录'
    )
    parser.add_argument(
        '--batch_size', '--batch-size',
        type=int,
        default=config.get('training.train_batch_size', 8),
        help='训练批次大小'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=config.get('training.epochs', 10),
        help='训练轮数'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=config.get('training.lr', 2e-5),
        help='学习率'
    )
    parser.add_argument(
        '--max_len', '--max-len',
        type=int,
        default=config.get('model.max_seq_length', 128),
        help='最大序列长度'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='计算设备'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=config.get('seed', 42),
        help='随机种子'
    )
    parser.add_argument(
        '--patience',
        type=int,
        default=3,
        help='早停patience'
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ==========================================
    # 第二步：设置种子和设备
    # ==========================================
    set_seed(args.seed)

    if args.device:
        device = torch.device(args.device)
    else:
        device = get_device()
    print(f"使用设备: {device}")

    # ==========================================
    # 第三步：加载分词器和数据
    # ==========================================
    model_name = config.get('model.base_model_path', 'bert-base-chinese')
    print(f"加载分词器: {model_name}")
    tokenizer = BertTokenizer.from_pretrained(model_name)

    train_dataset, val_dataset, label_list, label2id, id2label = load_ner_data(
        data_dir=data_dir,
        tokenizer=tokenizer,
        max_len=args.max_len,
        seed=args.seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False,
    )

    # ==========================================
    # 第四步：初始化模型
    # ==========================================
    print(f"初始化模型: {model_name}")

    # 从标签列表提取实体类型（去掉B-/I-前缀）
    entity_types = []
    for label in label_list:
        if label.startswith('B-'):
            entity_types.append(label[2:])

    model_config = NERConfig(
        model_name=model_name,
        num_tags=len(label_list),
        max_seq_length=args.max_len,
        dropout_rate=0.1,
        id2label=id2label,
        label2id=label2id,
        entity_types=entity_types,
    )
    model = BERTNER(model_config)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")

    # ==========================================
    # 第五步：优化器和调度器
    # ==========================================
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=config.get('training.weight_decay', 1e-4),
    )

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * config.get('training.warmup_ratio', 0.1))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(f"总训练步数: {total_steps}, warmup步数: {warmup_steps}")

    # ==========================================
    # 第六步：训练循环
    # ==========================================
    print("\n" + "="*70)
    print("开始训练")
    print("="*70)

    history = {
        'train_loss': [],
        'val_loss': [],
        'val_precision': [],
        'val_recall': [],
        'val_f1': [],
        'lr': [],
    }

    best_f1 = 0.0
    best_precision = 0.0
    best_recall = 0.0
    best_val_loss = float('inf')
    patience_counter = 0

    start_time = time.time()

    for epoch in range(args.epochs):
        epoch_start = time.time()
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("-" * 50)

        # 训练
        train_loss = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )

        # 验证
        val_loss, metrics = evaluate(
            model=model,
            dataloader=val_loader,
            device=device,
            id2label=id2label,
        )

        precision = metrics['precision']
        recall = metrics['recall']
        f1 = metrics['f1']
        tp = metrics['tp']
        fp = metrics['fp']
        fn = metrics['fn']

        current_lr = scheduler.get_last_lr()[0]
        epoch_time = time.time() - epoch_start

        # 记录历史
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_precision'].append(precision)
        history['val_recall'].append(recall)
        history['val_f1'].append(f1)
        history['lr'].append(current_lr)

        # 打印结果
        print(f"训练 Loss: {train_loss:.4f}")
        print(f"验证 Loss: {val_loss:.4f}")
        print(f"实体级 P: {precision:.4f} | R: {recall:.4f} | F1: {f1:.4f}")
        print(f"TP: {tp} | FP: {fp} | FN: {fn}")
        print(f"学习率: {current_lr:.2e} | 耗时: {epoch_time:.1f}s")

        # ==========================================
        # 保存最优模型（F1最高）
        # ==========================================
        if f1 > best_f1:
            best_f1 = f1
            best_precision = precision
            best_recall = recall
            best_val_loss = val_loss
            patience_counter = 0

            # 保存模型（模型自带save方法会保存config.json和pytorch_model.bin）
            model.save(output_dir)
            # 额外保存label_map.json
            label_map = {
                'label2id': label2id,
                'id2label': {int(k): v for k, v in id2label.items()},
                'label_list': label_list,
                'entity_types': entity_types,
            }
            with open(output_dir / 'label_map.json', 'w', encoding='utf-8') as f:
                json.dump(label_map, f, ensure_ascii=False, indent=2)

            print(f"✓ 最优模型已保存! F1: {f1:.4f}")
        else:
            patience_counter += 1
            print(f"F1未提升 ({patience_counter}/{args.patience})")

            if patience_counter >= args.patience:
                print(f"\n早停触发! F1连续{args.patience}轮未提升，停止训练")
                break

    total_time = time.time() - start_time
    print("\n" + "="*70)
    print("训练完成!")
    print(f"总耗时: {total_time:.1f}s ({total_time/60:.1f}分钟)")
    print(f"最佳验证F1: {best_f1:.4f}")
    print(f"最佳验证P: {best_precision:.4f} | R: {best_recall:.4f}")
    print(f"最佳验证Loss: {best_val_loss:.4f}")
    print(f"模型保存路径: {output_dir}")
    print("="*70)

    # ==========================================
    # 保存训练日志
    # ==========================================
    log_data = {
        'config': {
            'model_name': model_name,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'lr': args.lr,
            'max_len': args.max_len,
            'seed': args.seed,
            'patience': args.patience,
        },
        'best_metrics': {
            'best_f1': best_f1,
            'best_precision': best_precision,
            'best_recall': best_recall,
            'best_val_loss': best_val_loss,
        },
        'training_time_seconds': total_time,
        'history': history,
    }

    log_path = output_dir / 'training_log.json'
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)
    print(f"训练日志已保存: {log_path}")

    # ==========================================
    # 简单测试模型加载
    # ==========================================
    print("\n验证模型加载...")
    try:
        loaded_model, loaded_config = BERTNER.load(output_dir, device=device)
        print("模型加载成功!")
    except Exception as e:
        print(f"模型加载测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
