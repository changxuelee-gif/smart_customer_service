#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
意图识别模型训练脚本
====================

本脚本用于训练基于BERT的中文意图分类模型，是智能客服系统的核心组件之一。

使用示例:
    # 使用默认参数训练
    python tools/train_intent.py

    # 指定参数训练（CPU环境建议用小batch）
    python tools/train_intent.py --batch_size 8 --epochs 5 --lr 2e-5 --device cpu

    # 冻结BERT层，只训练分类头（更快）
    python tools/train_intent.py --freeze_bert --batch_size 16 --epochs 10

    # 完整参数示例
    python tools/train_intent.py \\
        --data_dir data/intent_data \\
        --output_dir saved_models/intent \\
        --batch_size 16 \\
        --epochs 10 \\
        --lr 2e-5 \\
        --max_len 128 \\
        --freeze_bert \\
        --device cuda:0

功能说明:
    - 自动从configs/default.yaml读取默认配置
    - 支持命令行参数覆盖默认配置
    - 使用BertTokenizer进行中文分词
    - 8:2划分训练/验证集
    - 支持冻结BERT层只训练分类头
    - CrossEntropyLoss + AdamW优化器 + 线性warmup学习率调度
    - 早停机制（patience=3）
    - 保存验证集accuracy最高的最优模型
    - tqdm进度条实时显示训练状态
    - 可选TensorBoard可视化
    - 训练日志保存为JSON格式
    - 同时保存label_map.json，确保service可以正确加载
"""

import sys
from pathlib import Path

# 将项目根目录添加到sys.path，确保能正确导入项目模块
# 这一步很重要，否则运行脚本时可能找不到models、utils等包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup

# 尝试导入TensorBoard，如果没有安装则跳过（可选功能）
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    print("警告: tensorboard未安装，将不记录TensorBoard日志。可通过pip install tensorboard安装。")

from models.bert_intent import IntentClassifier, IntentClassifierConfig
from utils.config import get_config
from utils.device import get_device


def set_seed(seed: int = 42) -> None:
    """
    设置所有随机种子，保证实验可复现

    为什么需要设置随机种子？
    - 模型参数初始化是随机的
    - 数据shuffle是随机的
    - dropout是随机的
    设置相同的种子可以让每次运行结果一致，便于调试和对比实验

    Args:
        seed: 随机种子值，默认42
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # cuDNN的确定性模式，进一步保证可复现，但可能略慢
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class IntentDataset(Dataset):
    """
    意图识别数据集类

    继承PyTorch的Dataset，负责：
    1. 读取CSV数据
    2. 使用BertTokenizer进行分词和编码
    3. 将文本转换为模型可接受的input_ids, attention_mask等张量
    4. 返回标签ID

    BERT分词说明:
    - input_ids: 每个token对应的ID，包含<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>和[SEP]
    - attention_mask: 1表示真实token，0表示padding
    - token_type_ids: 句子ID（单句分类全0）
    """

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer: BertTokenizer,
        max_len: int = 128,
        label2id: Dict[str, int] = None,
    ):
        """
        初始化数据集

        Args:
            texts: 文本列表
            labels: 标签ID列表（已转换为数字）
            tokenizer: BERT分词器
            max_len: 最大序列长度，超过截断，不足padding
            label2id: 标签到ID的映射字典
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.label2id = label2id

    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取单条数据并编码

        Args:
            idx: 数据索引

        Returns:
            包含input_ids, attention_mask, label的字典
        """
        text = str(self.texts[idx])
        label = self.labels[idx]

        # 使用BERT分词器编码
        # truncation=True: 超过max_len则截断
        # padding='max_length': 不足max_len则padding到max_len
        # add_special_tokens: 自动添加<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>和[SEP]
        encoding = self.tokenizer(
            text,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
            add_special_tokens=True,
        )

        # squeeze去掉batch维度（因为tokenizer返回的是[1, seq_len]）
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.long),
        }


def load_intent_data(
    data_dir: Path,
    tokenizer: BertTokenizer,
    max_len: int,
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[IntentDataset, IntentDataset, List[str], Dict[str, int], Dict[int, str]]:
    """
    加载并预处理意图识别数据

    数据格式说明 (train.csv):
    - 列名: text, intent_label
    - text: 用户输入文本
    - intent_label: 意图标签名称（如product_consult, refund等）

    Args:
        data_dir: 数据目录路径
        tokenizer: BERT分词器
        max_len: 最大序列长度
        test_size: 验证集比例，默认0.2（8:2划分）
        seed: 随机种子

    Returns:
        train_dataset: 训练集
        val_dataset: 验证集
        label_list: 标签名称列表
        label2id: 标签→ID映射
        id2label: ID→标签映射
    """
    csv_path = data_dir / "train.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"训练数据文件不存在: {csv_path}")

    print(f"正在加载数据: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"数据加载完成，共{len(df)}条记录")

    # 检查必要的列是否存在
    required_cols = ['text', 'intent_label']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"数据文件缺少必要列: {col}")

    # 构建标签映射
    # unique()获取所有唯一标签，sorted()排序保证顺序一致
    label_list = sorted(df['intent_label'].unique().tolist())
    label2id = {label: idx for idx, label in enumerate(label_list)}
    id2label = {idx: label for label, idx in label2id.items()}

    print(f"标签类别数: {len(label_list)}")
    print(f"标签列表: {label_list}")

    # 将标签名称转换为数字ID
    labels = [label2id[label] for label in df['intent_label'].tolist()]
    texts = df['text'].tolist()

    # 使用sklearn的train_test_split划分训练/验证集
    # stratify=labels: 按标签分层抽样，保证正负样本比例一致
    from sklearn.model_selection import train_test_split
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )

    print(f"训练集: {len(train_texts)}条")
    print(f"验证集: {len(val_texts)}条")

    # 创建Dataset对象
    train_dataset = IntentDataset(
        texts=train_texts,
        labels=train_labels,
        tokenizer=tokenizer,
        max_len=max_len,
        label2id=label2id,
    )
    val_dataset = IntentDataset(
        texts=val_texts,
        labels=val_labels,
        tokenizer=tokenizer,
        max_len=max_len,
        label2id=label2id,
    )

    return train_dataset, val_dataset, label_list, label2id, id2label


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    freeze_bert: bool = False,
) -> Tuple[float, float]:
    """
    训练一个epoch

    Args:
        model: 模型
        dataloader: 训练数据加载器
        optimizer: 优化器
        scheduler: 学习率调度器
        device: 计算设备
        freeze_bert: 是否冻结BERT层（不更新BERT参数）

    Returns:
        avg_loss: 平均训练loss
        avg_acc: 平均训练准确率
    """
    model.train()

    # 如果冻结BERT，确保BERT层在eval模式（不更新BN等），且不计算梯度
    if freeze_bert:
        model.bert.eval()
        for param in model.bert.parameters():
            param.requires_grad = False

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    loss_fn = nn.CrossEntropyLoss()

    pbar = tqdm(dataloader, desc="训练中", leave=False)
    for batch in pbar:
        # 将数据移到指定设备
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        # 前向传播
        optimizer.zero_grad()
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = loss_fn(logits, labels)

        # 反向传播
        loss.backward()

        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        # 统计
        total_loss += loss.item() * input_ids.size(0)
        predictions = torch.argmax(logits, dim=-1)
        total_correct += (predictions == labels).sum().item()
        total_samples += input_ids.size(0)

        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{(predictions == labels).float().mean().item():.4f}',
            'lr': f'{scheduler.get_last_lr()[0]:.2e}',
        })

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """
    在验证集上评估模型

    Args:
        model: 模型
        dataloader: 验证数据加载器
        device: 计算设备

    Returns:
        avg_loss: 平均验证loss
        avg_acc: 平均验证准确率
    """
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    loss_fn = nn.CrossEntropyLoss()

    pbar = tqdm(dataloader, desc="验证中", leave=False)
    for batch in pbar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = loss_fn(logits, labels)

        total_loss += loss.item() * input_ids.size(0)
        predictions = torch.argmax(logits, dim=-1)
        total_correct += (predictions == labels).sum().item()
        total_samples += input_ids.size(0)

        pbar.set_postfix({
            'val_loss': f'{loss.item():.4f}',
            'val_acc': f'{(predictions == labels).float().mean().item():.4f}',
        })

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


def main():
    """主训练函数"""
    # 先加载默认配置
    config = get_config()

    # ==========================================
    # 第一步：解析命令行参数
    # ==========================================
    parser = argparse.ArgumentParser(
        description='BERT意图识别模型训练脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # 数据和输出路径
    parser.add_argument(
        '--data_dir', '--data-dir',
        type=str,
        default=str(PROJECT_ROOT / config.get('paths.intent_data_dir', 'data/intent_data')),
        help='训练数据目录，默认从configs/default.yaml读取'
    )
    parser.add_argument(
        '--output_dir', '--output-dir',
        type=str,
        default=str(PROJECT_ROOT / 'saved_models' / 'intent'),
        help='模型保存目录，默认saved_models/intent'
    )

    # 训练超参数
    parser.add_argument(
        '--batch_size', '--batch-size',
        type=int,
        default=config.get('training.train_batch_size', 16),
        help='训练批次大小，默认从配置读取'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=config.get('training.epochs', 10),
        help='训练轮数，默认从配置读取'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=config.get('training.lr', 2e-5),
        help='学习率，默认从配置读取'
    )
    parser.add_argument(
        '--max_len', '--max-len',
        type=int,
        default=config.get('model.max_seq_length', 128),
        help='最大序列长度，默认从配置读取'
    )
    parser.add_argument(
        '--freeze_bert', '--freeze-bert',
        action='store_true',
        default=False,
        help='是否冻结BERT层只训练分类头，默认不冻结'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='计算设备(cuda/cuda:0/cpu/mps)，默认自动检测'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=config.get('seed', 42),
        help='随机种子，默认42'
    )
    parser.add_argument(
        '--patience',
        type=int,
        default=3,
        help='早停patience，验证loss连续多少轮不下降则停止，默认3'
    )
    parser.add_argument(
        '--no_tensorboard', '--no-tensorboard',
        action='store_true',
        default=False,
        help='禁用TensorBoard日志'
    )

    args = parser.parse_args()

    # 转换路径为Path对象
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ==========================================
    # 第二步：设置随机种子和设备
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

    train_dataset, val_dataset, label_list, label2id, id2label = load_intent_data(
        data_dir=data_dir,
        tokenizer=tokenizer,
        max_len=args.max_len,
        seed=args.seed,
    )

    # 创建DataLoader
    # pin_memory=True: 数据放到锁页内存，加速GPU传输
    # num_workers: 数据加载线程数（Windows下可能需要设为0）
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
    model_config = IntentClassifierConfig(
        model_name=model_name,
        num_labels=len(label_list),
        max_seq_length=args.max_len,
        dropout_rate=0.1,
        id2label=id2label,
        label2id=label2id,
    )
    model = IntentClassifier(model_config)
    model = model.to(device)

    # 统计参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    if args.freeze_bert:
        bert_params = sum(p.numel() for p in model.bert.parameters())
        print(f"冻结BERT参数: {bert_params:,}")

    # ==========================================
    # 第五步：设置优化器和学习率调度器
    # ==========================================
    # 通常BERT层用较小的学习率，分类头可以用稍大的学习率
    # 这里简单起见，统一使用args.lr
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=config.get('training.weight_decay', 1e-4),
    )

    # 线性warmup调度器
    # warmup阶段学习率从0线性增加到lr，然后线性衰减到0
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * config.get('training.warmup_ratio', 0.1))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(f"总训练步数: {total_steps}, warmup步数: {warmup_steps}")

    # ==========================================
    # 第六步：TensorBoard（可选）
    # ==========================================
    writer = None
    if TENSORBOARD_AVAILABLE and not args.no_tensorboard:
        log_dir = output_dir / 'runs' / time.strftime('%Y%m%d_%H%M%S')
        writer = SummaryWriter(log_dir=str(log_dir))
        print(f"TensorBoard日志目录: {log_dir}")

    # ==========================================
    # 第七步：训练循环
    # ==========================================
    print("\n" + "="*60)
    print("开始训练")
    print("="*60)

    # 记录训练历史
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'lr': [],
    }

    best_val_acc = 0.0
    best_val_loss = float('inf')
    patience_counter = 0

    start_time = time.time()

    for epoch in range(args.epochs):
        epoch_start = time.time()
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("-" * 40)

        # 训练
        train_loss, train_acc = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            freeze_bert=args.freeze_bert,
        )

        # 验证
        val_loss, val_acc = evaluate(
            model=model,
            dataloader=val_loader,
            device=device,
        )

        current_lr = scheduler.get_last_lr()[0]
        epoch_time = time.time() - epoch_start

        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)

        # 打印本轮结果
        print(f"训练 Loss: {train_loss:.4f} | 训练 Acc: {train_acc:.4f}")
        print(f"验证 Loss: {val_loss:.4f} | 验证 Acc: {val_acc:.4f}")
        print(f"学习率: {current_lr:.2e} | 耗时: {epoch_time:.1f}s")

        # TensorBoard记录
        if writer is not None:
            writer.add_scalar('Loss/train', train_loss, epoch)
            writer.add_scalar('Loss/val', val_loss, epoch)
            writer.add_scalar('Accuracy/train', train_acc, epoch)
            writer.add_scalar('Accuracy/val', val_acc, epoch)
            writer.add_scalar('LR', current_lr, epoch)

        # ==========================================
        # 保存最优模型（验证accuracy最高）
        # ==========================================
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            patience_counter = 0

            # 保存模型
            model.save(output_dir)
            # 额外保存label_map.json（虽然config.json里已经有了，但单独保存更方便）
            label_map = {
                'label2id': label2id,
                'id2label': {int(k): v for k, v in id2label.items()},
                'label_list': label_list,
            }
            with open(output_dir / 'label_map.json', 'w', encoding='utf-8') as f:
                json.dump(label_map, f, ensure_ascii=False, indent=2)

            print(f"✓ 最优模型已保存! 验证Acc: {val_acc:.4f}")
        else:
            patience_counter += 1
            print(f"验证Acc未提升 ({patience_counter}/{args.patience})")

            # 早停检查
            if patience_counter >= args.patience:
                print(f"\n早停触发! 验证Acc连续{args.patience}轮未提升，停止训练")
                break

    total_time = time.time() - start_time
    print("\n" + "="*60)
    print("训练完成!")
    print(f"总耗时: {total_time:.1f}s ({total_time/60:.1f}分钟)")
    print(f"最佳验证Acc: {best_val_acc:.4f}")
    print(f"最佳验证Loss: {best_val_loss:.4f}")
    print(f"模型保存路径: {output_dir}")
    print("="*60)

    # ==========================================
    # 第八步：保存训练日志
    # ==========================================
    # 保存训练历史为JSON
    log_data = {
        'config': {
            'model_name': model_name,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'lr': args.lr,
            'max_len': args.max_len,
            'freeze_bert': args.freeze_bert,
            'seed': args.seed,
            'patience': args.patience,
        },
        'best_metrics': {
            'best_val_acc': best_val_acc,
            'best_val_loss': best_val_loss,
        },
        'training_time_seconds': total_time,
        'history': history,
    }

    log_path = output_dir / 'training_log.json'
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)
    print(f"训练日志已保存: {log_path}")

    if writer is not None:
        writer.close()

    # ==========================================
    # 简单测试一下模型是否能正常加载
    # ==========================================
    print("\n验证模型加载...")
    try:
        loaded_model, loaded_config = IntentClassifier.load(output_dir, device=device)
        test_text = "我要退款"
        result = loaded_model.predict(test_text, tokenizer, device=device)
        print(f"测试预测成功! 文本: '{test_text}' → 意图: {result['intent_label']} (置信度: {result['confidence']:.4f})")
    except Exception as e:
        print(f"模型加载测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
