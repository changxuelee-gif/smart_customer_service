#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FAQ向量索引构建脚本
==================

本脚本用于构建FAQ知识库的向量检索索引，包括FAISS向量索引和BM25关键词索引。
构建完成后，检索服务可以通过语义相似度快速匹配用户问题到最合适的FAQ答案。

使用示例:
    # 使用默认路径构建索引
    python tools/build_index.py

    # 指定FAQ文件和索引目录
    python tools/build_index.py \\
        --faq_file data/faq_data/faq.json \\
        --index_dir vector_db \\
        --batch_size 32

功能说明:
    - 加载faq.json中的FAQ数据
    - 使用text2vec模型将问题转换为向量
    - 构建FAISS向量索引（内积=余弦相似度）
    - 构建BM25关键词索引
    - 保存索引到本地文件，供检索服务加载
    - 打印构建进度和统计信息

索引构建流程:
    1. 清空已有索引（如果有）
    2. 批量添加FAQ条目
    3. 对所有问题文本进行向量化
    4. 构建FAISS索引并添加所有向量
    5. 分词并构建BM25索引
    6. 保存索引到磁盘（faiss.index + metadata.json）
"""

import sys
from pathlib import Path

# 将项目根目录添加到sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import time
from typing import List, Dict

from service.retrieval_service import RetrievalService
from utils.config import get_config


def load_faq_data(faq_path: Path) -> List[Dict]:
    """
    加载FAQ JSON数据

    FAQ数据格式说明:
    [
        {
            "id": "faq_001",           # FAQ唯一ID（可选，不提供会自动生成）
            "question": "如何申请退款？", # 问题文本（必填）
            "answer": "您可以在订单...",  # 答案文本（必填）
            "category": "售后服务",      # 分类（可选）
            "keywords": ["退款", "申请"]  # 关键词列表（可选）
        },
        ...
    ]

    Args:
        faq_path: FAQ JSON文件路径

    Returns:
        FAQ条目列表
    """
    if not faq_path.exists():
        raise FileNotFoundError(f"FAQ数据文件不存在: {faq_path}")

    print(f"正在加载FAQ数据: {faq_path}")
    with open(faq_path, 'r', encoding='utf-8') as f:
        faq_list = json.load(f)

    if not isinstance(faq_list, list):
        raise ValueError("FAQ数据格式错误：根元素应为列表")

    print(f"加载完成，共{len(faq_list)}条FAQ")

    # 数据校验
    valid_faqs = []
    for i, faq in enumerate(faq_list):
        if not isinstance(faq, dict):
            print(f"警告: 第{i+1}条数据格式错误，跳过")
            continue
        if 'question' not in faq or not faq['question'].strip():
            print(f"警告: 第{i+1}条数据缺少question字段或为空，跳过")
            continue
        if 'answer' not in faq or not faq['answer'].strip():
            print(f"警告: 第{i+1}条数据缺少answer字段或为空，跳过")
            continue
        valid_faqs.append(faq)

    if len(valid_faqs) < len(faq_list):
        print(f"过滤无效数据后剩余{len(valid_faqs)}条有效FAQ")

    return valid_faqs


def main():
    """主函数"""
    # 加载配置
    config = get_config()

    # ==========================================
    # 第一步：解析命令行参数
    # ==========================================
    parser = argparse.ArgumentParser(
        description='FAQ向量索引构建脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        '--faq_file', '--faq-file',
        type=str,
        default=str(PROJECT_ROOT / config.get('paths.faq_data_dir', 'data/faq_data') / 'faq.json'),
        help='FAQ数据JSON文件路径'
    )
    parser.add_argument(
        '--index_dir', '--index-dir',
        type=str,
        default=str(PROJECT_ROOT / config.get('paths.vector_db_dir', 'vector_db')),
        help='索引保存目录（注意：此参数用于说明，实际索引路径由service自动管理）'
    )
    parser.add_argument(
        '--batch_size', '--batch-size',
        type=int,
        default=config.get('model.batch_size', 32),
        help='向量化批次大小'
    )

    args = parser.parse_args()

    faq_path = Path(args.faq_file)
    index_dir = Path(args.index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    print("="*60)
    print("FAQ向量索引构建工具")
    print("="*60)
    print(f"FAQ文件: {faq_path}")
    print(f"索引目录: {index_dir}")
    print(f"批次大小: {args.batch_size}")
    print()

    # ==========================================
    # 第二步：加载FAQ数据
    # ==========================================
    faq_list = load_faq_data(faq_path)

    if len(faq_list) == 0:
        print("错误: 没有有效的FAQ数据，无法构建索引")
        sys.exit(1)

    # 统计分类分布
    category_dist = {}
    for faq in faq_list:
        cat = faq.get('category', '未分类') or '未分类'
        category_dist[cat] = category_dist.get(cat, 0) + 1

    print("\nFAQ分类分布:")
    for cat, count in sorted(category_dist.items(), key=lambda x: -x[1]):
        print(f"  - {cat}: {count}条")

    # ==========================================
    # 第三步：初始化检索服务
    # ==========================================
    print("\n" + "-"*60)
    print("初始化检索服务...")
    print("-"*60)

    start_time = time.time()

    # 获取RetrievalService单例
    # 注意：初始化时会自动加载向量模型，如果是第一次运行会自动下载模型
    service = RetrievalService.get_instance()

    init_time = time.time() - start_time
    print(f"检索服务初始化完成，耗时: {init_time:.1f}s")

    # ==========================================
    # 第四步：清空已有数据
    # ==========================================
    print("\n" + "-"*60)
    print("清空已有索引数据...")
    print("-"*60)

    existing_count = len(service.faqs)
    if existing_count > 0:
        print(f"检测到已有{existing_count}条FAQ，正在清空...")
        service.clear_all()
        print("清空完成")
    else:
        print("索引为空，无需清空")

    # ==========================================
    # 第五步：添加所有FAQ
    # ==========================================
    print("\n" + "-"*60)
    print(f"开始添加{len(faq_list)}条FAQ...")
    print("-"*60)

    add_start = time.time()
    added_count = 0
    failed_count = 0

    # 使用tqdm显示进度
    from tqdm import tqdm
    for faq in tqdm(faq_list, desc="添加FAQ"):
        try:
            service.add_faq(
                question=faq.get('question', ''),
                answer=faq.get('answer', ''),
                category=faq.get('category', ''),
                keywords=faq.get('keywords', []),
            )
            added_count += 1
        except Exception as e:
            failed_count += 1
            print(f"警告: 添加FAQ失败: {faq.get('question', '')[:30]}... 错误: {e}")

    add_time = time.time() - add_start
    print(f"FAQ添加完成: 成功{added_count}条，失败{failed_count}条，耗时: {add_time:.1f}s")

    if added_count == 0:
        print("错误: 没有成功添加任何FAQ，无法构建索引")
        sys.exit(1)

    # ==========================================
    # 第六步：构建索引（向量化 + FAISS + BM25）
    # ==========================================
    print("\n" + "-"*60)
    print("开始构建索引...")
    print("-"*60)
    print("步骤1: 对问题文本进行向量化...")
    print("步骤2: 构建FAISS向量索引...")
    print("步骤3: 分词并构建BM25关键词索引...")

    build_start = time.time()

    # build_index()会完成：向量化 → FAISS索引构建 → BM25索引构建
    service.build_index()

    build_time = time.time() - build_start
    print(f"索引构建完成，耗时: {build_time:.1f}s")

    # ==========================================
    # 第七步：保存索引到磁盘
    # ==========================================
    print("\n" + "-"*60)
    print("保存索引到磁盘...")
    print("-"*60)

    save_start = time.time()
    save_success = service.save_index()
    save_time = time.time() - save_start

    if save_success:
        print(f"索引保存成功，耗时: {save_time:.1f}s")
        index_path = service.vector_db_path / "faiss.index"
        metadata_path = service.vector_db_path / "metadata.json"
        print(f"FAISS索引文件: {index_path}")
        print(f"元数据文件: {metadata_path}")
        if index_path.exists():
            index_size_mb = index_path.stat().st_size / (1024 * 1024)
            print(f"FAISS索引大小: {index_size_mb:.2f} MB")
    else:
        print("错误: 索引保存失败!")
        sys.exit(1)

    # ==========================================
    # 第八步：打印统计信息
    # ==========================================
    total_time = time.time() - start_time
    stats = service.get_stats()

    print("\n" + "="*60)
    print("索引构建完成!")
    print("="*60)
    print(f"总耗时: {total_time:.1f}s ({total_time/60:.1f}分钟)")
    print(f"  - 服务初始化: {init_time:.1f}s")
    print(f"  - 添加FAQ: {add_time:.1f}s")
    print(f"  - 构建索引: {build_time:.1f}s")
    print(f"  - 保存索引: {save_time:.1f}s")
    print()
    print("索引统计:")
    print(f"  - FAQ总条数: {stats['total_count']}")
    print(f"  - 向量维度: {stats['vector_dim']}")
    print(f"  - FAISS索引大小: {stats['faiss_index_size']}个向量")
    print(f"  - BM25语料库大小: {stats['bm25_corpus_size']}")
    print(f"  - 索引状态: {stats['index_status']}")
    print(f"  - 索引路径: {stats['vector_db_path']}")
    print()
    print("分类分布:")
    for cat, count in sorted(stats['category_distribution'].items(), key=lambda x: -x[1]):
        print(f"  - {cat}: {count}条")

    # ==========================================
    # 第九步：简单测试检索
    # ==========================================
    print("\n" + "-"*60)
    print("简单检索测试...")
    print("-"*60)

    test_queries = [
        "如何申请退款？",
        "快递几天能到？",
        "这个商品有什么功能？",
        "怎么联系人工客服？",
    ]

    for query in test_queries:
        results = service.search(query, top_k=2)
        print(f"\n查询: '{query}'")
        if results:
            for i, r in enumerate(results, 1):
                print(f"  {i}. [{r['category']}] {r['question']}")
                print(f"     相似度: {r['score']:.4f} (向量:{r['vector_score']:.4f}, BM25:{r['bm25_score']:.4f})")
        else:
            print("  无结果")

    print("\n" + "="*60)
    print("索引构建全部完成!")
    print("现在可以启动API服务使用检索功能了。")
    print("="*60)


if __name__ == '__main__':
    main()
