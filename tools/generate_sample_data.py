#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能客服系统 - 示例数据集生成工具
用于生成和扩充训练数据，包括意图分类数据、NER标注数据、FAQ问答数据

功能：
1. generate_intent_data(n_per_class=100) - 生成意图分类数据
2. generate_ner_data(n_sentences=200) - 生成NER标注数据（CoNLL格式）
3. generate_faq_data(n=100) - 扩充FAQ问答数据
4. main() - 主函数，运行生成并保存扩充数据
"""

import csv
import json
import random
import os
import re
from typing import List, Dict, Tuple

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 数据保存路径
INTENT_DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'intent_data', 'train.csv')
NER_DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'ner_data', 'train.conll')
FAQ_DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'faq_data', 'faq.json')

# 随机种子，保证可复现
random.seed(42)


def _clean_text(text: str) -> str:
    """清理文本，去除多余标点和空格"""
    text = text.strip()
    # 去除重复标点
    text = re.sub(r'([？?！!。~])+', r'\1', text)
    text = re.sub(r'[啊呀呢吧哦]+$', '', text)
    # 确保末尾有合适的标点（随机）
    if not text.endswith(('？', '?', '！', '!', '。', '…', '~')):
        if random.random() < 0.4:
            text += random.choice(['？', '?', '！', '!', '。'])
    return text


# ==================== 意图分类数据生成 ====================

# 意图类别
INTENT_LABELS = [
    'product_consult',  # 产品咨询
    'refund',           # 退款退货
    'logistics',        # 物流查询
    'price_consult',    # 价格咨询
    'transfer_human',   # 转人工
    'chat'              # 闲聊
]

# 每个意图的基础模板和同义词
INTENT_TEMPLATES = {
    'product_consult': {
        'templates': [
            '{pron}这个{product}{question}',
            '{product}怎么用',
            '介绍一下{product}',
            '{product}{attr}怎么样',
            '{product}有什么功能',
            '{pron}想问下{product}',
            '{product}的{attr}是多少',
            '这个{attr}怎么样',
            '{product}好用吗',
            '{product}可以{action}吗',
            '{product}保修期是多久',
            '{product}是正品吗',
            '请问{product}怎么使用',
        ],
        'pron': ['', '你好', '请问', '麻烦问下', '您好，请问', '不好意思问下'],
        'product': ['手机', '笔记本电脑', '蓝牙耳机', '连衣裙', '运动鞋', '这个产品', '这款商品', '这件衣服', '鞋子', '耳机', '电脑', 'T恤'],
        'question': ['怎么用', '保修期多久', '是正品吗', '有什么颜色', '尺码怎么选', '有现货吗', '能开发票吗', '防水吗', '续航怎么样', '充电要多久', '质量怎么样'],
        'attr': ['质量', '价格', '续航', '尺寸', '重量', '颜色', '材质', '功能', '配置', '保质期'],
        'action': ['水洗', '机洗', '联网', '充电', '连接蓝牙', '调节音量', '扩展存储', '快充', '开发票']
    },
    'refund': {
        'templates': [
            '{greeting}我要退款',
            '怎么申请{refund_type}',
            '{product}不好用我要{action}',
            '{refund_type}多久到账',
            '{refund_type}流程是什么',
            '{order}的{product}想{action}',
            '{reason}能{action}吗',
            '我想{action}怎么操作',
            '{time}买的能退吗',
            '{greeting}{product}有{problem}要退',
            '我要{action}{product}',
            '{refund_type}申请怎么提交',
        ],
        'greeting': ['', '你好', '请问', '麻烦问下', '您好'],
        'refund_type': ['退款', '退货', '退换货', '换货'],
        'product': ['这个东西', '手机', '耳机', '电脑', '衣服', '鞋子', '连衣裙', '商品', '包裹'],
        'action': ['退款', '退货', '退钱', '换货', '申请退款', '办理退货'],
        'order': ['我的订单', '这个订单', '刚买的', '收到的', '拍的商品'],
        'reason': ['不想要了', '拍错了', '质量有问题', '发错货了', '尺寸不合适', '颜色不对', '破损了', '坏了', '不好用'],
        'problem': ['质量问题', '破损', '瑕疵', '损坏', '故障', '发错货', '尺寸不对'],
        'time': ['昨天', '前天', '上周', '上个月', '前几天', '刚收到', '7天内', '超过7天']
    },
    'logistics': {
        'templates': [
            '{greeting}我的快递到哪了',
            '怎么查{logistics}',
            '{order}什么时候发货',
            '快递几天能到{location}',
            '帮我查下{logistics}',
            '为什么还不发货',
            '{logistics}怎么不更新',
            '{greeting}显示签收但我没收到',
            '可以改地址吗',
            '发什么快递啊',
            '{time}能到吗',
            '{greeting}包裹{problem}',
            '多久能收到货',
            '什么时候开始派送',
        ],
        'greeting': ['', '你好', '请问', '麻烦问下', '您好'],
        'logistics': ['物流', '快递', '物流信息', '包裹', '订单物流', '快递信息'],
        'order': ['我的订单', '这个订单', '昨天的订单', '刚拍的', '买的东西'],
        'location': ['', '北京', '上海', '广州', '深圳', '杭州', '成都', '武汉', '西安'],
        'time': ['明天', '今天', '后天', '周末', '下周', '月底', '大后天'],
        'problem': ['卡住了', '丢了', '损坏了', '异常', '一直不更新', '显示签收没收到']
    },
    'price_consult': {
        'templates': [
            '这个{product}多少钱',
            '价格能{action}吗',
            '有{discount}吗',
            '什么时候有{event}',
            '现在买划算吗',
            '{greeting}便宜点呗',
            '最低价多少',
            '有{coupon}吗',
            '{event}会更便宜吗',
            '买{num}件有优惠吗',
            '{member}有优惠吗',
            '{greeting}这价格有点{adj}',
            '到手价是多少',
            '可以用{coupon}吗',
        ],
        'greeting': ['', '你好', '请问', '老板', '亲', '您好'],
        'product': ['', '手机', '电脑', '耳机', '衣服', '鞋子', '东西', '商品', '连衣裙'],
        'action': ['优惠', '便宜', '打折', '少点'],
        'discount': ['折扣', '优惠', '打折', '活动价', '特价'],
        'event': ['活动', '促销', '大促', '优惠', '满减', '秒杀'],
        'coupon': ['优惠券', '满减', '红包', '券'],
        'num': ['两', '三', '多', '几'],
        'member': ['会员', '老客户', '新用户', '学生', 'VIP'],
        'adj': ['贵', '高', '不划算']
    },
    'transfer_human': {
        'templates': [
            '{greeting}转人工',
            '找人工客服',
            '我要和{who}说话',
            '人工服务',
            '让{who}来',
            '{greeting}客服呢',
            '我不要机器人',
            '给我接人工',
            '我要{action}',
            '{greeting}解决不了问题',
            '快叫人来',
            '人工客服在哪',
            '怎么转人工服务',
        ],
        'greeting': ['', '你好', '喂', '哎', '我说'],
        'who': ['人', '真人', '活人', '人工', '客服'],
        'action': ['投诉', '反馈', '找人工', '找客服', '打电话', '维权']
    },
    'chat': {
        'templates': [
            '{greeting}',
            '{thanks}',
            '{bye}',
            '{laugh}',
            '{reply}',
        ],
        'greeting': ['你好', '您好', '嗨', '哈喽', '在吗', '你好呀', '早上好', '晚上好', '中午好'],
        'thanks': ['谢谢', '多谢', '感谢', '谢谢你', '多谢啦', '谢谢哦', '辛苦啦', '麻烦你了'],
        'bye': ['再见', '拜拜', '拜', '晚安', '回头聊', '先这样'],
        'laugh': ['哈哈哈', '哈哈', '嘿嘿', '嘻嘻'],
        'reply': ['好的', '嗯嗯', '好的呢', '知道了', '明白', 'OK', '行', '可以', '没问题', '好滴', '好嘞', '哦', '嗯', '对', '是的', '没错']
    }
}


def generate_intent_data(n_per_class: int = 100) -> List[Tuple[str, str]]:
    """
    生成意图分类训练数据，通过模板填充、同义词替换、随机添加语气词等方式
    
    Args:
        n_per_class: 每个类别生成的样本数量
        
    Returns:
        包含(text, label)元组的列表
    """
    data = []
    
    for label in INTENT_LABELS:
        config = INTENT_TEMPLATES[label]
        templates = config['templates']
        slot_keys = [k for k in config.keys() if k != 'templates']
        
        for _ in range(n_per_class):
            template = random.choice(templates)
            text = template
            
            # 填充模板槽位
            for key in slot_keys:
                placeholder = '{' + key + '}'
                while placeholder in text:
                    value = random.choice(config[key])
                    text = text.replace(placeholder, value, 1)
            
            # 随机添加语气词（30%概率）
            if random.random() < 0.3 and label != 'chat':
                particles = ['啊', '呀', '呢', '吧', '哦', '哈']
                if not text.endswith(('？', '?', '！', '!', '。')):
                    text += random.choice(particles)
            
            # 清理文本
            text = _clean_text(text)
            
            if text and len(text) > 0:
                data.append((text, label))
    
    random.shuffle(data)
    return data


def save_intent_data(data: List[Tuple[str, str]], filepath: str = INTENT_DATA_PATH):
    """
    保存意图数据到CSV文件，会合并已有数据并去重
    
    Args:
        data: (text, label)元组列表
        filepath: 保存路径
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    existing_data = []
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                if len(row) >= 2:
                    existing_data.append((row[0], row[1]))
    
    existing_texts = {text for text, _ in existing_data}
    new_data = [(text, label) for text, label in data if text not in existing_texts]
    all_data = existing_data + new_data
    
    with open(filepath, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['text', 'intent_label'])
        for text, label in all_data:
            writer.writerow([text, label])
    
    print(f'意图数据已保存到 {filepath}')
    print(f'原有 {len(existing_data)} 条，新增 {len(new_data)} 条，共 {len(all_data)} 条')


# ==================== NER数据生成 ====================

# NER实体类型和取值池
NER_ENTITIES = {
    'order_id': [
        '123456789012', '987654321098', 'DD20240001', 'DD20241234',
        'ABC12345', 'ORD20240001', 'TEST2024001', 'SP2024001',
        '20240728001', '111222333444', '555666777888', '999888777666',
        'ORDER001', 'X202407001', 'A1B2C3D4', 'CN20240728',
        'ORD20240728', '20240001', '777888999000', 'AB20240728001'
    ],
    'product': [
        '手机', '笔记本电脑', '蓝牙耳机', '连衣裙', '运动鞋',
        'T恤', '外套', '裤子', '护肤品', '洗面奶',
        '面膜', '水杯', '背包', '键盘', '鼠标',
        '手表', '项链', '戒指', '书', '零食',
        '平板', '显示器', '耳机', '衣服', '鞋子'
    ],
    'time': [
        '今天', '明天', '后天', '大后天', '昨天', '前天',
        '上周', '这周', '下周', '上个月', '这个月', '下个月',
        '周一', '周二', '周三', '周四', '周五', '周六', '周日',
        '周末', '工作日', '上午', '下午', '晚上', '中午', '凌晨',
        '7月28号', '7月29日', '8月1号', '1号', '15号', '30号',
        '三天后', '一周后', '半个月后', '一个月后', '半年内',
        '去年', '今年', '明年', '双十一', '618', '国庆', '春节',
        '劳动节', '清明节', '中秋节', '元旦', '4点', '5点', '8点'
    ],
    'amount': [
        '99元', '199元', '299元', '399元', '599元', '999元',
        '1999元', '2999元', '99块', '199块', '299块',
        '一百多', '两百多', '三百多', '五百多', '一千多',
        '299.9元', '59.9元', '19.9元', '9.9元',
        '几十块', '一百块', '两百块', '五百块',
        '全额', '一半', '50元', '20元', '12元运费',
        '3999元', '4999元', '9999元', '88元', '66元'
    ],
    'issue': [
        '质量问题', '发错货', '损坏', '破损', '瑕疵',
        '不想要了', '尺寸不对', '颜色不对', '大小不合适',
        '开胶', '有破洞', '有杂音', '信号不好', '按键失灵',
        '不充电', '开不了机', '噪音大', '褪色', '起球',
        '过敏', '味道大', '做工粗糙', '电池不耐用',
        '物流一直不更新', '显示签收没收到', '丢件', '快递异常',
        '鞋底开胶', '面料太差', '键盘失灵', '散热不好', '麦克风坏了'
    ]
}

# NER句子模板：(模板字符串, 槽位类型列表)
NER_TEMPLATES = [
    ('我的订单{order_id}什么时候发货', ['order_id']),
    ('订单{order_id}的快递到哪了', ['order_id']),
    ('我买的{product}什么时候能到', ['product']),
    ('这个{product}多少钱', ['product']),
    ('我要退款{amount}', ['amount']),
    ('{time}能发货吗', ['time']),
    ('订单{order_id}存在{issue}', ['order_id', 'issue']),
    ('{time}能送到吗', ['time']),
    ('{time}退款我{amount}', ['time', 'amount']),
    ('我的{product}发错货了', ['product']),
    ('订单{order_id}{issue}了', ['order_id', 'issue']),
    ('这款{product}什么时候发货', ['product']),
    ('{time}下午能到吗', ['time']),
    ('我要退{product}{amount}', ['product', 'amount']),
    ('{time}买的东西还没到', ['time']),
    ('帮我查下订单{order_id}的物流', ['order_id']),
    ('{amount}的东西运费多少', ['amount']),
    ('{time}了还没收到货', ['time']),
    ('我买的{product}有{issue}', ['product', 'issue']),
    ('订单{order_id}价值{amount}', ['order_id', 'amount']),
    ('{time}上午发货可以吗', ['time']),
    ('这款{product}续航怎么样', ['product']),
    ('我的包裹{issue}怎么办', ['issue']),
    ('退{amount}给我', ['amount']),
    ('{product}码数不合适想换', ['product']),
    ('{product}有{issue}要退货', ['product', 'issue']),
    ('价格是{amount}吗', ['amount']),
    ('我的{product}{issue}了', ['product', 'issue']),
    ('{time}能送到家吗', ['time']),
    ('我付了{amount}怎么还没发货', ['amount']),
    ('订单{order_id}什么时候退款', ['order_id']),
    ('{product}保修多久', ['product']),
    ('{time}有优惠活动吗', ['time']),
    ('{amount}太贵了便宜点', ['amount']),
    ('{product}是正品吗', ['product']),
    ('退款金额是{amount}吗', ['amount']),
    ('{time}能开发票吗', ['time']),
    ('{product}有现货吗', ['product']),
    ('订单{order_id}物流异常', ['order_id']),
    ('{time}之前一定要送到', ['time']),
    ('{product}怎么使用', ['product']),
    ('一共{amount}对吗', ['amount']),
    ('{issue}可以换货吗', ['issue']),
    ('{time}下午到货可以吗', ['time']),
    ('{product}质量怎么样', ['product']),
    ('{issue}运费谁承担', ['issue']),
    ('{time}发货可以吗', ['time']),
    ('{product}可以水洗吗', ['product']),
    ('{issue}能全额退款吗', ['issue']),
    ('{product}尺码怎么选', ['product']),
    ('{amount}包括运费吗', ['amount']),
    ('订单{order_id}{time}下的单', ['order_id', 'time']),
    ('{product}有什么颜色', ['product']),
    ('退款{amount}什么时候到账', ['amount']),
    ('{product}发错了要换货', ['product']),
    ('{time}客服在吗', ['time']),
    ('{product}能连蓝牙吗', ['product']),
    ('{amount}用优惠券后多少', ['amount']),
    ('{time}前下单有优惠', ['time']),
    ('{issue}多久能解决', ['issue']),
    ('{product}防水吗', ['product']),
    ('{amount}是到手价吗', ['amount']),
    ('{time}统一发货', ['time']),
]


def _bio_annotate(text: str, entities: Dict[str, str]) -> List[Tuple[str, str]]:
    """
    对文本进行BIO标注（内部函数）
    
    Args:
        text: 原始文本
        entities: 实体字典 {entity_type: entity_value}
        
    Returns:
        (char, tag)列表
    """
    tags = ['O'] * len(text)
    
    for entity_type, entity_value in entities.items():
        start_idx = text.find(entity_value)
        if start_idx != -1:
            end_idx = start_idx + len(entity_value)
            tags[start_idx] = f'B-{entity_type}'
            for i in range(start_idx + 1, end_idx):
                tags[i] = f'I-{entity_type}'
    
    return list(zip(text, tags))


def generate_ner_data(n_sentences: int = 200) -> List[List[Tuple[str, str]]]:
    """
    生成NER训练数据，基于模板填充实体值
    
    Args:
        n_sentences: 生成的句子数量
        
    Returns:
        标注好的句子列表，每个句子是(char, tag)元组列表
    """
    data = []
    used_texts = set()
    
    attempts = 0
    while len(data) < n_sentences and attempts < n_sentences * 3:
        attempts += 1
        template, slot_types = random.choice(NER_TEMPLATES)
        entities = {}
        text = template
        
        for slot_type in slot_types:
            placeholder = '{' + slot_type + '}'
            value = random.choice(NER_ENTITIES[slot_type])
            while value in entities.values():
                value = random.choice(NER_ENTITIES[slot_type])
            entities[slot_type] = value
            text = text.replace(placeholder, value, 1)
        
        if text in used_texts:
            continue
        used_texts.add(text)
        
        annotated = _bio_annotate(text, entities)
        data.append(annotated)
    
    return data


def save_ner_data(data: List[List[Tuple[str, str]]], filepath: str = NER_DATA_PATH):
    """
    保存NER数据到CoNLL格式文件
    
    Args:
        data: 标注好的句子列表
        filepath: 保存路径
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    existing_sentences = []
    existing_texts = set()
    if os.path.exists(filepath):
        current_sentence = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.rstrip('\n')
                if line.strip():
                    parts = line.split()
                    if len(parts) >= 2:
                        current_sentence.append((parts[0], parts[1]))
                else:
                    if current_sentence:
                        sent_text = ''.join([c for c, t in current_sentence])
                        existing_texts.add(sent_text)
                        existing_sentences.append(current_sentence)
                        current_sentence = []
            if current_sentence:
                sent_text = ''.join([c for c, t in current_sentence])
                existing_texts.add(sent_text)
                existing_sentences.append(current_sentence)
    
    new_sentences = []
    for sent in data:
        sent_text = ''.join([c for c, t in sent])
        if sent_text not in existing_texts:
            new_sentences.append(sent)
    
    all_sentences = existing_sentences + new_sentences
    
    with open(filepath, 'w', encoding='utf-8') as f:
        for sentence in all_sentences:
            for char, tag in sentence:
                f.write(f'{char} {tag}\n')
            f.write('\n')
    
    print(f'NER数据已保存到 {filepath}')
    print(f'原有 {len(existing_sentences)} 句，新增 {len(new_sentences)} 句，共 {len(all_sentences)} 句')


# ==================== FAQ数据生成 ====================

# FAQ同义改写规则
FAQ_REWRITE_PATTERNS = [
    ('如何', '怎么'),
    ('怎么', '如何'),
    ('吗？', '？'),
    ('？', '吗？'),
    ('我要', '想'),
    ('想', '我要'),
    ('请问', ''),
    ('麻烦问下', ''),
    ('你好，', ''),
    ('您好，', ''),
    ('能', '可以'),
    ('可以', '能'),
    ('多久', '多长时间'),
    ('多长时间', '多久'),
    ('啥时候', '什么时候'),
    ('为什么', '为啥'),
]


def generate_faq_data(n: int = 100) -> List[Dict]:
    """
    通过同义改写扩充FAQ数据
    
    Args:
        n: 生成的新FAQ数量
        
    Returns:
        新生成的FAQ列表
    """
    existing_faqs = []
    if os.path.exists(FAQ_DATA_PATH):
        with open(FAQ_DATA_PATH, 'r', encoding='utf-8') as f:
            existing_faqs = json.load(f)
    
    if not existing_faqs:
        print('警告: 没有找到现有FAQ数据，请先创建基础FAQ')
        return []
    
    categories = ['产品咨询', '售后服务', '物流查询', '价格优惠', '联系我们']
    max_id = 0
    for faq in existing_faqs:
        try:
            idx = int(faq['id'].split('_')[1])
            if idx > max_id:
                max_id = idx
        except (IndexError, ValueError):
            pass
    
    new_faqs = []
    existing_questions = {faq['question'] for faq in existing_faqs}
    attempts = 0
    
    while len(new_faqs) < n and attempts < n * 5:
        attempts += 1
        base_faq = random.choice(existing_faqs)
        question = base_faq['question']
        
        num_rewrites = random.randint(1, 2)
        for _ in range(num_rewrites):
            old, new = random.choice(FAQ_REWRITE_PATTERNS)
            if old in question and random.random() < 0.6:
                question = question.replace(old, new, 1)
        
        if random.random() < 0.3:
            prefixes = ['请问', '你好，', '您好，', '麻烦问下', '想问下', '']
            prefix = random.choice(prefixes)
            if prefix and not question.startswith(prefix):
                question = prefix + question
        
        if question in existing_questions or question in [f['question'] for f in new_faqs]:
            continue
        
        base_keywords = set(base_faq.get('keywords', []))
        extra_keywords = {'退款', '退货', '发货', '物流', '快递', '优惠券', '价格', '客服'}
        matched_keywords = [w for w in extra_keywords if w in question]
        keywords = list(base_keywords.union(matched_keywords))[:5]
        
        new_faq = {
            'id': f'faq_{max_id + len(new_faqs) + 1:03d}',
            'question': question,
            'answer': base_faq['answer'],
            'category': base_faq.get('category', random.choice(categories)),
            'keywords': keywords
        }
        new_faqs.append(new_faq)
    
    return new_faqs


def save_faq_data(new_faqs: List[Dict], filepath: str = FAQ_DATA_PATH):
    """
    保存FAQ数据到JSON文件
    
    Args:
        new_faqs: 新生成的FAQ列表
        filepath: 保存路径
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    existing_faqs = []
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            existing_faqs = json.load(f)
    
    existing_questions = {faq['question'] for faq in existing_faqs}
    unique_new = [faq for faq in new_faqs if faq['question'] not in existing_questions]
    all_faqs = existing_faqs + unique_new
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(all_faqs, f, ensure_ascii=False, indent=2)
    
    print(f'FAQ数据已保存到 {filepath}')
    print(f'原有 {len(existing_faqs)} 条，新增 {len(unique_new)} 条，共 {len(all_faqs)} 条')


# ==================== 主函数 ====================

def main():
    """
    主函数：生成并保存所有扩充训练数据
    默认每个类别生成50条意图数据、100句NER数据、50条FAQ
    """
    print('=' * 60)
    print('智能客服系统 - 训练数据生成工具')
    print('=' * 60)
    
    print('\n[1/3] 生成意图分类数据...')
    intent_data = generate_intent_data(n_per_class=50)
    save_intent_data(intent_data)
    
    print('\n[2/3] 生成NER标注数据...')
    ner_data = generate_ner_data(n_sentences=100)
    save_ner_data(ner_data)
    
    print('\n[3/3] 扩充FAQ问答数据...')
    faq_data = generate_faq_data(n=50)
    save_faq_data(faq_data)
    
    print('\n' + '=' * 60)
    print('数据生成完成！')
    print('=' * 60)


if __name__ == '__main__':
    main()
