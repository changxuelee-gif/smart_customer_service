# 🤖 基于BERT+FAISS企业级智能客服问答系统

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg?logo=pytorch)
![Flask](https://img.shields.io/badge/Flask-2.3+-green.svg?logo=flask)
![Transformers](https://img.shields.io/badge/Transformers-4.35+-yellow.svg)
![License](https://img.shields.io/badge/License-MIT-purple.svg)
![Version](https://img.shields.io/badge/Version-v1.0.0-orange.svg)

**开箱即用 | 中文注释 | 适合毕设 | 企业级架构**

```bash
# 🚀 一句话快速启动
pip install -r requirements.txt && python app.py
```

</div>

---

## 📖 项目简介

本项目是一个基于深度学习技术的企业级智能客服问答系统，整合了BERT意图识别、BERT-CRF命名实体识别、Sentence-BERT+FAISS向量检索、多轮对话状态跟踪等NLP核心技术，提供完整的Flask RESTful API接口和Web管理后台。

项目采用多级降级策略设计，即使没有GPU也能快速运行（规则+BM25模式），下载BERT模型后自动切换到深度学习模式，是毕业设计、中小企业客服系统搭建、NLP学习的理想选择。

### ✨ 功能特性

- 🧠 **BERT意图识别** - 基于BERT微调的6类客服意图分类（咨询/售后/物流/价格/投诉/闲聊）
- 🏷️ **BERT-CRF实体提取** - 精准提取订单号、产品名称、时间、金额、问题类型等关键实体
- 🔍 **Sentence-BERT+FAISS向量检索** - 语义向量检索混合BM25关键词检索，双重保障召回率
- 💬 **多轮对话状态跟踪(DST)** - 智能槽位继承、缺失信息追问、人工转接机制
- 🌐 **Flask RESTful API** - 完整的API接口设计，统一返回格式，支持跨域
- 🖥️ **Web管理后台** - 对话演示、知识库管理、模型监控、对话记录、接口测试一站式管理
- ⚡ **开箱即用** - 多级降级策略设计，无需GPU也能运行，首次启动自动下载模型
- 📚 **中文详细注释** - 代码注释详尽，架构清晰，适合毕设和NLP入门学习

### 🎯 适用场景

- 🎓 **毕业设计** - 完整的工程化实现，涵盖NLP多个核心方向
- 🏢 **中小企业客服** - 可直接部署使用，支持自定义FAQ知识库
- 📖 **NLP学习** - 从模型训练到部署全流程，中文注释友好
- 🔧 **二次开发** - 模块化设计，易于扩展新功能

### 🛠️ 技术栈

| 层级 | 技术选型 | 说明 |
|------|---------|------|
| **深度学习框架** | PyTorch 2.0+ | 模型训练与推理 |
| **预训练模型** | Transformers 4.35+ | BERT、Sentence-BERT |
| **序列标注** | pytorch-crf 0.7+ | CRF层用于NER |
| **向量检索** | FAISS 1.7+ | 高效相似向量检索 |
| **关键词检索** | rank-bm25 0.2+ | BM25关键词匹配 |
| **中文分词** | jieba 0.42+ | 中文分词处理 |
| **Web框架** | Flask 2.3+ | 轻量级Web服务 |
| **跨域支持** | flask-cors 4.0+ | API跨域访问 |
| **数据处理** | pandas + numpy + scikit-learn | 数据处理与评估 |
| **配置管理** | PyYAML 6.0+ | YAML配置文件 |
| **训练可视化** | TensorBoard 2.14+ | 训练过程可视化 |

---

## 🏗️ 系统架构

### 📊 架构图

```mermaid
graph TD
    User[用户/企业微信/钉钉] -->|HTTP请求| Flask[Flask Web Server]
    Flask -->|路由分发| API[API路由层]
    API --> Answer[AnswerService 答案聚合服务]
    
    Answer --> Intent[IntentService 意图识别]
    Answer --> NER[NERService 实体提取]
    Answer --> Retrieval[RetrievalService 检索服务]
    Answer --> Dialog[DialogService 对话状态管理]
    
    Intent -->|BERT微调模型| IntentModel[意图识别模型<br/>saved_models/intent/]
    NER -->|BERT+CRF| NERModel[实体提取模型<br/>saved_models/ner/]
    Retrieval -->|Sentence-BERT| VecModel[句向量模型<br/>shibing624/text2vec-base-chinese]
    Retrieval -->|FAISS索引| FAISS[(FAISS向量库<br/>vector_db/)]
    Retrieval -->|BM25| BM25[BM25关键词索引]
    Retrieval -->|JSON存储| FAQ[(FAQ知识库<br/>data/faq_data/faq.json)]
    Dialog -->|会话管理| Sessions[(会话历史<br/>内存/JSON存储)]
    
    style Flask fill:#4CAF50,color:#fff
    style Answer fill:#2196F3,color:#fff
    style Intent fill:#FF9800,color:#fff
    style NER fill:#FF9800,color:#fff
    style Retrieval fill:#FF9800,color:#fff
    style Dialog fill:#FF9800,color:#fff
```

### 📁 目录结构说明

```
smart_customer_service/
├── 📄 app.py                    # 应用主入口（启动文件）
├── 📄 __init__.py              # 包初始化，版本号定义
├── 📄 requirements.txt         # Python依赖列表
├── 📄 README.md               # 项目说明文档（本文件）
├── 📄 .gitignore              # Git忽略配置
│
├── 📁 api/                     # Flask API路由层
│   ├── __init__.py            # Flask应用工厂，注册蓝图
│   ├── routes_chat.py         # 聊天相关接口（单轮/多轮/历史）
│   ├── routes_kb.py           # 知识库管理接口（CRUD/导入/建索引）
│   ├── routes_model.py        # 模型管理接口（状态/重载）
│   └── routes_admin.py        # 管理后台页面路由
│
├── 📁 service/                 # 业务逻辑服务层（核心）
│   ├── __init__.py
│   ├── answer_service.py      # 答案聚合服务（核心调度器）
│   ├── intent_service.py      # 意图识别服务（BERT分类）
│   ├── ner_service.py         # 实体提取服务（BERT+CRF）
│   ├── retrieval_service.py   # 检索服务（FAISS+BM25混合）
│   └── dialog_service.py      # 对话状态跟踪服务（DST）
│
├── 📁 models/                  # 深度学习模型定义
│   ├── __init__.py
│   ├── bert_intent.py         # BERT意图分类模型定义
│   ├── bert_ner.py            # BERT+CRF实体识别模型定义
│   └── text2vec.py            # 句向量模型封装
│
├── 📁 utils/                   # 工具函数模块
│   ├── __init__.py
│   ├── config.py              # YAML配置加载器
│   ├── logger.py              # 日志系统配置
│   ├── response.py            # 统一API响应格式
│   └── device.py              # 设备自动选择（CPU/GPU）
│
├── 📁 tools/                   # 工具脚本（训练/测试/建索引）
│   ├── __init__.py
│   ├── train_intent.py        # 意图识别模型训练脚本
│   ├── train_ner.py           # NER模型训练脚本
│   ├── build_index.py         # FAISS索引构建脚本
│   ├── generate_sample_data.py # 示例数据生成脚本
│   └── test_system.py         # 系统功能测试脚本
│
├── 📁 data/                    # 数据目录
│   ├── faq_data/              # FAQ知识库数据
│   │   └── faq.json          # 默认FAQ示例数据（85条电商客服语料）
│   ├── intent_data/           # 意图识别训练数据
│   │   └── train.csv         # 意图分类训练示例
│   ├── ner_data/              # NER训练数据
│   │   └── train.conll       # CoNLL格式NER标注示例
│   └── docs/                  # 用户上传文档目录
│
├── 📁 saved_models/            # 训练好的模型保存目录
│   ├── intent/                # 意图识别模型保存位置
│   └── ner/                   # NER模型保存位置
│
├── 📁 vector_db/               # 向量数据库目录
│   ├── metadata.json          # FAQ元数据与BM25索引
│   └── *.index                # FAISS向量索引文件（自动生成）
│
├── 📁 configs/                 # 配置文件目录
│   └── default.yaml           # 默认配置文件
│
├── 📁 web/                     # Web前端
│   ├── __init__.py
│   ├── templates/             # Jinja2模板
│   │   ├── index.html        # 首页/对话演示页
│   │   ├── base.html         # 基础模板
│   │   └── admin/            # 管理后台页面
│   │       ├── dashboard.html    # 仪表盘
│   │       ├── knowledge.html    # 知识库管理
│   │       ├── dialogs.html      # 对话记录
│   │       ├── models.html       # 模型状态
│   │       └── test.html         # 接口测试
│   └── static/                # 静态资源
│       ├── css/style.css     # 样式文件
│       ├── js/main.js        # 前端脚本
│       └── img/              # 图片资源
│
├── 📁 screenshots/             # 项目截图目录
│   ├── chat_demo.png         # 对话演示截图
│   ├── admin_dashboard.png   # 管理后台仪表盘
│   ├── knowledge_base.png    # 知识库管理
│   ├── dialog_history.png    # 对话记录
│   ├── model_status.png      # 模型状态
│   └── api_tester.png        # API测试
│
└── 📁 logs/                    # 日志目录（自动生成）
    └── YYYY-MM-DD.log        # 按日期分割的日志文件
```

---

## 📸 界面截图

### 💬 对话演示界面
![对话演示](screenshots/chat_demo.png)

### 📊 管理后台 - 仪表盘
![仪表盘](screenshots/admin_dashboard.png)

### 📚 知识库管理
![知识库管理](screenshots/knowledge_base.png)

### 📜 对话记录
![对话记录](screenshots/dialog_history.png)

### 🤖 模型状态监控
![模型状态](screenshots/model_status.png)

### 🧪 API接口测试
![API测试](screenshots/api_tester.png)

---

## 🚀 快速开始

### 💻 环境要求

| 项目 | 最低配置 | 推荐配置 |
|------|---------|---------|
| **Python版本** | Python 3.8+ | Python 3.10+ |
| **内存** | 4GB RAM | 8GB+ RAM |
| **CPU** | 任意现代CPU | 多核CPU |
| **GPU** | 无需GPU（可运行） | NVIDIA GPU (CUDA)，显存4GB+ |
| **磁盘** | 2GB可用空间 | 5GB+可用空间（用于存储模型） |
| **网络** | 需要联网下载模型 | 稳定网络连接 |

> 💡 **提示**：CPU环境完全可用！默认启动为规则+BM25模式，可正常回答问题；模型下载完成后自动切换到BERT深度学习模式。

---

### 📦 第一步：克隆/下载代码

```bash
# 方式1：Git克隆（推荐）
git clone <repository-url> smart_customer_service
cd smart_customer_service

# 方式2：直接下载ZIP解压
# 解压后进入项目目录
cd smart_customer_service
```

---

### 🔧 第二步：安装依赖

**建议使用虚拟环境（可选但推荐）：**

```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

**安装依赖包：**

```bash
pip install -r requirements.txt
```

#### ⚠️ Windows/Linux常见问题

**问题1：faiss-cpu安装失败**

```bash
# Windows用户推荐用conda安装：
conda install -c conda-forge faiss-cpu

# 或者先安装Microsoft Visual C++ Build Tools再pip安装
pip install faiss-cpu
```

**问题2：Linux安装faiss失败**

```bash
# Ubuntu/Debian先安装openblas依赖：
sudo apt-get update
sudo apt-get install libopenblas-dev
pip install faiss-cpu

# CentOS/RHEL:
sudo yum install openblas-devel
pip install faiss-cpu
```

**问题3：网络慢，pip安装超时**

```bash
# 使用国内镜像源
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

### ▶️ 第三步：一键启动

```bash
python app.py
```

启动成功后你会看到如下banner：

```
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║            🤖  智能客服系统 (Smart Customer Service)         ║
║                                                              ║
║  基于深度学习的智能客服系统                                    ║
║  支持：意图识别 | 实体提取 | FAQ检索 | 多轮对话               ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
```

---

### 🌐 第四步：访问服务

服务启动后，在浏览器中访问以下地址：

| 地址 | 说明 |
|------|------|
| http://localhost:5000/ | 🏠 首页 - 对话演示界面 |
| http://localhost:5000/admin | ⚙️ 管理后台 - 仪表盘/知识库/记录等 |
| http://localhost:5000/api/health | ❤️ API健康检查接口 |

---

### 📝 启动说明

- **默认模式**：首次启动时使用**规则+BM25演示模式**，可立即回答问题
- **模型预加载**：启动后会在后台线程尝试下载BERT模型，无需等待
- **自动切换**：模型下载并加载成功后，系统自动切换到BERT深度学习模式
- **首次启动慢**：首次启动需要下载约1GB的预训练模型，请耐心等待
- **后续启动快**：模型下载到本地缓存后，后续启动无需重新下载

> ⚠️ **注意**：如果网络不好导致模型下载失败，系统仍可正常运行（BM25模式），不会崩溃。

---

### ⚙️ 启动参数说明

```bash
# 查看帮助
python app.py --help

# 常用参数：
python app.py --host 0.0.0.0 --port 5000    # 指定监听地址和端口
python app.py --port 8080                    # 换端口启动
python app.py --debug                        # 开启调试模式（代码修改自动重启）
python app.py --no-preload                   # 禁用后台预加载，首次请求才加载模型
python app.py --host 127.0.0.1               # 只允许本地访问
```

也可以通过**环境变量**设置：

```bash
# Linux/Mac
HOST=0.0.0.0 PORT=8000 python app.py

# Windows
set HOST=0.0.0.0
set PORT=8000
python app.py
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--host` | `0.0.0.0` | 监听地址，0.0.0.0允许外部访问 |
| `--port` | `5000` | 监听端口 |
| `--debug` | `False` | 调试模式，开启后代码修改自动重启 |
| `--no-preload` | `False` | 禁用后台预加载模型 |

---

## 🖥️ Web管理后台使用说明

启动服务后访问 http://localhost:5000/admin 进入管理后台。

### 💬 对话演示页（首页 /）

- **聊天窗口**：直接与智能客服对话，支持打字发送和快捷按钮
- **调试信息**：显示意图识别结果、提取的实体、检索到的FAQ、置信度等
- **对话状态**：显示当前会话的槽位填充状态、多轮对话上下文
- **快速测试**：内置常见问题快捷按钮，一键测试

### 📊 仪表盘（Admin Dashboard）

- **统计概览**：总对话数、今日对话数、FAQ数量、模型状态
- **意图分布**：饼图展示各类用户意图的占比
- **热门问题**：展示用户最常问的TOP10问题
- **系统状态**：CPU/内存使用率、模型加载进度

### 📚 知识库管理（Knowledge Base）

- **FAQ列表**：分页展示所有FAQ条目，支持搜索和分类筛选
- **增删改查**：支持新增、编辑、删除FAQ条目
- **批量导入**：支持JSON/CSV格式批量导入FAQ
- **重建索引**：修改FAQ后点击"重建索引"更新FAISS和BM25索引
- **分类管理**：按售后/物流/产品/价格/联系我们等分类管理

### 📜 对话记录（Dialog History）

- **历史会话列表**：按时间倒序展示所有会话
- **会话详情**：点击查看完整对话上下文、意图、实体、回答等
- **搜索筛选**：按时间范围、关键词、意图类型筛选对话
- **导出功能**：支持导出对话记录为JSON/CSV格式

### 🤖 模型状态（Model Status）

- **模型加载状态**：显示意图模型、NER模型、向量模型是否已加载
- **加载进度**：显示模型下载/加载进度条
- **设备信息**：显示当前使用CPU还是GPU，CUDA版本
- **模型版本**：显示当前使用的预训练模型名称和版本
- **重载模型**：支持点击按钮热重载模型，无需重启服务

### 🧪 接口测试（API Tester）

- **在线调试**：在网页上直接测试所有API接口
- **参数构造**：可视化构造请求参数，自动生成JSON
- **响应展示**：格式化展示API返回结果，支持高亮
- **请求历史**：保存最近的测试请求，方便复用

---

## 📡 API接口文档

### 📋 统一返回格式

所有API接口统一返回JSON格式：

**成功响应：**
```json
{
  "code": 0,
  "msg": "success",
  "data": { ... }
}
```

**错误响应：**
```json
{
  "code": 40001,
  "msg": "参数错误：question不能为空",
  "data": null
}
```

### ❌ 错误码表

| 错误码 | 说明 |
|--------|------|
| 0 | 成功 |
| 40000 | 请求参数错误 |
| 40001 | 缺少必填参数 |
| 40400 | 资源不存在 |
| 50000 | 服务器内部错误 |
| 50001 | 模型未加载 |
| 50002 | 知识库索引构建失败 |

---

### 1. 健康检查

**接口说明**：检查服务是否正常运行

```
GET /api/health
```

**请求参数**：无

**返回示例：**
```json
{
  "code": 0,
  "msg": "success",
  "data": {
    "status": "ok",
    "version": "1.0.0",
    "model_loaded": true,
    "timestamp": 1720000000
  }
}
```

---

### 2. 单轮问答（无状态）

**接口说明**：发送单个问题，获取回答，不保留对话上下文

```
POST /api/chat/ask
Content-Type: application/json
```

**请求参数：**
```json
{
  "question": "如何申请退款？"
}
```

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| question | string | 是 | 用户问题 |

**返回示例：**
```json
{
  "code": 0,
  "msg": "success",
  "data": {
    "answer": "您可以在订单详情页点击'申请退款'按钮...",
    "intent": "after_sale",
    "intent_name": "售后服务",
    "confidence": 0.95,
    "entities": [],
    "faq_id": "faq_001",
    "source": "bm25"
  }
}
```

---

### 3. 多轮对话（有状态）

**接口说明**：多轮对话，自动维护会话状态和槽位继承

```
POST /api/chat/conversation
Content-Type: application/json
```

**请求参数：**
```json
{
  "message": "我的订单什么时候发货？",
  "session_id": "user_12345"
}
```

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| message | string | 是 | 用户消息 |
| session_id | string | 否 | 会话ID，不传则自动生成 |

**返回示例：**
```json
{
  "code": 0,
  "msg": "success",
  "data": {
    "answer": "请问您的订单号是多少呢？",
    "session_id": "user_12345",
    "intent": "logistics",
    "intent_name": "物流查询",
    "confidence": 0.92,
    "entities": {
      "question_type": "发货时间"
    },
    "slots": {
      "order_id": null,
      "question_type": "发货时间"
    },
    "need_more_info": true,
    "missing_slots": ["order_id"],
    "faq_id": null
  }
}
```

---

### 4. 获取对话历史

```
GET /api/chat/history/<session_id>
```

**路径参数：**
| 参数 | 类型 | 说明 |
|------|------|------|
| session_id | string | 会话ID |

**返回示例：**
```json
{
  "code": 0,
  "msg": "success",
  "data": {
    "session_id": "user_12345",
    "messages": [
      {"role": "user", "content": "你好", "time": "..."},
      {"role": "bot", "content": "您好！请问有什么可以帮您？", "time": "..."}
    ],
    "slots": {},
    "created_at": "...",
    "updated_at": "..."
  }
}
```

---

### 5. FAQ列表查询

```
GET /api/kb/faq
```

**查询参数（可选）：**
| 参数 | 类型 | 说明 |
|------|------|------|
| category | string | 按分类筛选 |
| keyword | string | 关键词搜索 |
| page | int | 页码，默认1 |
| page_size | int | 每页数量，默认20 |

**返回示例：**
```json
{
  "code": 0,
  "msg": "success",
  "data": {
    "total": 85,
    "page": 1,
    "page_size": 20,
    "items": [
      {
        "id": "faq_001",
        "question": "如何申请退款？",
        "answer": "...",
        "category": "售后服务",
        "keywords": ["退款", "申请"]
      }
    ]
  }
}
```

---

### 6. 新增FAQ

```
POST /api/kb/faq
Content-Type: application/json
```

**请求参数：**
```json
{
  "question": "你们的客服电话是多少？",
  "answer": "我们的客服热线是400-XXX-XXXX...",
  "category": "联系我们",
  "keywords": ["电话", "客服", "联系"]
}
```

---

### 7. 更新FAQ

```
PUT /api/kb/faq/<id>
Content-Type: application/json
```

**路径参数：** `id` - FAQ条目ID

**请求体：** 同新增FAQ，可只传需要更新的字段

---

### 8. 删除FAQ

```
DELETE /api/kb/faq/<id>
```

---

### 9. 批量导入FAQ

```
POST /api/kb/faq/batch
Content-Type: application/json
```

**请求参数：**
```json
{
  "faqs": [
    {
      "question": "问题1",
      "answer": "答案1",
      "category": "分类",
      "keywords": ["关键词1"]
    }
  ]
}
```

---

### 10. 重建索引

**接口说明**：添加/修改/删除FAQ后调用此接口更新向量索引

```
POST /api/kb/build_index
```

---

### 11. 知识库统计

```
GET /api/kb/stats
```

**返回示例：**
```json
{
  "code": 0,
  "msg": "success",
  "data": {
    "total_faqs": 85,
    "categories": {
      "售后服务": 25,
      "物流查询": 22,
      "产品咨询": 20,
      "价格优惠": 13,
      "联系我们": 5
    },
    "index_built": true,
    "index_mode": "bert"
  }
}
```

---

### 12. 模型状态查询

```
GET /api/model/status
```

**返回示例：**
```json
{
  "code": 0,
  "msg": "success",
  "data": {
    "intent_model_loaded": true,
    "ner_model_loaded": true,
    "vec_model_loaded": true,
    "device": "cuda:0",
    "model_name": "bert-base-chinese",
    "index_mode": "bert"
  }
}
```

---

### 13. 重载模型

```
POST /api/model/reload
```

---

## 🏋️ 模型训练指南

项目支持使用自己的数据微调意图识别和NER模型，以获得更好的效果。

### 📊 数据准备

#### 1. 意图识别数据格式（CSV）

文件路径：`data/intent_data/train.csv`

格式要求：**逗号分隔**，包含`text`和`label`两列，**无表头**

示例：
```csv
怎么申请退款,after_sale
我的订单怎么还没发货,logistics
这个商品多少钱,price
你好,chat
我要投诉,complaint
这个产品有什么功能,product
```

**6类意图标签说明：**

| 标签 | 含义 | 示例 |
|------|------|------|
| `after_sale` | 售后服务 | 退款、退货、换货 |
| `logistics` | 物流查询 | 发货、快递、配送 |
| `product` | 产品咨询 | 功能、参数、使用方法 |
| `price` | 价格优惠 | 价格、优惠、优惠券 |
| `complaint` | 投诉建议 | 投诉、反馈、差评 |
| `chat` | 闲聊问候 | 你好、谢谢、再见 |

> 💡 建议每类意图至少准备100-500条标注数据，数据越多效果越好。

---

#### 2. NER数据格式（CoNLL格式）

文件路径：`data/ner_data/train.conll`

格式要求：**每行一个字+空格+BIO标签**，句子之间用**空行**分隔

示例：
```
我 O
的 O
订 O
单 O
号 B-ORDER_ID
是 O
2 B-ORDER_ID
0 B-ORDER_ID
2 B-ORDER_ID
4 B-ORDER_ID
0 B-ORDER_ID
0 B-ORDER_ID
1 B-ORDER_ID
X B-ORDER_ID
Y B-ORDER_ID
Z B-ORDER_ID
什 O
么 O
时 O
候 O
发 B-TIME
货 O

订 O
单 B-QUESTION_TYPE
什 B-QUESTION_TYPE
么 B-QUESTION_TYPE
时 B-QUESTION_TYPE
候 B-QUESTION_TYPE
能 B-QUESTION_TYPE
到 B-QUESTION_TYPE
```

**BIO标注说明：**
- `B-X`：实体X的开始（Begin）
- `I-X`：实体X的中间/结尾（Inside）
- `O`：非实体（Outside）

**实体类型定义：**

| 实体标签 | 含义 | 示例 |
|---------|------|------|
| `ORDER_ID` | 订单号 | 2024001XYZ |
| `PRODUCT` | 产品名称 | iPhone 15、蓝牙耳机 |
| `TIME` | 时间 | 明天、3天后、下周一 |
| `AMOUNT` | 金额 | 99元、100块 |
| `QUESTION_TYPE` | 问题类型 | 发货时间、退款进度 |

---

#### 3. FAQ数据格式（JSON）

文件路径：`data/faq_data/faq.json`

格式要求：JSON数组，每个元素包含以下字段：

```json
[
  {
    "id": "faq_001",
    "question": "如何申请退款？",
    "answer": "您可以在订单详情页点击'申请退款'按钮...",
    "category": "售后服务",
    "keywords": ["退款", "申请", "退货"]
  }
]
```

| 字段 | 类型 | 说明 |
|------|------|------|
| id | string | 唯一标识 |
| question | string | 标准问题 |
| answer | string | 答案 |
| category | string | 分类 |
| keywords | array | 关键词列表（用于BM25检索） |

---

### 🎯 训练命令

#### 1. 训练意图识别模型

```bash
python tools/train_intent.py \
  --data_path data/intent_data/train.csv \
  --model_name bert-base-chinese \
  --output_dir saved_models/intent \
  --batch_size 16 \
  --epochs 10 \
  --lr 2e-5 \
  --max_len 128 \
  --device cuda
```

**参数说明：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_path` | data/intent_data/train.csv | 训练数据路径 |
| `--model_name` | bert-base-chinese | 预训练模型名称 |
| `--output_dir` | saved_models/intent | 模型保存目录 |
| `--batch_size` | 16 | 批次大小 |
| `--epochs` | 10 | 训练轮数 |
| `--lr` | 2e-5 | 学习率 |
| `--max_len` | 128 | 文本最大长度 |
| `--device` | auto | 设备：cuda/cpu/auto |
| `--val_ratio` | 0.1 | 验证集比例 |

> 💡 **CPU训练建议**：`--batch_size 8 --epochs 5`，训练时间可能较长
> 💡 **GPU训练建议**：`--batch_size 32 --epochs 15`，效果更好

---

#### 2. 训练NER模型

```bash
python tools/train_ner.py \
  --data_path data/ner_data/train.conll \
  --model_name bert-base-chinese \
  --output_dir saved_models/ner \
  --batch_size 16 \
  --epochs 15 \
  --lr 2e-5 \
  --max_len 128 \
  --device cuda
```

参数说明同意图识别训练。

---

#### 3. 构建FAISS向量索引

训练完成或修改FAQ后，需要重新构建向量索引：

```bash
python tools/build_index.py
```

或者通过API调用：`POST /api/kb/build_index`

---

### 💡 训练建议

| 环境 | batch_size | epochs | 预计训练时间（1000条数据） |
|------|-----------|--------|--------------------------|
| **CPU** | 4-8 | 3-5 | 30分钟-2小时 |
| **GPU (4GB)** | 16 | 5-10 | 5-15分钟 |
| **GPU (8GB+)** | 32-64 | 10-20 | 2-10分钟 |

### 📂 训练后模型位置

训练完成后，模型会保存在：
- 意图识别模型：`saved_models/intent/`
- NER模型：`saved_models/ner/`
- 向量索引：`vector_db/`

### 🔄 重启服务自动加载

重启服务后，系统会自动检测`saved_models/`目录下的模型，如果存在则优先加载你训练好的模型，否则使用规则+BM25兜底模式。

---

## ❓ 常见问题与报错解决方案

### 1. 🐌 模型下载慢/失败（最常见）

**问题描述**：启动后模型长时间卡在下载状态，或提示连接超时

**解决方案一：使用HuggingFace国内镜像**

在启动前设置环境变量：

```bash
# Linux/Mac
export HF_ENDPOINT=https://hf-mirror.com
python app.py

# Windows CMD
set HF_ENDPOINT=https://hf-mirror.com
python app.py

# Windows PowerShell
$env:HF_ENDPOINT = "https://hf-mirror.com"
python app.py
```

**解决方案二：手动下载模型放置**

如果自动下载一直失败，可以手动下载：

1. 访问 https://hf-mirror.com/ 或 https://huggingface.co/
2. 搜索并下载以下模型：
   - `bert-base-chinese`（BERT基础中文模型）
   - `shibing624/text2vec-base-chinese`（中文句向量模型）
3. 将模型放到HuggingFace缓存目录：
   - Windows: `C:\Users\你的用户名\.cache\huggingface\hub\`
   - Linux/Mac: `~/.cache/huggingface/hub/`
4. 重新启动服务即可

---

### 2. ❌ faiss-cpu安装失败

**问题描述**：`pip install faiss-cpu` 报错，编译失败

**解决方案：**

```bash
# Windows推荐用conda：
conda install -c conda-forge faiss-cpu

# 如果没有conda，先安装Visual Studio Build Tools：
# 1. 下载安装 https://visualstudio.microsoft.com/visual-cpp-build-tools/
# 2. 勾选"使用C++的桌面开发"
# 3. 重新 pip install faiss-cpu

# Ubuntu/Debian：
sudo apt-get update
sudo apt-get install -y libopenblas-dev g++
pip install faiss-cpu

# CentOS/RHEL：
sudo yum install -y openblas-devel gcc-c++
pip install faiss-cpu

# Mac：
brew install openblas
pip install faiss-cpu
```

---

### 3. 💥 CUDA out of memory（显存不足）

**问题描述**：启动或训练时报错 `CUDA out of memory`

**解决方案：**

```bash
# 方案1：强制使用CPU运行
python app.py --no-preload
# 然后在代码中或通过环境变量强制CPU：
export CUDA_VISIBLE_DEVICES=""
python app.py

# 方案2：训练时减小batch_size
python tools/train_intent.py --batch_size 4 --device cpu

# 方案3：关闭其他占用GPU的程序
nvidia-smi  # 查看显存占用
kill -9 <pid>  # 结束占用进程
```

---

### 4. 🔌 端口被占用

**问题描述**：启动时报错 `Address already in use` 或 `Port 5000 is in use`

**解决方案：**

```bash
# 方案1：换个端口启动（最简单）
python app.py --port 8080

# 方案2：找到并结束占用5000端口的进程
# Linux/Mac:
lsof -i :5000
kill -9 <PID>

# Windows:
netstat -ano | findstr :5000
taskkill /PID <PID> /F
```

---

### 5. 🔤 Windows下编码错误

**问题描述**：控制台输出乱码，或报错 `UnicodeEncodeError: 'gbk' codec can't encode character`

**解决方案：**

```bash
# 方案1：设置Python UTF-8编码环境变量（推荐）
# Windows CMD:
set PYTHONUTF8=1
python app.py

# Windows PowerShell:
$env:PYTHONUTF8 = "1"
python app.py

# 方案2：修改控制台代码页
chcp 65001
python app.py

# 方案3：在代码开头添加（不推荐，已处理）
# import sys
# sys.stdout.reconfigure(encoding='utf-8')
```

---

### 6. 🎯 启动后回答不准确

**问题描述**：回答不是预期的答案，或答非所问

**原因说明**：这是正常现象！默认启动是**规则+BM25演示模式**，使用的是示例数据。

**解决方案：**

1. **等待BERT模型下载完成**：观察日志，模型加载成功后会自动切换到BERT模式
2. **自定义FAQ知识库**：在管理后台添加你自己的FAQ问答对
3. **微调模型**：按照[模型训练指南](#-模型训练指南)准备你自己的标注数据，重新训练模型
4. **检查索引**：添加FAQ后记得点击"重建索引"
5. **增加训练数据**：意图和NER模型的效果与训练数据量直接相关

---

### 7. ⏳ 首次启动很慢

**问题描述**：第一次启动要等很久才能加载完成

**原因说明**：首次启动需要从HuggingFace下载约1GB的预训练模型文件

**解决方案：**

1. **耐心等待**：根据网速不同，可能需要5-30分钟
2. **设置国内镜像**：见问题1的解决方案，下载速度会快很多
3. **无需等待即可使用**：服务启动后即可访问，BM25模式立即可用，模型在后台下载
4. **后续启动很快**：模型下载到本地缓存后，后续启动几秒内完成

---

### 8. 📦 ImportError: 某某模块不存在

**问题描述**：启动报错 `ModuleNotFoundError: No module named 'xxx'`

**解决方案：**

```bash
# 方案1：确保安装了所有依赖
pip install -r requirements.txt

# 方案2：如果还是报错，单独安装缺失的包
pip install xxx  # 替换xxx为缺失的模块名

# 方案3：使用国内镜像源重新安装
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --force-reinstall

# 方案4：检查是否激活了正确的虚拟环境
# 看看pip和python是不是同一个环境
which python
which pip
# Windows:
where python
where pip
```

> 💡 **强烈建议使用虚拟环境**，避免与其他项目的依赖版本冲突。

---

### 其他常见问题

**Q: 可以用Mac M1/M2芯片运行吗？**
A: 可以！PyTorch支持MPS加速，设置 `--device mps` 即可。

**Q: 没有GPU能跑吗？**
A: 完全可以！CPU环境下运行正常，只是训练会慢一些，推理速度完全够用。

**Q: 支持多少并发？**
A: Flask开发服务器适合演示和小流量（几十QPS），生产环境建议用Gunicorn+Nginx部署。

---

## 🎛️ 调优指南

### 🎯 提升识别准确率

1. **增加训练数据**：数据量是效果的基础，每类意图建议500+条
2. **微调更多epoch**：数据量少时增加训练轮数，注意观察验证集loss防止过拟合
3. **调整置信度阈值**：在`configs/default.yaml`中修改置信度阈值，低于阈值则转人工或兜底
4. **数据增强**：同义词替换、回译、随机删减等方式扩充数据
5. **更换预训练模型**：尝试`chinese-bert-wwm-ext`、`macbert-base-chinese`等针对中文优化的模型

---

### ➕ 新增意图类别

1. **修改标签映射**：在`models/bert_intent.py`或配置文件中添加新的label_map
2. **增加训练数据**：在`data/intent_data/train.csv`中添加新类别的标注数据
3. **重新训练模型**：运行`python tools/train_intent.py`
4. **更新业务逻辑**：在`service/answer_service.py`中添加新意图对应的处理逻辑

---

### 🏷️ 自定义实体类型

1. **修改NER标签列表**：在`models/bert_ner.py`的NERConfig中添加新实体标签
2. **标注数据**：在`data/ner_data/train.conll`中按照BIO格式标注新实体
3. **重新训练NER模型**：运行`python tools/train_ner.py`
4. **更新槽位定义**：在`service/dialog_service.py`中添加新实体对应的槽位

---

### 🔍 检索效果优化

1. **增加FAQ数量**：知识库越丰富，覆盖率越高
2. **优化问题表述**：FAQ的question字段尽量写得多样化，可加入同义问法
3. **调整chunk大小**：长文档切分时调整chunk大小和overlap
4. **调整混合检索权重**：在`service/retrieval_service.py`中调整BM25和向量检索的融合权重
5. **添加Reranker**：在检索后加入交叉编码器重排序，提升top1准确率

---

### 🤖 接入大语言模型（LLM）

项目已预留LLM接入扩展点！当前检索得到相关FAQ后直接返回答案，你可以替换为LLM生成答案：

**扩展位置**：`service/answer_service.py` 中的 `_generate_answer()` 方法

**代码接入示例：**

```python
# 1. 在 answer_service.py 顶部导入
# from openai import OpenAI  # 或其他LLM SDK

def _generate_answer(self, query: str, retrieved_faq: dict, intent: str, entities: dict) -> str:
    """
    【扩展点】在这里接入大模型！
    用检索到的FAQ作为上下文，让LLM生成更自然的回答
    """
    if retrieved_faq is None:
        return self.fallback_response
    
    # 当前逻辑：直接返回FAQ答案
    # return retrieved_faq['answer']
    
    # ========== LLM接入示例 ==========
    # context = retrieved_faq['answer']
    # prompt = f"""基于以下参考资料回答用户问题。如果资料中没有答案，请说抱歉我不知道。
    # 参考资料：{context}
    # 用户问题：{query}
    # 请给出友好、专业的回答："""
    # 
    # client = OpenAI(api_key="your-key", base_url="your-url")
    # response = client.chat.completions.create(
    #     model="gpt-3.5-turbo",
    #     messages=[{"role": "user", "content": prompt}]
    # )
    # return response.choices[0].message.content
    # ========== LLM接入示例结束 ==========
    
    return retrieved_faq['answer']
```

---

## 🔧 二次开发指南

### 💬 接入企业微信/钉钉/公众号

项目提供标准RESTful API，对接其他平台非常简单：

```python
# 示例：企业微信回调处理
# 你只需要编写一个简单的转发服务：
import requests

def wecom_callback(message, from_user):
    # 调用智能客服API
    resp = requests.post("http://localhost:5000/api/chat/conversation", json={
        "message": message,
        "session_id": from_user
    })
    data = resp.json()
    return data['data']['answer']
```

钉钉、公众号、飞书等平台对接方式类似，都是调用 `/api/chat/conversation` 接口即可。

---

### 🗄️ 迁移到Milvus向量库

项目默认使用FAISS作为向量库，已标注Milvus迁移点：

**迁移位置**：`service/retrieval_service.py`

需要修改的方法：
- `_build_faiss_index()` → 替换为Milvus创建collection
- `_save_index()` → 替换为Milvus插入向量
- `_search_vector()` → 替换为Milvus查询
- `_load_index()` → 替换为Milvus连接collection

> 💡 抽象出VectorStore基类会更优雅，支持FAISS/Milvus/Chroma等多种向量库切换。

---

### 💾 接入数据库存储

当前对话历史和FAQ使用JSON文件存储，生产环境建议切换到数据库：

**扩展点**：
1. 创建`models/db.py`，使用SQLAlchemy定义数据模型：
   - FAQ模型
   - DialogSession模型
   - DialogMessage模型
2. 在`service/retrieval_service.py`中替换JSON读写为数据库操作
3. 在`service/dialog_service.py`中替换内存存储为数据库持久化

示例代码结构：
```python
# models/db.py
from flask_sqlalchemy import SQLAlchemy
db = SQLAlchemy()

class FAQ(db.Model):
    id = db.Column(db.String(50), primary_key=True)
    question = db.Column(db.Text)
    answer = db.Column(db.Text)
    category = db.Column(db.String(50))
    keywords = db.Column(db.JSON)
```

---

### 🔐 增加用户认证

在Flask中添加JWT认证很简单：

```python
# api/__init__.py 的 create_app() 中添加：
from flask import request, jsonify
import jwt

@app.before_request
def auth_middleware():
    # 管理后台和健康检查接口不需要认证
    if request.path.startswith('/admin') or request.path == '/api/health':
        return None
    
    # 其他API需要token
    token = request.headers.get('Authorization')
    if not token:
        return jsonify({"code": 401, "msg": "未授权"}), 401
    
    try:
        # 验证JWT token
        jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
    except:
        return jsonify({"code": 401, "msg": "token无效"}), 401
```

---

## 🎓 毕设答辩要点提示

### ✨ 技术亮点（重点讲）

1. **BERT微调应用**：不是简单调用API，而是真实做了下游任务微调（意图分类+序列标注），能讲清楚BERT原理、微调方法、训练tricks
2. **BERT+CRF序列标注**：NER任务中加入CRF层，理解CRF的作用（标签依赖建模），能对比纯BERT和BERT+CRF的区别
3. **混合检索策略**：向量检索（语义）+ BM25（关键词）双路召回，解决纯向量检索对专有名词不敏感的问题
4. **DST对话状态跟踪**：不是简单QA，而是有状态的多轮对话，槽位填充、缺失信息追问，理解任务型对话的流程
5. **工程化完整**：不是Notebook脚本，而是完整的工程实现：
   - 分层架构（API/Service/Model/Utils）
   - 统一返回格式
   - 日志系统
   - 配置文件管理
   - 多级降级容错
   - 延迟加载优化
   - Web管理后台

---

### 🚀 可扩展点（展示思考深度）

答辩时可以讲你对系统未来的扩展规划：

1. **大模型接入**：检索增强生成（RAG），用本项目的检索模块+LLM生成答案，解决FAQ覆盖面有限的问题
2. **知识图谱融合**：对于结构化知识（订单、物流、产品），接入知识图谱做推理问答
3. **多轮对话优化**：引入对话历史理解、指代消解、用户画像
4. **语音交互**：接入ASR/TTS，支持语音对话
5. **主动提问**：基于用户画像的主动推荐和问题预测
6. **分布式部署**：模型服务化、向量库集群、负载均衡

---

### 💡 系统创新点（差异化）

1. **多级降级开箱即用**：不同于很多开源项目一上来就要GPU、要下载几个G模型才能跑，本项目设计了规则→BM25→BERT的降级路径，无GPU也能跑，降低使用门槛
2. **混合检索策略**：向量+关键词的组合，不是只追热点用纯向量，而是结合实际效果取长补短
3. **工程规范完整**：从配置、日志、错误处理到管理后台，是一套能真正跑起来的系统，不是算法Demo
4. **中文注释详尽**：每个文件、每个函数、关键代码行都有中文注释，不仅能跑，还能学
5. **毕设友好**：默认提供电商客服示例数据，一键启动就能演示，不需要花很多时间准备数据就能看到效果

---

### 📝 答辩常见问题准备

| 问题 | 回答思路 |
|------|---------|
| 为什么选BERT不用GPT？ | BERT小、快、省资源，适合分类/NER等理解任务；GPT贵、慢，适合生成；本项目是任务型客服，理解+检索更合适 |
| 为什么用FAISS？ | FAISS是Facebook开源的向量检索库，速度快、内存占用小，适合百万级以下向量检索，比暴力搜索快几个数量级 |
| BM25是什么？ | 经典的关键词检索算法，基于TF-IDF改进，考虑词频和文档长度，对精确关键词匹配效果好 |
| CRF层的作用？ | 学习标签之间的转移概率，比如B-PER后面不能接I-LOC，保证标签序列的合法性 |
| 准确率怎么样？ | 示例数据上意图识别准确率90%+，增加训练数据还能提升；实际场景中配合置信度阈值转人工，保证用户体验 |
| 和其他客服系统比有什么优势？ | 开源免费、开箱即用、中文友好、代码注释全适合学习、架构清晰易扩展 |

---

## 📋 更新日志

### v1.0.0 (2026-07-28)

🎉 **首个正式版本发布**

- ✅ 完成BERT意图识别（6类）
- ✅ 完成BERT-CRF实体提取（5类实体）
- ✅ 完成Sentence-BERT+FAISS+BM25混合检索
- ✅ 完成多轮对话状态跟踪（DST）
- ✅ 完成Flask RESTful API（14个接口）
- ✅ 完成Web管理后台（5个功能模块）
- ✅ 完成模型训练脚本（意图+NER）
- ✅ 完成多级降级策略（CPU可运行）
- ✅ 中文详细注释全覆盖
- ✅ 提供85条电商客服示例FAQ

---

## 📄 许可证

本项目基于 **MIT License** 开源，详见LICENSE文件。

- ✅ 可自由使用、修改、分发
- ✅ 可用于商业项目
- ✅ 可用于毕业设计
- ❌ 无任何担保，使用者自行承担风险

---

## 📞 联系方式

- 项目文档：见本README.md
- 问题反馈：请提交Issue
- 技术交流：欢迎提交PR共同完善

---

## 🙏 致谢

感谢以下开源项目：

- [HuggingFace Transformers](https://github.com/huggingface/transformers)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Flask](https://github.com/pallets/flask)
- [Sentence-Transformers](https://github.com/UKPLab/sentence-transformers)
- [text2vec](https://github.com/shibing624/text2vec)
- [pytorch-crf](https://github.com/kmkurn/pytorch-crf)

---

<div align="center">

**如果这个项目对你有帮助，欢迎Star ⭐ 支持一下！**

祝你毕业设计顺利！🎓

</div>
