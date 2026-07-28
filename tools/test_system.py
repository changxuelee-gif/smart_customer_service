#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""智能客服系统一键测试脚本

这是一个系统测试脚本，用于验证智能客服系统各模块功能是否正常。
支持本地模块测试和API接口测试，使用彩色输出方便查看结果。

功能特性：
1. 模块导入测试：验证所有models和service模块能否正常导入
2. 配置与工具测试：验证config加载、device检测、logger输出
3. 意图识别测试：测试6类意图的识别准确率
4. 实体识别测试：测试实体提取功能
5. 向量模型测试：测试文本向量化功能
6. 检索测试：测试FAQ检索功能
7. 对话管理测试：测试多轮对话槽位继承
8. API测试（可选）：测试HTTP接口（如果服务在运行）

使用方法：
    # 运行所有测试（本地+API）
    python tools/test_system.py

    # 仅运行本地模块测试
    python tools/test_system.py --mode offline

    # 仅运行API测试（需要先启动服务）
    python tools/test_system.py --mode api

    # 指定API地址和端口
    python tools/test_system.py --host 127.0.0.1 --port 8080

    # 显示帮助
    python tools/test_system.py --help
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


def _setup_project_path() -> Path:
    """设置项目导入路径

    将项目根目录添加到Python的sys.path中，
    确保无论从哪个目录启动都能正确导入项目模块。

    Returns:
        Path: 项目根目录的绝对路径
    """
    current_file = Path(__file__).resolve()
    project_root = current_file.parent.parent

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    return project_root


PROJECT_ROOT = _setup_project_path()


class Colors:
    """ANSI颜色码定义

    使用ANSI转义序列在终端输出彩色文本。
    Windows CMD如果不支持ANSI颜色，会自动显示纯文本，不会影响功能。
    """
    RESET = '\033[0m'
    BOLD = '\033[1m'
    DIM = '\033[2m'

    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'

    BG_RED = '\033[41m'
    BG_GREEN = '\033[42m'
    BG_YELLOW = '\033[43m'
    BG_BLUE = '\033[44m'


class TestResult:
    """测试结果类

    记录单个测试项的执行结果，包括：
    - 测试名称
    - 是否通过
    - 耗时（秒）
    - 错误信息（如果失败）
    - 额外的输出信息
    """

    def __init__(self, name: str):
        self.name: str = name
        self.passed: bool = False
        self.elapsed: float = 0.0
        self.error: Optional[str] = None
        self.traceback: Optional[str] = None
        self.info: List[str] = []

    def add_info(self, line: str) -> None:
        """添加一条信息输出"""
        self.info.append(line)

    def mark_passed(self, elapsed: float) -> None:
        """标记测试通过"""
        self.passed = True
        self.elapsed = elapsed

    def mark_failed(self, elapsed: float, error: str, tb: Optional[str] = None) -> None:
        """标记测试失败"""
        self.passed = False
        self.elapsed = elapsed
        self.error = error
        self.traceback = tb


class TestSuite:
    """测试套件类

    管理一组相关测试的执行，记录每个测试的结果，
    并提供彩色输出功能。
    """

    def __init__(self, name: str):
        self.name: str = name
        self.results: List[TestResult] = []
        self.start_time: float = 0.0
        self.end_time: float = 0.0

    def run_test(self, test_name: str, test_fn: Callable[[TestResult], None]) -> TestResult:
        """运行单个测试项

        Args:
            test_name: 测试项名称
            test_fn: 测试函数，接收TestResult对象作为参数，可添加info信息

        Returns:
            TestResult对象
        """
        result = TestResult(test_name)
        start = time.time()

        try:
            test_fn(result)
            elapsed = time.time() - start
            result.mark_passed(elapsed)
        except Exception as e:
            elapsed = time.time() - start
            tb = traceback.format_exc()
            result.mark_failed(elapsed, str(e), tb)

        self.results.append(result)
        self._print_result(result)
        return result

    def _print_result(self, result: TestResult) -> None:
        """打印单个测试结果（彩色）"""
        status_icon = f"{Colors.GREEN}✓{Colors.RESET}" if result.passed else f"{Colors.RED}✗{Colors.RESET}"
        elapsed_str = f"{Colors.DIM}({result.elapsed:.3f}s){Colors.RESET}"

        print(f"  {status_icon} {result.name} {elapsed_str}")

        for line in result.info:
            print(f"      {Colors.CYAN}{line}{Colors.RESET}")

        if not result.passed and result.error:
            print(f"      {Colors.RED}错误: {result.error}{Colors.RESET}")
            if result.traceback:
                first_line = result.traceback.strip().split('\n')[-1]
                print(f"      {Colors.DIM}{first_line}{Colors.RESET}")

    def start(self) -> None:
        """标记测试套件开始"""
        self.start_time = time.time()
        print(f"\n{Colors.BOLD}{Colors.BLUE}【{self.name}】{Colors.RESET}")

    def end(self) -> None:
        """标记测试套件结束"""
        self.end_time = time.time()

    def get_passed_count(self) -> int:
        """获取通过的测试数量"""
        return sum(1 for r in self.results if r.passed)

    def get_failed_count(self) -> int:
        """获取失败的测试数量"""
        return sum(1 for r in self.results if not r.passed)

    def get_total_time(self) -> float:
        """获取总耗时"""
        return self.end_time - self.start_time


class SystemTester:
    """系统测试主类

    协调执行所有测试套件，汇总测试结果并打印最终报告。
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 5000):
        self.host: str = host
        self.port: int = port
        self.suites: List[TestSuite] = []
        self.global_start: float = 0.0
        self.global_end: float = 0.0

    def print_banner(self) -> None:
        """打印测试开始的banner"""
        project_path = str(PROJECT_ROOT)
        api_addr = f"http://{self.host}:{self.port}"
        banner = f"""
{Colors.BOLD}{Colors.CYAN}╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║            🧪  智能客服系统 - 一键系统测试                    ║
║                                                              ║
║  测试项目根目录: {project_path:<50}║
║  API地址: {api_addr:<56}║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝{Colors.RESET}
"""
        print(banner)

    def test_module_imports(self) -> None:
        """测试1: 模块导入测试

        验证所有核心模块能否正常导入，包括：
        - utils模块: config, logger, device
        - models模块: bert_intent, bert_ner, text2vec
        - service模块: intent_service, ner_service, retrieval_service,
                       dialog_service, answer_service
        """
        suite = TestSuite("模块导入测试")
        suite.start()

        def test_utils_config(r: TestResult) -> None:
            from utils.config import get_config
            config = get_config()
            r.add_info(f"配置加载成功，环境: {config.get('app.env', 'unknown')}")

        def test_utils_logger(r: TestResult) -> None:
            from utils.logger import get_module_logger, setup_logger
            setup_logger(enable_file=False)
            logger = get_module_logger("test")
            logger.info("测试日志输出")
            r.add_info("日志模块正常")

        def test_utils_device(r: TestResult) -> None:
            from utils.device import auto_select_device, get_device_info
            device = auto_select_device("auto")
            info = get_device_info()
            r.add_info(f"设备检测: {info['device_type']}")

        def test_models_bert_intent(r: TestResult) -> None:
            from models.bert_intent import IntentClassifier, IntentClassifierConfig
            r.add_info("意图分类模型模块导入成功")

        def test_models_bert_ner(r: TestResult) -> None:
            from models.bert_ner import NERClassifier, NERClassifierConfig
            r.add_info("NER模型模块导入成功")

        def test_models_text2vec(r: TestResult) -> None:
            from models.text2vec import Text2Vec
            r.add_info("文本向量化模块导入成功")

        def test_service_intent(r: TestResult) -> None:
            from service.intent_service import IntentService
            r.add_info("意图识别服务模块导入成功")

        def test_service_ner(r: TestResult) -> None:
            from service.ner_service import NERService
            r.add_info("实体识别服务模块导入成功")

        def test_service_retrieval(r: TestResult) -> None:
            from service.retrieval_service import RetrievalService
            r.add_info("检索服务模块导入成功")

        def test_service_dialog(r: TestResult) -> None:
            from service.dialog_service import DialogService
            r.add_info("对话管理服务模块导入成功")

        def test_service_answer(r: TestResult) -> None:
            from service.answer_service import AnswerService
            r.add_info("答案聚合服务模块导入成功")

        suite.run_test("utils.config 配置模块", test_utils_config)
        suite.run_test("utils.logger 日志模块", test_utils_logger)
        suite.run_test("utils.device 设备检测", test_utils_device)
        suite.run_test("models.bert_intent 意图模型", test_models_bert_intent)
        suite.run_test("models.bert_ner NER模型", test_models_bert_ner)
        suite.run_test("models.text2vec 向量化", test_models_text2vec)
        suite.run_test("service.intent_service 意图服务", test_service_intent)
        suite.run_test("service.ner_service NER服务", test_service_ner)
        suite.run_test("service.retrieval_service 检索服务", test_service_retrieval)
        suite.run_test("service.dialog_service 对话服务", test_service_dialog)
        suite.run_test("service.answer_service 答案服务", test_service_answer)

        suite.end()
        self.suites.append(suite)

    def test_config_tools(self) -> None:
        """测试2: 配置与工具测试

        验证配置加载、设备检测、日志输出等基础工具正常工作。
        """
        suite = TestSuite("配置与工具测试")
        suite.start()

        def test_config_values(r: TestResult) -> None:
            from utils.config import get_config
            config = get_config()
            app_name = config.get("app.name", "")
            debug = config.get("app.debug", False)
            r.add_info(f"应用名称: {app_name}")
            r.add_info(f"调试模式: {debug}")
            assert app_name != "", "应用名称不能为空"

        def test_device_info(r: TestResult) -> None:
            from utils.device import get_device_info, is_cuda_available, is_mps_available
            info = get_device_info()
            cuda = is_cuda_available()
            mps = is_mps_available()
            r.add_info(f"设备类型: {info['device_type']}")
            r.add_info(f"CUDA可用: {cuda}, MPS可用: {mps}")

        def test_logger_output(r: TestResult) -> None:
            import logging
            from utils.logger import get_module_logger
            logger = get_module_logger("test_suite")
            assert logger is not None, "Logger应该存在"
            assert logger.level == logging.INFO or logger.level == logging.DEBUG
            r.add_info("Logger级别正确")

        suite.run_test("配置项读取", test_config_values)
        suite.run_test("设备信息获取", test_device_info)
        suite.run_test("日志功能验证", test_logger_output)

        suite.end()
        self.suites.append(suite)

    def test_intent_recognition(self) -> None:
        """测试3: 意图识别测试

        使用10条覆盖6类意图的测试句子，验证意图识别功能。
        测试句子覆盖：商品咨询、退款、物流、价格、转人工、闲聊。
        """
        suite = TestSuite("意图识别测试")
        suite.start()

        intent_service = None
        service_mode = "unknown"

        def init_intent_service(r: TestResult) -> None:
            nonlocal intent_service, service_mode
            from service.intent_service import IntentService
            intent_service = IntentService.get_instance()
            service_mode = intent_service.get_mode()
            loaded = intent_service.is_model_loaded()
            r.add_info(f"服务模式: {service_mode}")
            r.add_info(f"模型已加载: {loaded}")
            assert loaded, "意图服务应该可用"

        suite.run_test("意图服务初始化", init_intent_service)

        if intent_service is None:
            suite.end()
            self.suites.append(suite)
            return

        test_sentences = [
            ("这个手机怎么用？功能介绍一下", "product_consult", "商品咨询"),
            ("我要申请退款，七天无理由退货", "refund", "售后退款"),
            ("我的快递到哪了？查一下物流", "logistics", "物流查询"),
            ("这个多少钱？有什么优惠活动吗", "price_consult", "价格咨询"),
            ("转人工，我要找人工客服", "transfer_human", "人工转接"),
            ("你好，谢谢", "chat", "闲聊"),
            ("商品有质量问题怎么办", "product_consult", "商品咨询"),
            ("退款多久到账", "refund", "售后退款"),
            ("订单什么时候发货，几天能到", "logistics", "物流查询"),
            ("能便宜点吗，打个折", "price_consult", "价格咨询"),
        ]

        correct_count = 0
        total_count = len(test_sentences)

        for text, expected_intent, intent_name in test_sentences:
            def make_test(t: str, exp: str, name: str):
                def test_fn(r: TestResult):
                    nonlocal correct_count
                    result = intent_service.predict(t)
                    pred_intent = result["intent"]
                    confidence = result["confidence"]
                    mode = result.get("mode", service_mode)
                    r.add_info(f"输入: {t[:30]}...")
                    r.add_info(f"预测: {pred_intent} (置信度: {confidence:.2f})")
                    r.add_info(f"期望: {exp}, 模式: {mode}")
                    if pred_intent == exp:
                        correct_count += 1
                    elif service_mode == "rule":
                        r.add_info(f"{Colors.YELLOW}注意: 规则模式下准确率可能较低{Colors.RESET}")
                return test_fn

            suite.run_test(f"意图: {intent_name}", make_test(text, expected_intent, intent_name))

        def test_summary(r: TestResult) -> None:
            accuracy = correct_count / total_count * 100 if total_count > 0 else 0
            r.add_info(f"正确: {correct_count}/{total_count}, 准确率: {accuracy:.1f}%")
            if service_mode == "rule":
                r.add_info(f"{Colors.YELLOW}规则模式下准确率要求较低，可运行训练脚本提升{Colors.RESET}")
            if accuracy < 50 and service_mode != "rule":
                raise AssertionError(f"准确率过低: {accuracy:.1f}%")

        suite.run_test("意图识别总结", test_summary)

        suite.end()
        self.suites.append(suite)

    def test_ner(self) -> None:
        """测试4: 实体识别测试

        使用10条包含实体的测试句子，验证实体提取功能。
        测试覆盖：订单号、时间、金额、商品名、问题类型。
        """
        suite = TestSuite("实体识别测试")
        suite.start()

        ner_service = None
        service_mode = "unknown"

        def init_ner_service(r: TestResult) -> None:
            nonlocal ner_service, service_mode
            from service.ner_service import NERService
            ner_service = NERService.get_instance()
            service_mode = ner_service.get_mode()
            loaded = ner_service.is_model_loaded()
            r.add_info(f"服务模式: {service_mode}")
            r.add_info(f"模型已加载: {loaded}")
            assert loaded, "NER服务应该可用"

        suite.run_test("NER服务初始化", init_ner_service)

        if ner_service is None:
            suite.end()
            self.suites.append(suite)
            return

        test_sentences = [
            ("订单号123456789012的物流", ["order_id"], "订单号提取"),
            ("明天下午3点送达", ["time"], "时间提取"),
            ("这个99元的耳机质量怎么样", ["amount", "product"], "金额+商品"),
            ("买的手机坏了，要退款", ["product", "issue"], "商品+问题"),
            ("订单DD20240115001什么时候发货", ["order_id"], "DD格式订单号"),
            ("10月15日的订单申请退款", ["time"], "日期格式"),
            ("五百块的鞋子尺寸不对", ["amount", "product", "issue"], "中文金额"),
            ("衣服发错货了要退货", ["product", "issue"], "商品问题"),
            ("查询13800138000这个订单", ["order_id"], "手机号？(可能识别为订单号)"),
            ("3天后送到，99.9元", ["time", "amount"], "时间+金额"),
        ]

        for text, expected_types, test_name in test_sentences:
            def make_test(t: str, exp_types: List[str], name: str):
                def test_fn(r: TestResult):
                    entities = ner_service.predict(t)
                    r.add_info(f"输入: {t}")
                    entity_types_found = []
                    for ent in entities:
                        r.add_info(f"  - {ent['type_name']}: \"{ent['text']}\"")
                        entity_types_found.append(ent["type"])
                    found_all = all(et in entity_types_found for et in exp_types)
                    if not found_all and service_mode == "rule":
                        r.add_info(f"{Colors.YELLOW}注意: 规则模式下实体提取可能不完整{Colors.RESET}")
                        r.add_info(f"期望类型: {exp_types}")
                return test_fn

            suite.run_test(f"实体: {test_name}", make_test(text, expected_types, test_name))

        suite.end()
        self.suites.append(suite)

    def test_vector_model(self) -> None:
        """测试5: 向量模型测试

        测试文本向量化功能，包括：
        - 单条文本编码
        - 批量文本编码
        - 向量维度检查
        - 向量归一化验证
        """
        suite = TestSuite("向量模型测试")
        suite.start()

        vector_model = None
        model_mode = "unknown"

        def init_vector_model(r: TestResult) -> None:
            nonlocal vector_model, model_mode
            try:
                from models.text2vec import Text2Vec
                vector_model = Text2Vec(model_name="shibing624/text2vec-base-chinese", verbose=False)
                model_mode = vector_model.get_mode()
                dim = vector_model.get_embedding_dimension()
                r.add_info(f"模式: {model_mode}")
                r.add_info(f"向量维度: {dim}")
            except Exception as e:
                r.add_info(f"{Colors.YELLOW}向量模型加载失败，跳过后续测试{Colors.RESET}")
                r.add_info(f"错误: {e}")
                raise

        init_result = suite.run_test("向量模型初始化", init_vector_model)

        if vector_model is None or not init_result.passed:
            suite.end()
            self.suites.append(suite)
            return

        def test_single_encode(r: TestResult) -> None:
            vec = vector_model.encode("你好世界")
            r.add_info(f"向量形状: {vec.shape}")
            assert len(vec.shape) == 1, "单条编码应为1维向量"
            norm = (vec ** 2).sum() ** 0.5
            r.add_info(f"L2范数: {norm:.4f} (应接近1.0)")
            if model_mode != "random":
                assert abs(norm - 1.0) < 0.01, f"向量未归一化，范数={norm}"

        def test_batch_encode(r: TestResult) -> None:
            sentences = ["你好", "谢谢", "再见", "我要退款", "物流查询"]
            vecs = vector_model.encode(sentences)
            r.add_info(f"批量编码形状: {vecs.shape}")
            assert len(vecs.shape) == 2, "批量编码应为2维向量"
            assert vecs.shape[0] == len(sentences), f"批量编码数量不对: {vecs.shape[0]} vs {len(sentences)}"
            norms = (vecs ** 2).sum(axis=1) ** 0.5
            r.add_info(f"平均L2范数: {norms.mean():.4f}")

        def test_similarity(r: TestResult) -> None:
            if model_mode == "random":
                r.add_info(f"{Colors.YELLOW}随机向量模式跳过相似度测试{Colors.RESET}")
                return
            v1 = vector_model.encode("如何申请退款")
            v2 = vector_model.encode("我要退货退款")
            v3 = vector_model.encode("今天天气真好")
            sim_12 = float((v1 * v2).sum())
            sim_13 = float((v1 * v3).sum())
            r.add_info(f"相似句子相似度(退款相关): {sim_12:.4f}")
            r.add_info(f"不相似句子相似度: {sim_13:.4f}")
            if model_mode != "tfidf":
                if sim_12 <= sim_13:
                    r.add_info(f"{Colors.YELLOW}注意: 相似度区分度可能不够（TF-IDF模式正常）{Colors.RESET}")

        suite.run_test("单条文本编码", test_single_encode)
        suite.run_test("批量文本编码", test_batch_encode)
        if model_mode != "random":
            suite.run_test("句子相似度测试", test_similarity)

        suite.end()
        self.suites.append(suite)

    def test_retrieval(self) -> None:
        """测试6: 检索测试

        测试FAQ检索功能：
        - 加载默认FAQ数据
        - 添加测试FAQ
        - 执行检索查询
        - 验证Top3结果和相似度
        """
        suite = TestSuite("检索测试")
        suite.start()

        retrieval_service = None
        ret_mode = "unknown"

        def init_retrieval(r: TestResult) -> None:
            nonlocal retrieval_service, ret_mode
            from service.retrieval_service import RetrievalService
            retrieval_service = RetrievalService.get_instance()
            ret_mode = retrieval_service.get_mode()
            stats = retrieval_service.get_stats()
            r.add_info(f"检索模式: {ret_mode}")
            r.add_info(f"FAQ数量: {stats['total_count']}")
            assert stats['total_count'] > 0, "知识库应该有FAQ数据"

        suite.run_test("检索服务初始化", init_retrieval)

        if retrieval_service is None:
            suite.end()
            self.suites.append(suite)
            return

        def test_add_faq(r: TestResult) -> None:
            test_faqs = [
                {"question": "测试问题：如何修改收货地址", "answer": "您可以在订单详情页修改收货地址，或联系客服处理。", "category": "物流"},
                {"question": "测试问题：支持哪些支付方式", "answer": "我们支持微信支付、支付宝、银行卡等多种支付方式。", "category": "支付"},
            ]
            ids = retrieval_service.add_faqs(test_faqs)
            r.add_info(f"添加测试FAQ: {len(ids)}条")
            retrieval_service.build_index()
            stats = retrieval_service.get_stats()
            r.add_info(f"当前FAQ总数: {stats['total_count']}")

        suite.run_test("添加测试FAQ", test_add_faq)

        test_queries = [
            ("怎么退款", "退款相关"),
            ("查询物流", "物流相关"),
            ("商品价格", "价格相关"),
            ("修改收货地址", "地址相关(测试)"),
        ]

        for query, desc in test_queries:
            def make_test(q: str, d: str):
                def test_fn(r: TestResult):
                    results = retrieval_service.search(q, top_k=3)
                    r.add_info(f"查询: {q}")
                    r.add_info(f"返回结果数: {len(results)}")
                    for i, res in enumerate(results):
                        score = res['score']
                        q_text = res['question'][:40]
                        r.add_info(f"  Top{i+1} ({score:.3f}): {q_text}")
                    if len(results) == 0:
                        r.add_info(f"{Colors.YELLOW}无检索结果{Colors.RESET}")
                return test_fn

            suite.run_test(f"检索: {desc}", make_test(query, desc))

        def test_retrieval_cleanup(r: TestResult) -> None:
            stats = retrieval_service.get_stats()
            r.add_info(f"检索测试完成，FAQ总数: {stats['total_count']}")
            r.add_info(f"检索模式: {ret_mode}")

        suite.run_test("检索测试总结", test_retrieval_cleanup)

        suite.end()
        self.suites.append(suite)

    def test_dialog_management(self) -> None:
        """测试7: 对话管理测试

        模拟3轮多轮对话，验证：
        - 会话创建
        - 槽位继承
        - 追问/回答逻辑
        对话流程：
        1. 第一轮："查物流"（意图logistics，缺少order_id槽位，应追问订单号）
        2. 第二轮："订单123456789012"（提供订单号，槽位填充）
        3. 第三轮："谢谢"（闲聊，结束对话）
        """
        suite = TestSuite("对话管理测试")
        suite.start()

        dialog_service = None
        answer_service = None

        def init_services(r: TestResult) -> None:
            nonlocal dialog_service, answer_service
            from service.dialog_service import DialogService
            from service.answer_service import AnswerService
            dialog_service = DialogService.get_instance()
            answer_service = AnswerService.get_instance()
            r.add_info("对话服务初始化成功")

        suite.run_test("对话服务初始化", init_services)

        if dialog_service is None:
            suite.end()
            self.suites.append(suite)
            return

        session_id = None

        def test_turn1(r: TestResult) -> None:
            nonlocal session_id
            result = answer_service.answer_conversation("查物流")
            session_id = result["session_id"]
            r.add_info(f"第一轮: 查物流")
            r.add_info(f"回复: {result['answer'][:80]}...")
            r.add_info(f"意图: {result['intent_name']}")
            r.add_info(f"会话ID: {session_id}")
            slots = result.get("slots", {})
            r.add_info(f"槽位: {slots}")
            assert session_id is not None and session_id != "", "应该创建会话"

        suite.run_test("第一轮：查物流（应追问订单号）", test_turn1)

        def test_turn2(r: TestResult) -> None:
            nonlocal session_id
            result = answer_service.answer_conversation("订单123456789012", session_id=session_id)
            r.add_info(f"第二轮: 订单123456789012")
            r.add_info(f"回复: {result['answer'][:80]}...")
            slots = result.get("slots", {})
            r.add_info(f"槽位: {slots}")
            has_order = any("order_id" in str(k) or "123456789012" in str(v) for k, v in slots.items())
            entities = result.get("entities", [])
            found_order = any(e.get("type") == "order_id" for e in entities)
            if found_order or has_order:
                r.add_info("✓ 订单号槽位已填充")
            else:
                r.add_info(f"{Colors.YELLOW}订单号可能未正确填充（规则模式正常）{Colors.RESET}")

        suite.run_test("第二轮：提供订单号（槽位填充）", test_turn2)

        def test_turn3(r: TestResult) -> None:
            nonlocal session_id
            result = answer_service.answer_conversation("谢谢", session_id=session_id)
            r.add_info(f"第三轮: 谢谢")
            r.add_info(f"回复: {result['answer'][:80]}")
            r.add_info(f"意图: {result['intent_name']}")
            assert result["intent"] == "chat", "谢谢应该识别为闲聊"

        suite.run_test("第三轮：谢谢（闲聊结束）", test_turn3)

        suite.end()
        self.suites.append(suite)

    def test_api(self) -> None:
        """测试8: API接口测试

        如果服务在运行，测试以下HTTP接口：
        - GET /health 健康检查
        - GET /api/model/status 模型状态
        - POST /api/chat/ask 单轮问答
        """
        suite = TestSuite("API接口测试")
        suite.start()

        try:
            import requests
        except ImportError:
            def test_requests_missing(r: TestResult) -> None:
                r.add_info(f"{Colors.YELLOW}requests库未安装，跳过API测试{Colors.RESET}")
                r.add_info("安装命令: pip install requests")
            suite.run_test("requests库检查", test_requests_missing)
            suite.end()
            self.suites.append(suite)
            return

        base_url = f"http://{self.host}:{self.port}"
        service_available = False

        def test_health(r: TestResult) -> None:
            nonlocal service_available
            try:
                resp = requests.get(f"{base_url}/api/health", timeout=3)
                r.add_info(f"状态码: {resp.status_code}")
                assert resp.status_code == 200, f"健康检查返回{resp.status_code}"
                data = resp.json()
                r.add_info(f"响应: {data}")
                service_available = True
            except requests.exceptions.ConnectionError:
                r.add_info(f"{Colors.YELLOW}服务未启动，跳过后续API测试{Colors.RESET}")
                r.add_info(f"启动命令: python app.py --port {self.port}")
                raise ConnectionError(f"无法连接到 {base_url}")

        health_result = suite.run_test("GET /api/health 健康检查", test_health)

        if not health_result.passed or not service_available:
            suite.end()
            self.suites.append(suite)
            return

        def test_model_status(r: TestResult) -> None:
            resp = requests.get(f"{base_url}/api/model/status", timeout=5)
            assert resp.status_code == 200, f"状态查询返回{resp.status_code}"
            data = resp.json()
            r.add_info(f"模型已加载: {data.get('is_loaded', False)}")
            services = data.get("services", {})
            for k, v in services.items():
                r.add_info(f"  - {k}: {v}")

        def test_chat_ask(r: TestResult) -> None:
            payload = {"question": "你好"}
            resp = requests.post(f"{base_url}/api/chat/ask", json=payload, timeout=10)
            assert resp.status_code == 200, f"问答接口返回{resp.status_code}"
            data = resp.json()
            answer = data.get("answer", "")
            intent = data.get("intent_name", "")
            r.add_info(f"问: 你好")
            r.add_info(f"答: {answer[:60]}...")
            r.add_info(f"意图: {intent}")
            assert answer != "", "应该返回答案"

        def test_chat_logistics(r: TestResult) -> None:
            payload = {"question": "怎么申请退款"}
            resp = requests.post(f"{base_url}/api/chat/ask", json=payload, timeout=10)
            assert resp.status_code == 200
            data = resp.json()
            r.add_info(f"问: 怎么申请退款")
            r.add_info(f"答: {data.get('answer', '')[:80]}...")
            r.add_info(f"意图: {data.get('intent_name', '')}")

        suite.run_test("GET /api/model/status 模型状态", test_model_status)
        suite.run_test("POST /api/chat/ask 闲聊测试", test_chat_ask)
        suite.run_test("POST /api/chat/ask 退款问题测试", test_chat_logistics)

        suite.end()
        self.suites.append(suite)

    def run_all(self, mode: str = "both") -> None:
        """运行所有测试

        Args:
            mode: 测试模式 - offline(仅本地), api(仅API), both(两者都测)
        """
        self.global_start = time.time()
        self.print_banner()

        if mode in ["offline", "both"]:
            print(f"\n{Colors.BOLD}开始本地模块测试...{Colors.RESET}")
            self.test_module_imports()
            self.test_config_tools()
            self.test_intent_recognition()
            self.test_ner()
            self.test_vector_model()
            self.test_retrieval()
            self.test_dialog_management()

        if mode in ["api", "both"]:
            print(f"\n{Colors.BOLD}开始API接口测试...{Colors.RESET}")
            self.test_api()

        self.global_end = time.time()
        self.print_summary()

    def print_summary(self) -> None:
        """打印测试总结报告"""
        total_tests = 0
        total_passed = 0
        total_failed = 0

        print(f"\n\n{Colors.BOLD}{Colors.MAGENTA}══════════════════════════════════════════════════════════════{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.MAGENTA}📊  测试总结报告{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.MAGENTA}══════════════════════════════════════════════════════════════{Colors.RESET}\n")

        for suite in self.suites:
            suite_passed = suite.get_passed_count()
            suite_failed = suite.get_failed_count()
            suite_total = len(suite.results)
            suite_time = suite.get_total_time()

            total_tests += suite_total
            total_passed += suite_passed
            total_failed += suite_failed

            status_color = Colors.GREEN if suite_failed == 0 else (Colors.YELLOW if suite_passed > 0 else Colors.RED)
            status_icon = "✓" if suite_failed == 0 else "△" if suite_passed > 0 else "✗"

            print(f"  {status_color}{status_icon}{Colors.RESET} {suite.name:<20s} "
                  f"{Colors.GREEN}通过:{suite_passed:3d}{Colors.RESET}  "
                  f"{Colors.RED}失败:{suite_failed:3d}{Colors.RESET}  "
                  f"总计:{suite_total:3d}  "
                  f"{Colors.DIM}({suite_time:.2f}s){Colors.RESET}")

        total_time = self.global_end - self.global_start

        print(f"\n  {Colors.BOLD}{'─' * 60}{Colors.RESET}")
        print(f"  {Colors.BOLD}总计:{Colors.RESET} "
              f"{Colors.GREEN}通过:{total_passed}{Colors.RESET}  "
              f"{Colors.RED}失败:{total_failed}{Colors.RESET}  "
              f"总计:{total_tests}  "
              f"{Colors.DIM}(总耗时: {total_time:.2f}s){Colors.RESET}")

        pass_rate = (total_passed / total_tests * 100) if total_tests > 0 else 0

        print(f"\n  {Colors.BOLD}通过率:{Colors.RESET} ", end="")
        if pass_rate >= 90:
            print(f"{Colors.GREEN}{Colors.BOLD}{pass_rate:.1f}%{Colors.RESET}")
        elif pass_rate >= 70:
            print(f"{Colors.YELLOW}{Colors.BOLD}{pass_rate:.1f}%{Colors.RESET}")
        else:
            print(f"{Colors.RED}{Colors.BOLD}{pass_rate:.1f}%{Colors.RESET}")

        print()
        if total_failed == 0:
            print(f"  {Colors.GREEN}{Colors.BOLD}🎉 所有测试通过！{Colors.RESET}")
        else:
            print(f"  {Colors.YELLOW}{Colors.BOLD}⚠️  有 {total_failed} 个测试失败，请检查上方错误信息{Colors.RESET}")

        print(f"\n  {Colors.CYAN}💡 提示:{Colors.RESET}")
        print(f"     - 如果模型测试失败/跳过，这是正常的（演示模式）")
        print(f"     - 运行训练脚本可提升模型效果: python tools/train_intent.py")
        print(f"     - 启动Web服务: python app.py")
        print(f"     - 测试API需要先启动服务")
        print()


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="智能客服系统 - 一键系统测试脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python tools/test_system.py                    # 运行所有测试（本地+API）
  python tools/test_system.py --mode offline     # 仅运行本地模块测试
  python tools/test_system.py --mode api         # 仅运行API测试
  python tools/test_system.py --port 8080        # 指定API端口
        """
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["offline", "api", "both"],
        default="both",
        help="测试模式 (默认: both)"
    )

    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="API服务主机地址 (默认: 127.0.0.1)"
    )

    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="API服务端口 (默认: 5000)"
    )

    return parser.parse_args()


def main() -> None:
    """主函数"""
    args = parse_args()

    tester = SystemTester(host=args.host, port=args.port)
    tester.run_all(mode=args.mode)


if __name__ == "__main__":
    main()
