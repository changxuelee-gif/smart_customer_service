"""统一日志模块

提供项目统一的日志设置，同时输出到控制台和文件。
日志格式为：[时间] [模块名] [级别] 消息
使用pathlib处理路径，跨平台兼容。
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Union


def setup_logger(
    name: str = 'smart_customer_service',
    log_dir: Optional[Union[str, Path]] = None,
    level: int = logging.INFO,
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
    log_filename: Optional[str] = None,
    enable_file: bool = True,
) -> logging.Logger:
    """设置并返回logger对象

    创建一个同时输出到控制台和文件的logger。日志格式为：
    [时间] [模块名] [级别] 消息
    例如：[2024-01-15 10:30:45] [chat_service] [INFO] 收到用户消息

    Args:
        name: logger名称，默认为'smart_customer_service'
        log_dir: 日志文件目录，默认为项目根目录下的logs/
        level: logger的根级别，默认为INFO
        console_level: 控制台输出级别，默认为INFO
        file_level: 文件输出级别，默认为DEBUG（记录所有详细信息）
        log_filename: 日志文件名，默认按当前日期生成（如：2024-01-15.log）
        enable_file: 是否启用文件日志，默认为True

    Returns:
        配置好的logging.Logger对象

    Examples:
        >>> logger = setup_logger()
        >>> logger.info("服务启动")
        [2024-01-15 10:30:45] [smart_customer_service] [INFO] 服务启动
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt='[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if enable_file:
        if log_dir is None:
            current_file = Path(__file__).resolve()
            project_root = current_file.parent.parent
            log_dir = project_root / 'logs'

        log_dir = Path(log_dir).resolve()
        log_dir.mkdir(parents=True, exist_ok=True)

        if log_filename is None:
            current_date = datetime.now().strftime('%Y-%m-%d')
            log_filename = f'{current_date}.log'

        log_file_path = log_dir / log_filename

        file_handler = logging.FileHandler(
            filename=log_file_path,
            encoding='utf-8',
            mode='a'
        )
        file_handler.setLevel(file_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        logger.debug(f"日志初始化完成，日志文件: {log_file_path}")

    return logger


def get_logger(name: str = 'smart_customer_service') -> logging.Logger:
    """获取已配置的logger

    如果logger尚未配置，会使用默认配置自动初始化（仅控制台输出）。

    Args:
        name: logger名称，默认为'smart_customer_service'

    Returns:
        logging.Logger对象

    Examples:
        >>> logger = get_logger('api')
        >>> logger.info("API请求收到")
        [2024-01-15 10:30:45] [api] [INFO] API请求收到
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger = setup_logger(name=name, enable_file=False)

    return logger


def get_module_logger(module_name: str) -> logging.Logger:
    """获取模块专属logger

    为指定模块创建一个子logger，自动继承父logger的配置。
    推荐在每个模块开头使用：logger = get_module_logger(__name__)

    Args:
        module_name: 模块名称，通常使用__name__

    Returns:
        模块专属的logging.Logger对象

    Examples:
        >>> # 在 service/chat_service.py 中
        >>> from utils.logger import get_module_logger
        >>> logger = get_module_logger(__name__)
        >>> logger.info("处理用户消息")
        [2024-01-15 10:30:45] [service.chat_service] [INFO] 处理用户消息
    """
    parent_logger = logging.getLogger('smart_customer_service')
    if not parent_logger.handlers:
        setup_logger()

    return logging.getLogger(f'smart_customer_service.{module_name}')


class LoggerWriter:
    """将logger伪装成文件对象的适配器类

    用于重定向stdout/stderr到日志系统，例如捕获print输出。
    """

    def __init__(self, logger: logging.Logger, level: int = logging.INFO) -> None:
        """初始化LoggerWriter

        Args:
            logger: 要写入的logger对象
            level: 日志级别，默认为INFO
        """
        self.logger = logger
        self.level = level
        self._buffer = ''

    def write(self, message: str) -> None:
        """写入消息（文件对象接口）

        Args:
            message: 要写入的消息
        """
        if message.endswith('\n'):
            self._buffer += message[:-1]
            if self._buffer:
                self.logger.log(self.level, self._buffer)
            self._buffer = ''
        else:
            self._buffer += message

    def flush(self) -> None:
        """刷新缓冲区（文件对象接口）"""
        if self._buffer:
            self.logger.log(self.level, self._buffer)
            self._buffer = ''
