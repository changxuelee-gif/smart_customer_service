"""YAML配置加载模块（单例模式）

提供全局统一的配置管理功能，支持：
- 单例模式，确保全局只有一个配置实例
- 加载YAML格式配置文件
- 默认配置与自定义配置深度合并
- 支持字典式属性访问（点号访问）
- 配置项默认值支持
- 跨平台路径处理（使用pathlib）
"""

from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml


class Config(dict):
    """配置类，支持字典访问和点号属性访问

    继承自dict，可以像普通字典一样使用，同时支持通过点号访问属性。
    嵌套字典会自动转换为Config对象，实现层级化的属性访问。

    Examples:
        >>> cfg = Config({'a': {'b': 1}, 'c': 2})
        >>> cfg.a.b
        1
        >>> cfg['c']
        2
        >>> cfg.a.b = 3
        >>> cfg.a.b
        3
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """初始化Config对象

        将传入的字典或键值对转换为Config对象，嵌套字典会递归转换。

        Args:
            *args: 位置参数，传递给dict初始化
            **kwargs: 关键字参数，传递给dict初始化
        """
        super().__init__(*args, **kwargs)
        for key, value in self.items():
            if isinstance(value, dict) and not isinstance(value, Config):
                self[key] = Config(value)

    def __getattr__(self, name: str) -> Any:
        """通过点号访问属性

        Args:
            name: 属性名称

        Returns:
            属性值

        Raises:
            AttributeError: 属性不存在时抛出
        """
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'Config' object has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        """通过点号设置属性

        如果值是字典，会自动转换为Config对象。

        Args:
            name: 属性名称
            value: 属性值
        """
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
        self[name] = value

    def __deepcopy__(self, memo: Dict[int, Any]) -> Config:
        """深拷贝支持

        Args:
            memo: 备忘录字典，用于处理循环引用

        Returns:
            深拷贝后的Config对象
        """
        return Config(copy.deepcopy(dict(self), memo))

    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值，支持默认值

        重写dict的get方法，支持点号分隔的嵌套key访问，
        例如：cfg.get('model.intent_model_path', './default')

        Args:
            key: 配置键名，支持点号分隔的嵌套路径
            default: 默认值，当键不存在时返回

        Returns:
            配置值或默认值
        """
        keys = key.split('.')
        value = self
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    def to_dict(self) -> Dict[str, Any]:
        """转换为普通字典（递归转换所有嵌套Config）

        Returns:
            普通Python字典
        """
        result = {}
        for key, value in self.items():
            if isinstance(value, Config):
                result[key] = value.to_dict()
            else:
                result[key] = copy.deepcopy(value)
        return result


class ConfigManager:
    """配置管理器（单例模式）

    全局唯一的配置管理实例，负责加载、合并和提供配置访问。
    使用线程安全的单例实现，确保多线程环境下配置一致性。

    Examples:
        >>> # 获取配置实例
        >>> cfg = ConfigManager.get_instance()
        >>> cfg.server.port
        5000
        >>>
        >>> # 重新加载配置
        >>> ConfigManager.reload('custom_config.yaml')
    """

    _instance: Optional[ConfigManager] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls, *args: Any, **kwargs: Any) -> ConfigManager:
        """创建单例实例（线程安全）

        使用双重检查锁定机制确保线程安全的单例创建。

        Returns:
            ConfigManager单例实例
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None,
        default_config_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """初始化配置管理器

        如果实例尚未初始化，则加载配置文件。
        如果已初始化，再次调用__init__不会重新加载。

        Args:
            config_path: 自定义配置文件路径（可选）
            default_config_path: 默认配置文件路径（可选），如不提供则自动查找
        """
        if not hasattr(self, '_initialized'):
            self._config: Optional[Config] = None
            self._config_path: Optional[Path] = None
            self._default_config_path: Optional[Path] = None
            self._initialized = True
            self._load_config(config_path, default_config_path)

    @classmethod
    def get_instance(cls) -> Config:
        """获取配置对象（单例快捷方式）

        这是最常用的获取配置的方法，自动创建并返回Config对象。

        Returns:
            Config配置对象

        Examples:
            >>> cfg = ConfigManager.get_instance()
            >>> print(cfg.server.port)
        """
        instance = cls()
        return instance._config

    @classmethod
    def reload(
        cls,
        config_path: Optional[Union[str, Path]] = None,
        default_config_path: Optional[Union[str, Path]] = None,
    ) -> Config:
        """重新加载配置

        强制重新加载配置文件，可用于运行时切换配置。

        Args:
            config_path: 新的自定义配置文件路径（可选）
            default_config_path: 新的默认配置文件路径（可选）

        Returns:
            重新加载后的Config配置对象
        """
        with cls._lock:
            if cls._instance is not None:
                cls._instance._load_config(config_path, default_config_path)
            else:
                instance = cls(config_path, default_config_path)
                return instance._config
        return cls._instance._config

    def _load_config(
        self,
        config_path: Optional[Union[str, Path]] = None,
        default_config_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """加载配置文件（内部方法）

        Args:
            config_path: 自定义配置文件路径
            default_config_path: 默认配置文件路径
        """
        if default_config_path is None:
            default_config_path = get_default_config_path()

        self._default_config_path = Path(default_config_path).resolve()
        self._config_path = Path(config_path).resolve() if config_path else None

        self._config = load_config(
            config_path=config_path,
            default_config_path=default_config_path,
        )

    @property
    def config(self) -> Config:
        """获取当前配置对象

        Returns:
            Config配置对象
        """
        return self._config


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """深度合并两个字典

    递归合并override字典到base字典中：
    - 对于嵌套字典，递归合并
    - 对于其他类型，override的值会覆盖base的值

    Args:
        base: 基础字典（默认配置）
        override: 覆盖字典（自定义配置）

    Returns:
        合并后的新字典
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_yaml(config_path: Union[str, Path]) -> Dict[str, Any]:
    """加载YAML配置文件

    从指定路径加载YAML文件并解析为字典。

    Args:
        config_path: YAML配置文件路径，可以是字符串或Path对象

    Returns:
        解析后的配置字典

    Raises:
        FileNotFoundError: 配置文件不存在时抛出
        yaml.YAMLError: YAML解析错误时抛出
    """
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if config is None:
        return {}

    return config


def load_config(
    config_path: Optional[Union[str, Path]] = None,
    default_config_path: Optional[Union[str, Path]] = None,
) -> Config:
    """加载配置，支持默认配置与自定义配置合并

    加载流程：
    1. 如果提供了default_config_path，先加载默认配置
    2. 如果提供了config_path，加载自定义配置并与默认配置深度合并
    3. 将结果转换为Config对象返回

    Args:
        config_path: 自定义配置文件路径（可选）
        default_config_path: 默认配置文件路径（可选）

    Returns:
        合并后的Config配置对象
    """
    base_config: Dict[str, Any] = {}

    if default_config_path is not None:
        base_config = load_yaml(default_config_path)

    if config_path is not None:
        custom_config = load_yaml(config_path)
        base_config = _deep_merge(base_config, custom_config)

    return Config(base_config)


def get_default_config_path() -> Path:
    """获取默认配置文件路径

    默认配置文件位于项目根目录下的 configs/default.yaml。
    通过当前文件位置向上查找项目根目录。

    Returns:
        默认配置文件的绝对路径
    """
    current_file = Path(__file__).resolve()
    project_root = current_file.parent.parent
    default_path = project_root / 'configs' / 'default.yaml'
    return default_path


def load_default_config(config_path: Optional[Union[str, Path]] = None) -> Config:
    """加载默认配置并可选合并自定义配置（便捷函数）

    自动查找并加载configs/default.yaml作为默认配置，
    然后可选地与用户提供的配置文件合并。

    Args:
        config_path: 自定义配置文件路径（可选），如提供则与默认配置合并

    Returns:
        合并后的Config配置对象
    """
    default_path = get_default_config_path()
    return load_config(config_path=config_path, default_config_path=default_path)


def get_config() -> Config:
    """获取全局配置实例（推荐使用）

    获取ConfigManager单例中的Config对象，是项目中获取配置的标准入口。

    Returns:
        全局Config配置对象

    Examples:
        >>> from utils.config import get_config
        >>> cfg = get_config()
        >>> print(cfg.server.port)
        5000
    """
    return ConfigManager.get_instance()
