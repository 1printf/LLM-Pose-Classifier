# -*- coding: utf-8 -*-
"""日志工具模块

提供统一的日志初始化：同时输出到控制台与文件（UTF-8 编码），
并处理 Windows 控制台打印中文可能出现的乱码问题。
"""

import logging
import sys
from datetime import datetime
from pathlib import Path

# 日志级别白名单
_LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
}


def _fix_console_encoding() -> None:
    """将标准输出 / 错误流重设为 UTF-8

    Windows 控制台默认编码常为 GBK，打印中文日志可能报
    UnicodeEncodeError 或乱码；这里统一替换为 UTF-8 容错模式。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass  # 非文本流或不支持 reconfigure 的环境则忽略


def setup_logging(log_dir: Path, level: str = "INFO",
                  name: str = "pose_classifier") -> logging.Logger:
    """初始化根日志器：控制台 + 文件双输出（幂等，可多次调用）

    Args:
        log_dir: 日志保存目录（不存在会自动创建）
        level:   日志级别（DEBUG / INFO / WARNING / ERROR）
        name:    日志文件名前缀
    Returns:
        配置好的根 Logger 实例
    """
    _fix_console_encoding()
    log_dir.mkdir(parents=True, exist_ok=True)

    # 使用统一名称的根 logger，子模块通过 get_logger() 挂靠
    logger = logging.getLogger("llm_pose")
    logger.setLevel(_LOG_LEVELS.get(level.upper(), logging.INFO))

    # 幂等保护：已有 handler 则直接返回，避免重复输出
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(threadName)-14s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 1) 控制台 handler
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)

    # 2) 文件 handler（按日期命名，UTF-8 编码）
    today = datetime.now().strftime("%Y%m%d")
    file_handler = logging.FileHandler(
        log_dir / f"{name}_{today}.log", encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger


def get_logger(module: str) -> logging.Logger:
    """供子模块使用的便捷函数：获取挂靠在根 logger 下的子 logger

    Args:
        module: 模块名（如 "api_client"），仅用于日志定位
    Returns:
        子 Logger 实例（消息会传播到根 logger，输出到控制台 + 文件）
    """
    return logging.getLogger(f"llm_pose.{module}")
