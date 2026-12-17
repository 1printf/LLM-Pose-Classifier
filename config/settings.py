# -*- coding: utf-8 -*-
"""全局配置模块

集中管理 API 密钥、服务商预设、模型、目录路径、并发数、限流、重试、
置信度阈值等所有可调参数。支持三种覆盖方式（优先级从低到高）：
    1. 代码中的默认值
    2. .env 文件 / 环境变量（自动加载）
    3. 命令行参数（在 main.py 中直接传入构造）

目录布局约定（均可被命令行 --input/--output 等覆盖）：

    data/
    ├── input/       # 待分类的原始图片
    ├── output/      # 分类结果归档（站姿 / 坐姿 / 躺姿 / 不确定）
    ├── backups/     # 运行前的原图自动备份
    ├── logs/        # 运行日志
    └── reports/     # 统计报告（CSV / Markdown / HTML）
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录（本文件位于 <root>/config 下，向上两级）
BASE_DIR = Path(__file__).resolve().parent.parent

# 自动加载项目根目录下的 .env 文件（存在则生效，不存在则静默忽略）
load_dotenv(BASE_DIR / ".env")

# ---------------------------------------------------------------- #
# 默认数据目录布局
# ---------------------------------------------------------------- #
DATA_DIR = BASE_DIR / "data"
DEFAULT_INPUT_DIR = DATA_DIR / "input"
DEFAULT_OUTPUT_DIR = DATA_DIR / "output"
DEFAULT_BACKUP_DIR = DATA_DIR / "backups"
DEFAULT_LOG_DIR = DATA_DIR / "logs"
DEFAULT_REPORT_DIR = DATA_DIR / "reports"

# ---------------------------------------------------------------- #
# 各服务商的 OpenAI 兼容接口预设（base_url + 默认模型）
# ---------------------------------------------------------------- #
PROVIDER_PRESETS = {
    # 智谱 GLM：官方视觉模型 glm-4v-*，open.bigmodel.cn 平台
    "glm": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        # glm-4v-flash 为免费视觉模型，适合批量低成本试用；
        # 若需要更高精度可改为 "glm-4v-plus"
        "model": "glm-4v-flash",
    },
    # DeepSeek：官方 API 以文本模型为主。
    # 注意：当前 DeepSeek 官方接口暂未开放视觉模型，若后续开放，
    # 直接把 model 换成对应视觉模型名即可；也支持接入兼容的第三方代理。
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
    },
}


@dataclass
class Config:
    """全局配置对象（所有属性均可被命令行参数覆盖）"""

    # ---- API 相关 ----
    provider: str = "glm"                 # 服务商名称：glm / deepseek
    api_base_url: str = ""                # OpenAI 兼容 Base URL（留空则用服务商预设）
    api_key: str = ""                     # API 密钥（优先读环境变量 LLM_API_KEY）
    model: str = ""                       # 视觉模型名（留空则用服务商预设）

    # ---- 并发与限流 ----
    workers: int = 4                      # 并发线程数
    rate: float = 2.0                     # 每秒最大请求数（限流）

    # ---- 重试与超时 ----
    max_retries: int = 3                  # 单张图片最大重试次数
    retry_backoff_base: float = 2.0       # 指数退避的基数（秒）
    max_backoff: float = 30.0             # 单次退避上限（秒）
    request_timeout: int = 60             # 单次请求超时（秒）

    # ---- 分类逻辑 ----
    confidence_threshold: float = 0.6     # 置信度阈值，低于该值归入“不确定”

    # ---- 目录 ----
    input_dir: Path = DEFAULT_INPUT_DIR   # 待分类图片目录
    output_dir: Path = DEFAULT_OUTPUT_DIR # 分类结果归档目录
    backup_dir: Path = DEFAULT_BACKUP_DIR # 原图备份目录
    log_dir: Path = DEFAULT_LOG_DIR       # 日志目录
    report_dir: Path = DEFAULT_REPORT_DIR # 统计报告目录

    # ---- 行为开关 ----
    archive_mode: str = "move"            # 归档方式：move 移动原图 / copy 复制原图
    dry_run: bool = False                 # 试运行：只统计不调用 API、不写文件
    make_backup: bool = True              # 运行前是否自动备份原图

    # ------------------------------------------------------------ #
    def __post_init__(self) -> None:
        """构造后补齐默认值，并校验必填项"""
        provider = self.provider.strip().lower()
        preset = PROVIDER_PRESETS.get(provider)
        if preset is None:
            raise ValueError(f"未知服务商: {self.provider}，可选: {list(PROVIDER_PRESETS)}")

        # 补齐 Base URL 与模型名（命令行未指定时用服务商预设）
        if not self.api_base_url:
            self.api_base_url = preset["base_url"]
        if not self.model:
            self.model = preset["model"]

        # API 密钥优先级：命令行参数 > 环境变量
        # （兼容 LLM_API_KEY 与智谱传统命名的 ZHIPU_API_KEY）
        self.api_key = (
            self.api_key
            or os.getenv("LLM_API_KEY", "")
            or os.getenv("ZHIPU_API_KEY", "")
        )
        if not self.api_key and not self.dry_run:
            raise ValueError(
                "缺少 API 密钥：请设置环境变量 LLM_API_KEY，"
                "或复制 .env.example 为 .env 后填写，"
                "或在命令行使用 --api-key 传入"
            )

    # ------------------------------------------------------------ #
    def ensure_dirs(self) -> None:
        """确保所有输出目录存在（幂等）"""
        for d in (self.output_dir, self.backup_dir, self.log_dir, self.report_dir):
            d.mkdir(parents=True, exist_ok=True)
