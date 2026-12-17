# -*- coding: utf-8 -*-
"""LLM-Pose-Classifier 核心逻辑子包

模块划分：
    logger_utils  日志初始化（控制台 + 文件双输出）
    rate_limiter  线程安全限流器（控制 QPS）
    api_client    视觉大模型 API 客户端（重试 / 退避 / 限流）
    image_loader  图片批量发现与校验（损坏 / 空文件识别）
    classifier    姿态分类器（提示词构建 + 结构化结果解析）
    backup        运行前原图自动备份
    archiver      分类结果归档（站姿/坐姿/躺姿/不确定）
    reporter      统计报告生成（CSV / Markdown / HTML）
"""

__version__ = "1.0.0"
__all__ = ["__version__"]
