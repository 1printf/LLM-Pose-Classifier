# -*- coding: utf-8 -*-
"""视觉大模型 API 客户端

封装 GLM / DeepSeek 等 OpenAI 兼容接口的「图像 + 文本」多模态调用，内置：
    1. 限流等待（配合 RateLimiter，避免触发 429 / 503）
    2. 指数退避 + 随机抖动重试（应对 503 服务繁忙）
    3. 网络异常捕获与重试（连接失败 / 超时 / DNS 等）
    4. 响应结构解析与错误上报（含 200 + error 字段的兼容处理）

请求体为 OpenAI Chat Completions 格式，图片以 Data URL（base64）内嵌：
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
        {"type": "text", "text": "..."},
    ]
"""

import base64
import json
import random
import time
from pathlib import Path
from typing import Optional

import requests

from .logger_utils import get_logger
from .rate_limiter import RateLimiter

logger = get_logger(__name__)

# 需要自动重试的 HTTP 状态码：
#   429   请求过于频繁（限流）
#   500   服务端内部错误
#   502 / 503 / 504  网关繁忙 / 服务不可用 / 网关超时
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# 各类图片后缀对应的 MIME 类型（用于拼接 Data URL）
MIME_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}


class APIClientError(Exception):
    """API 客户端基础异常"""


class APIStatusError(APIClientError):
    """API 返回了无法自动恢复的错误状态码（如 401 / 400）"""

    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        self.message = message
        super().__init__(f"API 状态码 {status_code}: {message}")


class APIClient:
    """OpenAI 兼容的多模态 API 客户端（线程安全，可被多个 worker 共享）"""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: int = 60,
        max_retries: int = 3,
        retry_backoff_base: float = 2.0,
        max_backoff: float = 30.0,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        """
        Args:
            api_key:            API 密钥
            base_url:           OpenAI 兼容接口的 Base URL
            model:              视觉模型名
            timeout:            单次请求超时（秒）
            max_retries:        最大重试次数
            retry_backoff_base: 指数退避基数（秒）
            max_backoff:        单次退避上限（秒）
            rate_limiter:       限流器实例；None 表示不限流
        """
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff_base = retry_backoff_base
        self.max_backoff = max_backoff
        self.rate_limiter = rate_limiter or RateLimiter(0)

        # 复用 Session，利用底层连接池提升并发性能（多线程共享安全）
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        })

    # ------------------------------------------------------------------ #
    # 对外接口
    # ------------------------------------------------------------------ #
    def classify(self, image_bytes: bytes, prompt: str, mime: str = "image/jpeg") -> str:
        """发送一张图片 + 提示词，返回模型生成的文本内容

        Args:
            image_bytes: 图片的原始字节
            prompt:      用户提示词（姿态分类指令）
            mime:        图片 MIME 类型，用于拼接 Data URL
        Returns:
            模型返回的文本（约定为一段 JSON）
        Raises:
            APIClientError: 重试耗尽后仍失败（调用方负责捕获）
        """
        payload = self._build_payload(image_bytes, prompt, mime)
        url = f"{self.base_url}/chat/completions"

        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            # 1) 限流等待：保证整体 QPS 不超标
            self.rate_limiter.wait()

            try:
                resp = self._session.post(url, json=payload, timeout=self.timeout)
            except requests.exceptions.RequestException as exc:
                # 2) 网络层异常：连接失败 / 超时 / DNS 解析失败等
                last_error = exc
                wait = self._backoff(attempt)
                logger.warning(
                    "网络异常(%s)，第 %d/%d 次尝试，%.1fs 后重试",
                    type(exc).__name__, attempt, self.max_retries, wait,
                )
                time.sleep(wait)
                continue

            if resp.status_code == 200:
                return self._parse_success(resp)

            # 3) 可重试的错误码（429 / 503 等）：指数退避后重试
            if resp.status_code in RETRYABLE_STATUS_CODES:
                last_error = APIStatusError(resp.status_code, self._safe_body(resp))
                wait = self._backoff(attempt)
                logger.warning(
                    "服务繁忙(HTTP %d)，第 %d/%d 次尝试，%.1fs 后重试",
                    resp.status_code, attempt, self.max_retries, wait,
                )
                time.sleep(wait)
                continue

            # 4) 其余错误（401 鉴权失败 / 400 参数错误等）不再重试，直接抛出
            raise APIStatusError(resp.status_code, self._safe_body(resp))

        # 重试全部耗尽
        raise APIClientError(
            f"请求最终失败（已重试 {self.max_retries} 次）：{last_error}"
        )

    # ------------------------------------------------------------------ #
    # 内部实现
    # ------------------------------------------------------------------ #
    def _build_payload(self, image_bytes: bytes, prompt: str, mime: str) -> dict:
        """构造 OpenAI 兼容的 Chat Completions 请求体"""
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")
        data_url = f"data:{mime};base64,{image_b64}"

        return {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    # 图片在前、指令在后，兼容 GLM-4V 等模型的输入习惯
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            # 低温度：保证分类结果稳定、可复现
            "temperature": 0.1,
            "max_tokens": 512,
        }

    def _parse_success(self, resp: requests.Response) -> str:
        """从 HTTP 200 响应中提取模型生成的文本内容

        兼容两类异常情况：
            a) 响应不是合法 JSON
            b) HTTP 200 但业务字段含 error（部分平台如此返回错误）
        """
        try:
            body = resp.json()
        except ValueError as exc:
            raise APIClientError(
                f"响应不是合法 JSON: {resp.text[:200]}"
            ) from exc

        # 部分平台在 HTTP 200 时通过 error 字段返回业务错误
        if isinstance(body, dict) and "error" in body:
            raise APIStatusError(
                body.get("status", 0),
                json.dumps(body["error"], ensure_ascii=False)[:300],
            )

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise APIClientError(
                "响应结构不符合预期: "
                + json.dumps(body, ensure_ascii=False)[:300]
            ) from exc

        return str(content).strip()

    def _backoff(self, attempt: int) -> float:
        """指数退避 + 随机抖动，返回本次重试前应等待的秒数

        公式：min(base * 2^(attempt-1) + 抖动, max_backoff)
        抖动可避免多线程同时重试造成「重试风暴」。
        """
        expo = self.retry_backoff_base * (2 ** (attempt - 1))
        jitter = random.uniform(0, 0.5 * expo)
        return min(expo + jitter, self.max_backoff)

    @staticmethod
    def _safe_body(resp: requests.Response) -> str:
        """安全截取响应体（仅用于错误日志，防止超长响应刷屏）"""
        try:
            return resp.text[:300]
        except Exception:
            return "<无法读取响应体>"


def guess_mime(path) -> str:
    """根据文件后缀猜测 MIME 类型；未知后缀默认 image/jpeg"""
    suffix = Path(path).suffix.lower()
    return MIME_MAP.get(suffix, "image/jpeg")
