# -*- coding: utf-8 -*-
"""线程安全限流器

采用「最小请求间隔」策略：保证任意两次真实 HTTP 请求之间的时间间隔
不小于 1/rate 秒，从而将整体请求频率稳定在 rate 次/秒以内，
从源头避免触发服务商 429 / 503 等限流错误。

原理：
    用一把互斥锁串行化「时间槽」的申请，每个线程在真正发出请求前
    调用 wait()，若距上一次请求尚不足最小间隔，则阻塞到时间满足为止。
"""

import threading
import time


class RateLimiter:
    """令牌式最小间隔限流器（线程安全）

    Example:
        limiter = RateLimiter(rate=3)   # 每秒最多 3 次请求
        for _ in range(10):
            limiter.wait()              # 可能阻塞，保证频率不超标
            do_request()
    """

    def __init__(self, rate: float):
        """
        Args:
            rate: 每秒最大请求数；<= 0 表示不限流
        """
        self._min_interval = 1.0 / rate if rate and rate > 0 else 0.0
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        """阻塞调用线程，直到满足最小请求间隔"""
        if self._min_interval <= 0:
            return  # 不限流模式直接放行

        with self._lock:
            now = time.monotonic()
            # 距离上一次请求开始还差多少时间才达到最小间隔
            sleep_time = self._last_call + self._min_interval - now
            if sleep_time > 0:
                time.sleep(sleep_time)
            # 记录本次请求的基准时间（锁内更新，保证全局节奏一致）
            self._last_call = time.monotonic()
