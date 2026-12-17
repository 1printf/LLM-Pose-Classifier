# -*- coding: utf-8 -*-
"""大模型视觉批量姿态分类工具 —— 主程序入口

功能简介：
    1. 批量遍历本地文件夹中的图片（jpg/jpeg/png/bmp/gif/webp），
       调用 OpenAI 兼容格式的视觉大模型（GLM-4V / DeepSeek-VL 等）识别人体姿态；
    2. 姿态分类为四类：站姿 / 坐姿 / 躺姿 / 无法识别；
    3. 识别完成后自动在输出目录新建对应分类文件夹，并把图片移动（或复制）进去；
    4. 特性：
       - 可控多线程（--workers 设置并发上限）
       - 全局请求限流（--rate 每秒请求数，防止 429 / 503 限流）
       - 请求超时 + 指数退避重试（应对网络波动与服务繁忙）
       - 自动捕获异常：损坏图片直接跳过，不中断整个任务
       - 实时打印处理日志，结束后输出分类汇总与统计报告

依赖模块（本项目脚手架）：
    config/settings.py     全局配置（服务商预设 / 目录 / 并发 / 限流 / 重试 / 阈值）
    src/api_client.py      视觉大模型 API 客户端（限流 + 重试 + 响应解析）
    src/image_loader.py    图片发现与损坏校验
    src/rate_limiter.py    线程安全限流器
    src/logger_utils.py    日志初始化（控制台 + 文件，UTF-8）

运行示例：
    python main.py                                            # 使用默认配置（GLM 免费视觉模型）
    python main.py --provider deepseek --model deepseek-vl2   # 切换服务商 / 模型
    python main.py --input ./images --output ./result --workers 8 --rate 3
    python main.py --dry-run                                  # 试运行：只统计不调用 API、不归档
"""

import argparse
import csv
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from config.settings import Config, PROVIDER_PRESETS
from src.api_client import APIClient, guess_mime
from src.image_loader import discover_images, validate_image
from src.logger_utils import setup_logging, get_logger
from src.rate_limiter import RateLimiter

# ------------------------------------------------------------------ #
# 姿态分类类别：既是模型的输出约定，也是输出目录下的分类文件夹名
# ------------------------------------------------------------------ #
POSE_CLASSES = ["站姿", "坐姿", "躺姿", "无法识别"]

# 模块级 logger（挂靠根 logger，输出到控制台 + 文件）
logger = get_logger("main")


# ------------------------------------------------------------------ #
# 提示词构造与结果解析
# ------------------------------------------------------------------ #
def build_prompt() -> str:
    """构造发给视觉模型的分类指令

    要求模型只输出一行 JSON，便于程序可靠解析；明确给出四个类别的
    语义边界（尤其"无法识别"的触发场景），降低误判率。
    """
    return (
        "你是人体姿态识别助手。请分析这张图片中人物（或最主要人物）的姿态。\n"
        "只能从以下四个类别中判断：站姿、坐姿、躺姿、无法识别。\n"
        "（无法识别：图中没有人 / 姿态不清晰 / 非人体图片 / 人体被严重遮挡）\n"
        "严格输出一行 JSON，不要 markdown 代码块，不要任何解释文字。格式：\n"
        '{"pose": "站姿", "confidence": 0.95}\n'
        "其中 pose 取值必须是 站姿 / 坐姿 / 躺姿 / 无法识别 之一，"
        "confidence 是该判断的置信度（0 到 1 的小数）。"
    )


def parse_pose_response(text: str, threshold: float) -> str:
    """从模型返回文本中解析出最终分类结果

    解析策略（逐级降级，保证鲁棒）：
        1. 优先提取 JSON 对象，读取 pose / confidence 字段；
        2. 提取不到 JSON 时，直接在原文中匹配分类词；
        3. 结果不在四类内，或置信度低于阈值，一律归入「无法识别」。

    Args:
        text:      模型返回的原始文本
        threshold: 置信度阈值（来自配置）
    Returns:
        四类之一：站姿 / 坐姿 / 躺姿 / 无法识别
    """
    text = (text or "").strip()

    pose: str = ""
    confidence = None

    # ---- 1. 提取 JSON（兼容模型多输出 ```json``` 围栏的情况） ----
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        snippet = text[start:end + 1]
        try:
            data = json.loads(snippet)
            if isinstance(data, dict):
                pose = data.get("pose") or data.get("label") or ""
                confidence = data.get("confidence")
        except json.JSONDecodeError:
            pass  # JSON 解析失败则走下面的关键词匹配

    # ---- 2. 未解析出 pose 时，直接在原文中匹配分类词 ----
    if not pose:
        for category in POSE_CLASSES:
            if category in text:
                pose = category
                break

    # ---- 3. 合法性 + 置信度过滤 ----
    if pose not in POSE_CLASSES:
        return "无法识别"
    try:
        if confidence is not None and float(confidence) < threshold:
            return "无法识别"
    except (TypeError, ValueError):
        pass  # confidence 字段缺失/非法时不作过滤
    return pose


# ------------------------------------------------------------------ #
# 文件归档辅助
# ------------------------------------------------------------------ #
def unique_path(directory: Path, src: Path) -> Path:
    """在目标目录中生成不冲突的路径（同名文件自动追加数字后缀）"""
    dest = directory / src.name
    if not dest.exists():
        return dest
    stem, suffix = src.stem, src.suffix
    index = 1
    while True:
        candidate = directory / f"{stem}_{index}{suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def archive_image(src: Path, dest_dir: Path, mode: str) -> Path:
    """按 mode 把图片归档（移动或复制）到分类目录，并处理重名

    Args:
        src:      源图片路径
        dest_dir: 目标分类目录（不存在会自动创建）
        mode:     "move" 移动原图 / "copy" 复制原图
    Returns:
        最终归档后的路径
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = unique_path(dest_dir, src)
    if mode == "move":
        shutil.move(str(src), str(dest))   # 同盘移动是原子操作，速度快
    else:
        shutil.copy2(src, dest)            # 复制保留元数据
    return dest


# ------------------------------------------------------------------ #
# 单张图片处理（每个并发 worker 执行一次）
# ------------------------------------------------------------------ #
def process_one(
    img: Path,
    client: APIClient,
    cfg: Config,
    counters: Dict[str, int],
    counters_lock: threading.Lock,
    results: List[dict],
    results_lock: threading.Lock,
) -> None:
    """处理单张图片：校验 -> 备份 -> 识别 -> 归档

    整个函数对异常做了兜底捕获：任何一步失败都不会中断其它图片的处理，
    失败原因计入「失败」计数并写入报告。
    """
    name = img.name
    try:
        # ---- 1. 校验图片是否损坏（空文件 / 魔数不符 / Pillow 解码失败）----
        ok, reason = validate_image(img)
        if not ok:
            with counters_lock:
                counters["损坏跳过"] += 1
            logger.warning(f"[跳过-损坏图片] {name}：{reason}")
            with results_lock:
                results.append({"图片": name, "分类": "损坏跳过", "备注": reason})
            return  # 直接跳过，不调用 API，不中断程序

        # ---- 2. 可选：先备份原图到备份目录（防止分类后误改数据） ----
        if cfg.make_backup:
            try:
                archive_image(img, cfg.backup_dir, "copy")
            except OSError as exc:
                logger.warning(f"[备份失败] {name}：{exc}")

        # ---- 3. 调用视觉大模型识别姿态（限流 + 重试都在客户端内部完成） ----
        image_bytes = img.read_bytes()
        text = client.classify(image_bytes, build_prompt(), guess_mime(img))
        category = parse_pose_response(text, cfg.confidence_threshold)

        # ---- 4. 归档：移动/复制到 <output>/<分类>/ 目录 ----
        dest = archive_image(img, cfg.output_dir / category, cfg.archive_mode)
        with counters_lock:
            counters[category] += 1
        logger.info(
            f"[完成] {name} -> {category}  |  {dest.relative_to(cfg.output_dir)}"
        )
        with results_lock:
            results.append({"图片": name, "分类": category, "备注": ""})

    except Exception as exc:  # 兜底：任何异常都不影响后续图片
        with counters_lock:
            counters["失败"] += 1
        logger.error(f"[失败] {name}：{exc}", exc_info=True)
        with results_lock:
            results.append({"图片": name, "分类": "失败", "备注": str(exc)[:200]})


# ------------------------------------------------------------------ #
# 统计报告输出（CSV 明细 + Markdown 汇总）
# ------------------------------------------------------------------ #
def write_reports(
    results: List[dict],
    counters: Dict[str, int],
    cfg: Config,
    total: int,
    elapsed: float,
) -> None:
    """把处理结果写入 reports 目录：逐张 CSV 明细 + Markdown 汇总"""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ---- CSV 明细（utf-8-sig 带 BOM，Excel 可直接打开不乱码） ----
    csv_path = cfg.report_dir / f"classification_{ts}.csv"
    try:
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["图片", "分类", "备注"])
            writer.writeheader()
            writer.writerows(results)
        logger.info(f"[报告] 明细已写入：{csv_path}")
    except OSError as exc:
        logger.warning(f"[报告] CSV 写入失败：{exc}")

    # ---- Markdown 汇总 ----
    md_path = cfg.report_dir / f"summary_{ts}.md"
    lines = [
        "# LLM 姿态分类运行报告",
        "",
        f"- 运行时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 服务商 / 模型：{cfg.provider} / {cfg.model}",
        f"- 处理图片总数：{total} 张",
        f"- 总耗时：{elapsed:.1f} 秒",
        f"- 平均速度：{total / elapsed:.2f} 张/秒" if elapsed else "- 平均速度：-",
        "",
        "## 分类统计",
        "",
        "| 类别 | 数量 |",
        "| --- | --- |",
    ]
    for category in POSE_CLASSES + ["损坏跳过", "失败"]:
        lines.append(f"| {category} | {counters.get(category, 0)} |")
    try:
        md_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info(f"[报告] 汇总已写入：{md_path}")
    except OSError as exc:
        logger.warning(f"[报告] Markdown 写入失败：{exc}")


# ------------------------------------------------------------------ #
# 命令行参数
# ------------------------------------------------------------------ #
def parse_args() -> argparse.Namespace:
    """解析命令行参数（均可覆盖 Config 默认值）"""
    parser = argparse.ArgumentParser(
        description="大模型视觉批量姿态分类工具：识别图片中的人体姿态并自动归档"
    )
    parser.add_argument("--provider", default="glm",
                        choices=list(PROVIDER_PRESETS.keys()),
                        help="服务商：glm / deepseek（默认 %(default)s）")
    parser.add_argument("--api-key", default="",
                        help="API 密钥（默认读环境变量 LLM_API_KEY / ZHIPU_API_KEY）")
    parser.add_argument("--api-base-url", default="",
                        help="OpenAI 兼容 Base URL（留空用服务商预设）")
    parser.add_argument("--model", default="",
                        help="视觉模型名（留空用服务商预设）")
    parser.add_argument("--input", default=None,
                        help="待分类图片目录（默认 data/input）")
    parser.add_argument("--output", default=None,
                        help="分类结果目录（默认 data/output）")
    parser.add_argument("--workers", type=int, default=4,
                        help="并发线程数上限（默认 %(default)s）")
    parser.add_argument("--rate", type=float, default=2.0,
                        help="每秒最大请求数，防限流（默认 %(default)s）")
    parser.add_argument("--timeout", type=int, default=60,
                        help="单次请求超时秒数（默认 %(default)s）")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="单张图片失败最大重试次数（默认 %(default)s）")
    parser.add_argument("--confidence", type=float, default=0.6,
                        help="置信度阈值，低于该值归入无法识别（默认 %(default)s）")
    parser.add_argument("--mode", choices=["move", "copy"], default="move",
                        help="归档方式：move 移动 / copy 复制（默认 %(default)s）")
    parser.add_argument("--dry-run", action="store_true",
                        help="试运行：只校验统计，不调用 API、不归档")
    parser.add_argument("--no-backup", action="store_true",
                        help="不备份原图")
    return parser.parse_args()


# ------------------------------------------------------------------ #
# 主流程
# ------------------------------------------------------------------ #
def main() -> None:
    args = parse_args()

    # ---- 1. 组装配置（__post_init__ 会自动校验服务商 / 密钥） ----
    cfg = Config(
        provider=args.provider,
        api_base_url=args.api_base_url,
        api_key=args.api_key,
        model=args.model,
        workers=args.workers,
        rate=args.rate,
        max_retries=args.max_retries,
        request_timeout=args.timeout,
        confidence_threshold=args.confidence,
        archive_mode=args.mode,
        dry_run=args.dry_run,
        make_backup=not args.no_backup,
    )
    if args.input:
        cfg.input_dir = Path(args.input)
    if args.output:
        cfg.output_dir = Path(args.output)
    try:
        cfg.ensure_dirs()
    except ValueError as exc:
        print(f"配置错误：{exc}")
        return

    # ---- 2. 初始化日志（控制台 + 文件，UTF-8 防中文乱码） ----
    setup_logging(cfg.log_dir)
    logger.info("=" * 56)
    logger.info("LLM 视觉批量姿态分类任务启动")
    logger.info(f"服务商={cfg.provider} 模型={cfg.model} 并发={cfg.workers}"
                f" 限流={cfg.rate}次/秒 归档={cfg.archive_mode}")
    if cfg.dry_run:
        logger.info("DRY-RUN 试运行模式：不调用 API，不移动/复制任何文件")

    # ---- 3. 扫描输入目录，发现候选图片 ----
    try:
        images = discover_images(cfg.input_dir)
    except FileNotFoundError as exc:
        logger.error(exc)
        return
    total = len(images)
    if total == 0:
        logger.warning(f"输入目录中没有找到图片：{cfg.input_dir}")
        return
    logger.info(f"发现 {total} 张图片，开始处理...")

    # ---- 4. 构建共享组件：限流器 + API 客户端（线程安全，多 worker 共用） ----
    limiter = RateLimiter(cfg.rate)
    client = APIClient(
        api_key=cfg.api_key,
        base_url=cfg.api_base_url,
        model=cfg.model,
        timeout=cfg.request_timeout,
        max_retries=cfg.max_retries,
        retry_backoff_base=2.0,
        max_backoff=30.0,
        rate_limiter=limiter,
    )

    # ---- 5. 统计容器（加锁，线程安全） ----
    counters: Dict[str, int] = {c: 0 for c in POSE_CLASSES}
    counters.update({"失败": 0, "损坏跳过": 0})
    counters_lock = threading.Lock()
    results: List[dict] = []
    results_lock = threading.Lock()

    start = time.monotonic()
    done = 0

    # ---- 6. 试运行模式：只校验统计 ----
    if cfg.dry_run:
        for img in images:
            ok, reason = validate_image(img)
            key = "有效" if ok else "损坏"
            with counters_lock:
                counters[key] = counters.get(key, 0) + 1
            done += 1
            if ok:
                logger.info(f"[DRY] {img.name} -> 将调用 {cfg.model} 识别")
            else:
                logger.warning(f"[DRY] {img.name} 损坏({reason})，将跳过")
        elapsed = time.monotonic() - start
        with counters_lock:
            logger.info(f"试运行结束：有效 {counters.get('有效', 0)} 张，"
                        f"损坏 {counters.get('损坏', 0)} 张，共 {total} 张")
        return

    # ---- 7. 正式处理：线程池并发识别 + 归档 ----
    with ThreadPoolExecutor(max_workers=cfg.workers,
                            thread_name_prefix="Pose") as pool:
        futures = [
            pool.submit(process_one, img, client, cfg,
                        counters, counters_lock, results, results_lock)
            for img in images
        ]
        try:
            for future in as_completed(futures):
                done += 1
                if done % 10 == 0 or done == total:
                    logger.info(f"[进度] {done}/{total}")
        except KeyboardInterrupt:
            logger.warning("收到中断信号（Ctrl+C），正在取消剩余任务...")
            for future in futures:
                future.cancel()

    elapsed = time.monotonic() - start

    # ---- 8. 输出汇总与报告 ----
    logger.info("=" * 56)
    logger.info("任务结束汇总：")
    for category in POSE_CLASSES:
        logger.info(f"  {category:<6}: {counters[category]:>4} 张")
    logger.info(f"  损坏跳过: {counters['损坏跳过']:>4} 张")
    logger.info(f"  处理失败: {counters['失败']:>4} 张")
    avg = total / elapsed if elapsed > 0 else 0.0
    logger.info(f"  总计 {total} 张，耗时 {elapsed:.1f} 秒，平均 {avg:.2f} 张/秒")

    if results:
        write_reports(results, counters, cfg, total, elapsed)


if __name__ == "__main__":
    main()
