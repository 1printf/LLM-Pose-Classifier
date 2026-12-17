# -*- coding: utf-8 -*-
"""图片批量发现与校验模块

职责：
    1. 递归扫描输入目录，按扩展名白名单过滤出候选图片
    2. 逐张校验（空文件 / 文件头魔数 / Pillow 解码），识别损坏图片
    3. 只把通过校验的有效图片交给下游分类流程，从源头避免把
       「损坏图片 / 空文件」错误地发给大模型浪费额度

校验原理：
    - 空文件：st_size == 0，直接跳过
    - 魔数校验：读取文件头 16 字节，与各格式签名比对，识别
      「扩展名伪装」与「文件头损坏」
    - 解码校验：用 Pillow 的 verify() 真正解析一次图像数据结构，
      识别深层数据损坏（verify 不加载整图，内存友好）
"""

from pathlib import Path
from typing import List, Tuple

from PIL import Image

# 支持的图片扩展名（统一转为小写比较）
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}

# 常见图片格式的魔数（文件头字节），顺序敏感：更长/更具体的签名在前
_MAGIC_PATTERNS = [
    (b"\x89PNG\r\n\x1a\n", "PNG"),
    (b"\xff\xd8", "JPEG"),       # 使用 FFD8 前缀，兼容带 EXIF 的头
    (b"GIF87a", "GIF"),
    (b"GIF89a", "GIF"),
    (b"BM", "BMP"),
]

# WEBP 固定签名：RIFF <4字节长度> 'WEBP'（偏移 8 处）
_WEBP_SIGNATURE = b"WEBP"

# 各扩展名允许的真实格式（jpeg/jpg 互通）
_EXT_TO_FORMAT = {
    ".jpg": {"JPEG"},
    ".jpeg": {"JPEG"},
    ".png": {"PNG"},
    ".gif": {"GIF"},
    ".bmp": {"BMP"},
}


def discover_images(input_dir: Path) -> List[Path]:
    """递归扫描目录，返回按路径字典序排序的图片文件列表

    Args:
        input_dir: 待扫描的目录
    Returns:
        候选图片路径列表（仅做扩展名过滤，未校验内容）
    Raises:
        FileNotFoundError: 输入目录不存在
    """
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    images = [
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    # 固定排序，保证多次运行结果可复现
    images.sort(key=lambda p: str(p))
    return images


def validate_image(path: Path) -> Tuple[bool, str]:
    """校验单张图片是否真实可读

    Args:
        path: 图片路径
    Returns:
        (是否有效, 校验结论说明)，无效时的说明可用于日志/报告
    """
    path = Path(path)

    # ---- 1. 空文件 / 不可访问 ----
    try:
        size = path.stat().st_size
    except OSError as exc:
        return False, f"文件无法访问: {exc}"
    if size == 0:
        return False, "空文件(0 字节)"

    # ---- 2. 文件头魔数校验 ----
    try:
        with path.open("rb") as f:
            header = f.read(16)
    except OSError as exc:
        return False, f"文件头读取失败: {exc}"
    magic_ok, detected = _check_magic(header, path.suffix)
    if not magic_ok:
        return False, f"文件头与扩展名不符(实际格式: {detected})"

    # ---- 3. Pillow 解码校验（verify 只校验结构不加载像素，省内存） ----
    try:
        with Image.open(path) as img:
            img.verify()
    except Exception as exc:
        return False, f"图像数据损坏: {exc}"

    return True, "有效图片"


def _check_magic(header: bytes, suffix: str) -> Tuple[bool, str]:
    """根据文件头判断真实格式，并与扩展名声称的格式核对

    Returns:
        (是否与扩展名一致, 检测到的真实格式名)
    """
    suffix = suffix.lower()

    # WEBP 需要特殊处理：RIFF + 4 字节大小 + 'WEBP' 标识
    if suffix == ".webp":
        if header[:4] == b"RIFF" and header[8:12] == _WEBP_SIGNATURE:
            return True, "WEBP"
        return False, "未知/非WEBP"

    detected = "未知格式"
    for magic, name in _MAGIC_PATTERNS:
        if header.startswith(magic):
            detected = name
            break

    if detected == "未知格式":
        return False, detected

    # 扩展名与真实格式是否匹配
    allowed = _EXT_TO_FORMAT.get(suffix, set())
    return (detected in allowed), detected
