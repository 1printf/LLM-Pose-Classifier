# LLM-Vision-Pose-Classifier

> 基于视觉大模型的批量姿态图像分拣工具 —— 零标注、低成本完成人体姿态数据的初步打标与归档

![Python](https://img.shields.io/badge/Python-3.7%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 项目简介

调用 OpenAI 兼容格式的视觉大模型 API（GLM-4V / DeepSeek-VL），批量识别图片中的人体姿态，自动创建分类文件夹并归档。全程无需人工标注，适合从海量图片中快速完成姿态数据的粗分类。

**支持类别：** 站姿 / 坐姿 / 躺姿 / 无法识别

---

## 处理架构

```mermaid
flowchart LR
    SCAN["图片目录扫描<br/>src/image_loader.py"]
    CHK["文件头/解码校验<br/>原图备份 + 断点跳过"]
    POOL["ThreadPoolExecutor<br/>可控多线程并发"]
    LIM["src/rate_limiter.py<br/>线程安全 QPS 全局限流"]
    API["src/api_client.py<br/>视觉大模型 API（GLM-4V 等）"]
    RETRY["指数退避 + 随机抖动重试<br/>应对 429 / 503 波动"]
    PARSE["JSON 提取 + 置信度过滤<br/>低于阈值归入无法识别"]
    ARCH["自动分类归档<br/>站姿 / 坐姿 / 躺姿 / 无法识别"]
    RPT["明细 CSV &amp; Markdown 报告<br/>+ evaluator.py 混淆矩阵评测"]

    SCAN --> CHK --> POOL --> LIM --> API
    API -. "超时 / 429 / 503" .-> RETRY -.-> LIM
    API --> PARSE
    PARSE --> ARCH
    PARSE --> RPT

    classDef io fill:#1e293b,stroke:#38bdf8,color:#f8fafc
    classDef ctl fill:#172554,stroke:#818cf8,color:#f8fafc
    classDef out fill:#0f291e,stroke:#34d399,color:#f8fafc
    class SCAN,CHK io
    class POOL,LIM,API,RETRY,PARSE ctl
    class ARCH,RPT out
```

---

## 技术亮点

### 🔧 工程化设计
- **可控多线程 + 全局限流**：`--workers` 设置并发，内置线程安全限流器控制每秒请求数，从源头规避 429/503
- **指数退避重试**：遇网络异常自动重试，退避时间含随机抖动，避免"重试风暴"
- **异常容错**：损坏图片（空文件/文件头损坏/解码失败）自动校验跳过，单张失败不影响整批任务
- **路径安全**：防御目录穿越与符号链接逃逸，已处理图片跨运行自动跳过
- **完整日志**：控制台实时日志 + 文件日志 + CSV 明细 + Markdown 统计报告

### 内置评测模块
`evaluator.py` 支持对比预测结果与人工标注集：
- 加载 `main.py` 生成的分类结果 CSV 与人工标注 JSON（格式：`{"img_001.jpg": "站姿", ...}`）
- 自动输出整体准确率、各类别精确率 / 召回率 / F1 与混淆矩阵
- 支持导出 JSON 格式评测报告，便于定位易混淆类别并针对性优化 Prompt 或置信度阈值

---

## 应用场景

- **姿态识别数据集构建**：为训练/微调人体姿态模型准备分桶数据
- **运动健康数据整理**：批量清洗健身房/康复训练照片，按动作姿态归档
- **安防/行为分析素材**：对监控抓拍图片按站/坐/躺初步分流
- **摄影图库管理**：人物照片按姿态自动归类

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API 密钥

```bash
# 环境变量（推荐）
export LLM_API_KEY=sk-你的密钥   # Linux/Mac
set LLM_API_KEY=sk-你的密钥      # Windows

# 或新建 .env 文件
LLM_API_KEY=sk-你的密钥
```

### 3. 放入图片，运行

```bash
# 基本运行（默认 GLM-4V，4 线程，2 次/秒）
python main.py

# 8 线程 + 限流 3 次/秒
python main.py --workers 8 --rate 3

# 复制归档（保留原图）
python main.py --mode copy

# 试运行（不调用 API，只校验图片）
python main.py --dry-run

# 切换 DeepSeek 视觉模型
python main.py --provider deepseek --model deepseek-vl2
```

### 4. 运行评测

```bash
# 先运行分类生成 CSV，再对比人工标注
python evaluator.py --pred data/reports/classification_xxx.csv --gold data/gold_labels.json
```

---

## 运行产物

| 路径 | 说明 |
|------|------|
| `data/output/站姿\|坐姿\|躺姿\|无法识别/` | 分类归档结果 |
| `data/backups/backup_时间戳/` | 运行前原图自动备份 |
| `data/logs/pose_classifier_日期.log` | 实时运行日志 |
| `data/reports/classification_*.csv` | 逐张图片处理明细 |
| `data/reports/summary_*.md` | 分类统计报告 |

---

## 项目结构

```
LLM-Pose-Classifier/
├── main.py                 # 主程序：批量扫描 → 并发识别 → 自动归档
├── evaluator.py            # 评测模块：准确率/混淆矩阵/各类别指标
├── requirements.txt
├── config/
│   ├── __init__.py
│   └── settings.py         # 数据类配置：服务商预设、目录、重试阈值
├── src/
│   ├── api_client.py       # 视觉大模型 API 客户端（限流 + 重试 + 解析）
│   ├── image_loader.py     # 图片发现与损坏校验（魔数 / Pillow 解码）
│   ├── logger_utils.py     # 日志初始化（控制台 + 文件，UTF-8）
│   └── rate_limiter.py     # 线程安全限流器（最小请求间隔）
└── data/                   # 运行期自动生成
    ├── input/              # 待分类图片
    ├── output/             # 分类结果
    ├── backups/            # 原图备份
    ├── logs/               # 运行日志
    └── reports/            # 统计报告
```

---

## 常见问题

| 问题 | 解决办法 |
|------|---------|
| 429 限流错误 | 降低 `--rate` 参数，如 `--rate 1` |
| 图片识别不准 | 降低 `--confidence` 阈值，或换用更强的视觉模型（glm-4v-plus） |
| 批量处理很慢 | 增加 `--workers` 线程数，但需配合 `--rate` 限流 |
| API 密钥无效 | 检查环境变量 `LLM_API_KEY` 或 `.env` 文件 |

---

## License

MIT
