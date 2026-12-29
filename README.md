# PaperMind

从实拍数学试卷中定位题目、说明和答题区，识别文字行，并把文字与所属区域关联起来。复核人员可以在网页上补框、调整边界、修改文字，提交到本机 Label Studio。系统把复核过的训练页转成检测标签和 OCR 样本，供后续复训与验证使用。

本仓库公开源代码、依赖清单、配置和运行说明。为保护隐私，仓库不包含试卷原图、逐行转录、人工标注记录、账号信息和课堂材料。训练权重、预测缓存和实验产物也需另行准备。

## 快速验证

使用 Python 3.11 和 Node.js 20 或更新版本。从仓库根目录进入源码目录，在 macOS 或 Linux 终端执行以下命令。这里的测试不需要试卷、模型权重或网络服务。

```bash
cd PaperMind
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy opencv-python pillow "pydantic>=2,<3" pytest pyyaml requests torch
python -m pytest -q tests/test_core.py loop/test_timing.py
node --test loop/timing.test.cjs
```

这些测试检查图像方向、坐标转换、OCR 行归属、文档结构校验、首次修改计时及提交统计。它们不衡量模型精度。

## 代码导航

| 目录 | 内容 |
| --- | --- |
| [papermind](PaperMind/papermind) | 解析管道、图像几何变换、OCR、版面关联和输出格式 |
| [scripts](PaperMind/scripts) | 数据准备、按组划分、基线训练与评估 |
| [stage2](PaperMind/stage2)、[generalize](PaperMind/generalize) | 候选区域处理、分辨率和泛化实验 |
| [crossfit](PaperMind/crossfit)、[hardmine](PaperMind/hardmine) | 交叉训练、独立题目候选生成、困难负样本 |
| [unify](PaperMind/unify)、[advance](PaperMind/advance) | 统一标注、迁移学习、伪标签与语义特征 |
| [loop](PaperMind/loop) | 工作台、反馈选样、标注、复训、验证及发布 |
| [课堂演示前端](PaperMind-课堂短讲/离线演示) | 浏览器推理与复核入口，联动代码见 web/bridge.js |
| [tests](PaperMind/tests) | 单元测试及依赖实验资产的回归测试 |

## 数据与模型

以下命令均从 `PaperMind/` 执行。完整流程在 Apple Silicon 上开发。部分训练脚本显式使用 MPS，其他设备需要调整训练设备和依赖。请先检查数据源的使用条件以及本地存储空间。

1. 安装 uv，执行 `bash scripts/setup.sh`。脚本分别准备推理和 OCR 环境，获取 YOLO11s、PaddleOCR 等公共依赖，并检查文件摘要。
2. 主实验使用 [ExamOCRBench Task2](https://huggingface.co/datasets/jiangxuhao/ExamOCRBench)。执行 `bash scripts/run_comparison.sh prepare` 获取数学子集并构建划分。分组清单在 [math-v1.json](PaperMind/configs/math-v1.json)，训练、验证、测试分别为 336、80、120 页。30 页冷启动集包含在训练集中。外部训练数据的获取及筛选见 [unify/fetch.py](PaperMind/unify/fetch.py)。
3. 基线训练入口为 [train_layout.py](PaperMind/scripts/train_layout.py) 和 [train_rec.py](PaperMind/scripts/train_rec.py)。需自行准备经授权的训练标注、开发集和转录。布局模型和识别头的默认位置见 [pipeline.py](PaperMind/papermind/pipeline.py)。
4. 训练出基线后按 [run_comparison.sh](PaperMind/scripts/run_comparison.sh) 中各阶段执行对照实验。后续版本依赖前一阶段的权重、预测缓存和划分文件，详见各目录的脚本。请勿把源代码直接当作已训练的模型使用。

## 标注与复训

完整工作台依赖实验生成的 `artifacts/loop/` 版本目录、发布清单、模型文件和授权样本。具备这些资产后，在 macOS 上运行 `bash 启动闭环.command`。脚本启动本机服务，启动入口为 [loop/start.py](PaperMind/loop/start.py)。

| 本机端口 | 功能 |
| --- | --- |
| 18081 | Label Studio 标注服务 |
| 18082 | 识别工作台、模型发布与回滚 |
| 18083 | 人工标注计时实验 |
| 18084 | 标注编辑器及课堂联动演示 |

[标注编辑器](PaperMind/loop/editor) 通过 [classroom.py](PaperMind/loop/classroom.py) 取得识别快照和复核任务。[connector.py](PaperMind/loop/connector.py) 负责与 Label Studio 交换矩形框和文字行。[grow.py](PaperMind/loop/grow.py) 将已确认的标注转换成训练样本。复训需要主动触发，完成验证后再决定是否发布。

课堂网页的试卷库索引、图片、浏览器模型和幻灯片资源未随源码分发。直接打开 HTML 无法还原课上的交互演示。测试页、验证页和近重复页只用于审计，外部上传页需要额外审核。请勿公开本地生成的 `.loop-private/` 目录。
