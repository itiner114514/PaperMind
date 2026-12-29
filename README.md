# PaperMind

从实拍数学试卷中定位题目、说明和答题区，识别文字行，并把文字与所属区域关联起来。复核人员可以在网页上补框、调整边界、修改文字，提交到本机 Label Studio。系统把复核过的训练页转成检测标签和 OCR 样本，供后续复训与验证使用。

本仓库公开源代码、依赖清单、配置和运行说明。为保护隐私，仓库不包含试卷原图、逐行转录、人工标注记录、账号信息和课堂材料。模型权重通过 GitHub Releases 单独提供。预测缓存和复训数据需另行准备。

## 下载并运行模型

[打开 GitHub Releases](https://github.com/itiner114514/PaperMind/releases/tag/weights-v1) 选择权重。GitHub 页面上的 **Code → Download ZIP** 只含源码。下面的 ZIP 解压到仓库根目录，也就是本 README 所在目录。请使用新检出的源码，避免覆盖已有的实验文件。

| 下载 | 用途 |
| --- | --- |
| [融合主模型 Advance，22.1 MiB](https://github.com/itiner114514/PaperMind/releases/download/weights-v1/papermind-advance.zip) | 推荐用于整页解析。1280 单尺度检测，结合 OCR 文字行、候选框校正和版面关系，输出 JSON 和网页预览。 |
| [工作台模型 F2，23.7 MiB](https://github.com/itiner114514/PaperMind/releases/download/weights-v1/papermind-F2.zip) | 960 输入的版面检测器和微调后的 OCR 识别头，供本机反馈工作台使用。 |
| [其他六个对照版本，141.9 MiB](https://github.com/itiner114514/PaperMind/releases/download/weights-v1/papermind-reference.zip) | D0、R1、F1、R2、R3、F3 的检测器与识别头。配合 F2 可比较七版模型。 |
| [浏览器 YOLO，36.6 MiB](https://github.com/itiner114514/PaperMind/releases/download/weights-v1/page.onnx) 和 [输入配置](https://github.com/itiner114514/PaperMind/releases/download/weights-v1/page.json) | ONNX 格式的单尺度视觉分支。仅输出检测候选框，后处理见 [infer.js](PaperMind-课堂短讲/离线演示/web/infer.js)。不包含 OCR 或融合逻辑。 |

### 用一张自己的试卷测试

以下示例使用 macOS、Python 3.11 和 uv。先把试卷另存为仓库根目录下的 `exam.jpg`。在仓库根目录执行以下命令安装依赖和上游公共基础权重，首次运行需要联网。只做推理无需下载训练数据或安装 Label Studio。

```bash
cd PaperMind
bash scripts/setup.sh
cd ..
```

**整页解析**。下载融合主模型并核对文件摘要，再运行推理。若已手动下载，可跳过前两行下载命令。输出目录需要是新目录。

```bash
base=https://github.com/itiner114514/PaperMind/releases/download/weights-v1
curl -fL --retry 3 "$base/papermind-advance.zip" -o papermind-advance.zip
echo 'd561b3c81361c6e66961a50a35ce95c1f886b65adc83063fc836dc549c5c348a  papermind-advance.zip' | shasum -a 256 -c - && unzip -n papermind-advance.zip
cd PaperMind
.venv/bin/python -m advance.parse ../exam.jpg --out ../result-advance
cd ..
```

浏览器打开 `result-advance/index.html` 查看预览，完整结果在 `result-advance/document.json`。公开权重附带仅供推理的版本清单，保留实际调用的分支及校验信息。训练阶段的所有候选模型和实验缓存未打入此包。

**复核工作台模型**。单独运行 F2 只需要上面的环境和 F2 包，不依赖 Advance。下列命令从仓库根目录执行。

```bash
base=https://github.com/itiner114514/PaperMind/releases/download/weights-v1
curl -fL --retry 3 "$base/papermind-F2.zip" -o papermind-F2.zip
echo '6af108a84f4e1aec13f983d725ed8ad90fa08dd2dd9e142497088d19b9026e54  papermind-F2.zip' | shasum -a 256 -c - && unzip -n papermind-F2.zip
cd PaperMind
.venv/bin/python -m loop.infer ../exam.jpg --model F2 --out ../result-F2.json
cd ..
```

JSON 中的 `boxes` 依次给出左上角和右下角的像素坐标、置信度、类别编号，`lines` 给出文字行坐标和文本。解压对照包后，可将命令中的 F2 替换为对应版本并更换输出文件名。

[全部文件的 SHA-256 摘要](https://github.com/itiner114514/PaperMind/releases/download/weights-v1/SHA256SUMS.txt) 可用于校验下载。请只加载来源可信、校验通过的模型。YOLO 和 PaddleOCR 的上游许可文本随 ZIP 附送。实验数据来源包括 [ExamOCRBench](https://huggingface.co/datasets/jiangxuhao/ExamOCRBench) 和 [jz315 的中文试卷题目区域数据](https://huggingface.co/datasets/ccace/chinese-exam-question-regions)，相关图片与标注不随权重分发。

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
