# Handwriting Simulate

一个将 **Markdown + LaTeX 数学公式 + 表格** 转化为高拟真手写稿与物理级信纸实拍照片的五阶段流水线。

支持中文正文、行内/独立数学公式（分式、上下标、求和/积分、范数与定界符）、手写表格与矢量插图，内置 **Android 平板压感采集端**、**CASIA 真实手写轨迹检索与韵律建模（Plan B / `planb_v14`）**，以及 **OpenCV 快速合成** 与 **Blender Cycles 4K 物理渲染** 双成像后端。

---

## 效果预览

> 以下成品由公开示例文稿 [`examples/ode_stability_demo.md`](examples/ode_stability_demo.md) 经 `planb_v14` 预设 + 第 5 阶段 Blender Cycles 后端在 4096 px 高度（3 页独立纸张微卷建模）下渲染生成（见 [`preview/`](preview/) 目录）：

![三页总览](preview/overview.jpg)

![首页 4K 物理渲染](preview/photo_page_01.jpg)

![手写表格局部细节](preview/table_crop.jpg)

---

## 核心特性

- **真实笔迹融合（Plan B / `planb_v14`）**
  - 基于 CASIA-OLHWDB `.pot` 在线手写库筛选同一书写者风格连贯的真实汉字轨迹，并经 GPU OCR 校验与笔压重建（[`colab/run_planb_v2_remote.py`](colab/run_planb_v2_remote.py)、[`src/stage2_strokes/pressure_recovery.py`](src/stage2_strokes/pressure_recovery.py)）。
  - 独立筛选更端正、风格一致的标题字库并施加稳态落笔节奏（[`tools/curate_neat_title_hanzi.py`](tools/curate_neat_title_hanzi.py)），模拟人先认真写标题再进入正文书写的习惯。
  - 支持从连续手写表格样本中提取比例/倾角/压感分布，对孤立采集的数字与英文字母进行非破坏性微调（[`tools/tune_math_from_table.py`](tools/tune_math_from_table.py)）。
- **拟人化手写排版与书写节奏**
  - **行尾渐进挤写与公式自然断行（`line_end_squeeze`）**：行尾遇到英文词或行内公式时渐进缩窄字宽与字距，避免出现大片空白；超长行内公式仅在顶层运算符/关系符后安全断行，保护分式、上下标与配对括号完整。
  - **有机不齐布局（`organic_layout`）**：贴近并偶有轻压红线的自然落笔高度、段首缩进与续行左缘漂移、独立公式可变起笔位置与轻微整体倾角、表格同列横向漂移与左松右紧渐进挤写。
  - **学习型行内韵律（`learned_rhythm`）**：基于真实手写统计拟合行首回行偏移、手腕弧度、字宽与间距耦合。
- **Android 平板手写笔采集与同步**
  - 原生 Android 采集端（[`android_capture/`](android_capture/)）支持高采样率手写笔采集数学符号、参考汉字、整页手写表格与信纸实拍图，配合 `adb-install` / `adb-sync` 实现无损双向合并。
- **物理级 4K 纸面成像**
  - **Stage 4**：基于弧长与笔压积分绘制 300 DPI 透明墨迹层，同步生成笔压凹痕（bump）与粗糙度（roughness）PBR 贴图。
  - **Stage 5**：OpenCV 快速实拍/合成成像，以及 Blender Cycles 4K 渲染（逐页独立纸张翘曲与阴影、程序化桌面木纹、自动 OptiX / CUDA / CPU 设备选择）。

---

## 五阶段架构

| 阶段 | 目录 | 核心职责 |
| --- | --- | --- |
| **Stage 1 · 版面排版** | [`src/stage1_layout/`](src/stage1_layout/) | 解析 Markdown 与 LaTeX，借助本地 KaTeX + Edge/Chromium 离线提取逐字形、上下标、分式、表格与插图 AST，完成信纸网格拟合、行尾渐进挤写、安全公式断行与自动分页（详见 [`src/stage1_layout/README.md`](src/stage1_layout/README.md)） |
| **Stage 2 · 笔画规划** | [`src/stage2_strokes/`](src/stage2_strokes/) | 整合 CASIA 真实汉字、端正标题字库、个人手写与表格微调数学符号、SDT 生成汉字、程序化数学结构与手绘插图，叠加笔压恢复与笔势连贯 |
| **Stage 3 · 书写扰动** | [`src/stage3_perturb/`](src/stage3_perturb/) | 施加学习型书写节奏、贴线基线漂移、表格整行联合漂移、公式微倾与严格碰撞回避 |
| **Stage 4 · 落墨栅格化** | [`src/stage4_ink/`](src/stage4_ink/) | 300 DPI 变宽墨迹渲染、笔锋收尖与 PBR 凹凸/粗糙度贴图导出 |
| **Stage 5 · 纸面成像** | [`src/stage5_compose/`](src/stage5_compose/) | OpenCV 信纸合成与 Blender Cycles 4K 3D 物理渲染（详见 [`src/stage5_compose/README.md`](src/stage5_compose/README.md)） |

### 仓库结构

```text
├── src/                    # 五阶段核心管线、风格预设 (writing_style.py)、CLI 与 ADB 桥接
├── android_capture/        # Android 平板手写笔采集端 (Gradle / Java)
├── tools/
│   ├── capture_app/        # 局域网 Web 手写采集与质检工具
│   ├── curate_neat_title_hanzi.py  # 标题端正字库筛选与可视化质检
│   └── tune_math_from_table.py     # 基于手写表格样本的数字/字母比例与压感微调
├── colab/                  # Colab GPU 远程脚本 (CASIA Plan B / SDT / DiffInk)
├── examples/               # 公开示例 Markdown 文稿（对应 preview 展示图）
├── preview/                # 4K Cycles 渲染展示图
└── tests/                  # 137 项单元测试（涵盖排版、扰动、落墨、信纸与 ADB 同步）
```

---

## 环境准备

1. **Python 3.11+**（已在 Python 3.13 验证）：
   ```bash
   pip install -r requirements.txt
   ```
   > 如本地已安装 `opencv-python`，无需重复安装 `opencv-python-headless`。Blender Cycles 由外部 Blender 进程执行，宿主 Python 无需安装 `bpy`。

2. **Node.js 18+**（用于 Stage 1 的本地 KaTeX 离线测量）：
   ```bash
   npm install
   ```
   默认自动查找本机 Edge / Chromium，如需自定义浏览器路径可设置环境变量 `EDGE_PATH`。

3. **可选组件**：
   - **Blender 4.5 LTS+**：使用 `--renderer blender` 时需要，可通过 `--blender-bin` 或环境变量 `BLENDER_BIN` 指定路径。
   - **Google Colab GPU**：需要从 CASIA `.pot` 提取筛选字库或用 SDT 生成整篇汉字时使用（见 `colab/`）。
   - **Android 平板 + ADB**：需要高采样率压感笔录入数学符号/表格时使用（见 [`android_capture/README.md`](android_capture/README.md)）。

---

## 快速开始

### 1. 零个人数据快速跑通整条管线

出于隐私与体积考虑，开源仓库**不包含**原作者的个人手写样本（`data/`）、个人信纸照片及课程论文原文。你可以直接用自己的 Markdown 文档和合成纸面跑通渲染：

```bash
# 1) 生成文稿字表（course_essay / planb_v14 校验覆盖所需；若仅用 --style legacy 可跳过）
python -m src.cli inventory --paper examples/ode_stability_demo.md

# 2) 使用仓库自带示例文稿 + 合成横线纸 + 回退字体预览整条管线
python -m src.cli render \
  --paper examples/ode_stability_demo.md \
  --style course_essay \
  --ruled \
  --synthetic-bg \
  --output-dir output/demo
```

### 2. 采集自己的手写符号与信纸

```bash
# 方式 A：启动局域网 Web 采集工具
python -m src.cli capture

# 方式 B：配合 Android 平板采集端安装与双向同步
python -m src.cli adb-install
python -m src.cli adb-sync
```

将整幅裁切好的横线信纸照片放入 `data/paper_photos/`，准备好 `data/user_samples/` 样本库后，即可使用实拍纸面与 Blender Cycles 4K 渲染：

```bash
# 使用 planb_v14（需准备 CASIA Plan B 样本库并设置 HANDWRITING_PLANB=1）
# PowerShell: $env:HANDWRITING_PLANB = "1"
# Bash:       export HANDWRITING_PLANB=1
python -m src.cli render \
  --paper path/to/your_doc.md \
  --style planb_v14 \
  --seed 42 \
  --ink-style blue-black \
  --renderer blender \
  --device auto \
  --samples 32 \
  --photo-height 4096 \
  --output-dir output/rendered_cycles
```

快速预览单页：

```bash
python -m src.cli render \
  --paper path/to/your_doc.md \
  --style course_essay \
  --ruled \
  --renderer opencv \
  --pages 1 \
  --output-dir output/preview
```

### 3. 运行测试

```bash
python -X utf8 -m unittest discover -s tests -v
```
> 依赖本地私有文稿、实拍信纸或完整个人字库的集成测试在洁净克隆环境下会自动跳过，其余核心单元测试可直接通过。

---

## 常用 CLI 命令

运行 `python -m src.cli <command> --help` 查看完整选项：

- `inventory`：统计文稿中的汉字、数学符号与参考字清单
- `capture`：启动局域网手写采集 Web 服务
- `qa-contact-sheet`：生成汉字笔画质检拼图与异常字列表
- `render`：执行 Stage 1–5 完整渲染（支持 `legacy` / `course_essay` / `planb_v14` 预设与 `opencv` / `blender` 后端）
- `adb-install` / `adb-sync` / `adb-reverse`：Android 采集端安装、双向合并同步与端口转发

---

## 隐私与许可说明

- 本仓库仅开源程序代码、工具脚本与去敏展示预览图，不包含任何个人手写样本数据、原始课程论文或第三方数据集（CASIA-OLHWDB 等需由用户自行按官方协议获取）。
- 本项目基于 [MIT License](LICENSE) 开源。
