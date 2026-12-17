# Handwriting Simulate

一个将 **Markdown + LaTeX 数学公式** 转化为逼真手写稿与实拍信纸照片的五阶段流水线。支持中文正文、多行/行内数学公式、表格与矢量插图的手写化生成，并提供 OpenCV 快速合成与 Blender Cycles 物理渲染两种成像后端。

## 效果预览

> 以下示例由第 5 阶段 Blender Cycles 后端在 4096 px 高度下渲染生成（见 `preview/` 目录）：

![多页总览](preview/overview.jpg)

![单页实拍效果](preview/photo_page_01.jpg)

## 五阶段架构

| 阶段 | 目录 | 核心职责 |
| --- | --- | --- |
| **Stage 1 · 版面排版** | `src/stage1_layout/` | 解析 Markdown 与 LaTeX，借助本地 KaTeX + Playwright/Edge 离线提取逐字形、上下标、分式、表格与插图的精确布局 AST（详见 [`src/stage1_layout/README.md`](src/stage1_layout/README.md)） |
| **Stage 2 · 笔画规划** | `src/stage2_strokes/` | 整合个人手写汉字/数学符号样本、Colab SDT 模型生成的汉字轨迹、程序化数学结构（分式线/积分号/求和号/定界符）及手绘插图 |
| **Stage 3 · 书写扰动** | `src/stage3_perturb/` | 按连续书写节奏施加字号、倾角、字距、基线漂移与碰撞回避扰动，保留公式与表格结构约束 |
| **Stage 4 · 落墨栅格化** | `src/stage4_ink/` | 基于弧长与笔压积分绘制 300 DPI 透明墨迹层，并可选导出笔压凹痕（bump）与粗糙度（roughness）PBR 贴图 |
| **Stage 5 · 纸面成像** | `src/stage5_compose/` | 支持 **OpenCV** 实拍/合成纸面快速合成，以及 **Blender Cycles** 纸张微卷、桌面木纹、光照与镜头成像（详见 [`src/stage5_compose/README.md`](src/stage5_compose/README.md)） |

此外还包含：
- `tools/capture_app/`：局域网网页端手写采集与样本管理工具（支持平板手写笔采集）。
- `colab/`：基于 [SDT (CVPR 2023)](https://github.com/dailenson/SDT) 的远程/Colab 汉字手写轨迹生成脚本与 Notebook。
- `tests/`：覆盖清单提取、排版扰动、落墨、信纸拟合、Blender 传参等模块的单元测试。

## 环境准备

1. **Python 3.11+**（已在 Python 3.13 验证）：
   ```bash
   pip install -r requirements.txt
   ```
   > 如本地已安装 `opencv-python`，可不必重复安装 `opencv-python-headless`。Blender Cycles 渲染由外部 Blender 进程完成，宿主 Python 无需安装 `bpy`。

2. **Node.js 18+**（用于 Stage 1 的 KaTeX 离线排版）：
   ```bash
   npm install
   ```
   Stage 1 默认调用本机 Edge/Chromium 离线渲染，如需自定义浏览器路径可设置环境变量 `EDGE_PATH`。

3. **可选依赖**：
   - **Blender 4.5 LTS+**：仅在使用 `--renderer blender` 时需要，可通过 `--blender-bin` 或环境变量 `BLENDER_BIN` 指定可执行文件路径。
   - **Google Colab GPU**：仅在需要用 SDT 从少量参考字生成整篇汉字笔画时使用，见 `colab/sdt_hanzi_generator.ipynb`。

## 快速开始

### 1. 准备自己的文稿与手写样本

由于隐私与体积原因，分享包默认**不包含**原作者的个人手写样本（`data/user_samples/`）、个人信纸实拍图（`data/paper_photos/`）、示例课程论文及 28 MB 的 `Chinese_content.pkl`。

你可以按以下方式运行自己的 Markdown 文稿：

```bash
# 1）启动网页端采集工具，在电脑或平板浏览器录入数学符号与参考汉字
python -m src.cli capture

# 2）无需个人样本也可先用合成纸面 + 回退字体跑通整条渲染管线
python -m src.cli render \
  --paper path/to/your_doc.md \
  --style course_essay \
  --ruled \
  --synthetic-bg \
  --output-dir output/demo
```

### 2. 使用实拍信纸与 Blender Cycles 渲染

将整幅裁切好的横线信纸照片放入 `data/paper_photos/`，然后运行：

```bash
python -m src.cli render \
  --paper path/to/your_doc.md \
  --style course_essay \
  --ruled \
  --ink-style blue-black \
  --renderer blender \
  --samples 32 \
  --photo-height 4096 \
  --output-dir output/rendered_blender
```

只渲染指定页用于快速预览：

```bash
python -m src.cli render --paper path/to/your_doc.md --style course_essay --ruled --renderer blender --pages 1 --samples 8 --photo-height 1600 --output-dir output/preview
```

### 3. 运行单元测试

```bash
python -m unittest discover -s tests -v
```
> 涉及真实个人样本或指定实拍信纸的集成测试会在缺失本地素材时自动跳过。

## 常用 CLI 命令

运行 `python -m src.cli <command> --help` 查看完整参数：

- `inventory`：统计文稿中的汉字、数学符号和 SDT 参考字清单，输出 `data/inventory.json`
- `capture`：启动局域网手写采集 Web 服务
- `qa-contact-sheet`：对生成的汉字笔画生成质检拼图与问题字列表
- `render`：执行 Stage 1–5 完整渲染，输出透明墨迹 PNG、白底预览、实拍 JPG、`overview.jpg` 与 `report.json`
- `adb-install` / `adb-sync` / `adb-reverse`：配合安卓平板采集端进行安装、双向样本合并与端口转发
