# 第 5 阶段 · 信纸实拍渲染

在项目根目录运行。原命令默认用 OpenCV，保持 `output/rendered` 和原有的实拍、合成背景选项。选择 `--renderer blender` 时默认写到 `output/rendered_blender`。两种方式都沿用第 1 至 4 阶段的笔迹生成流程。

## 用 Cycles 渲染课堂小论文

```powershell
python -m src.cli render --paper "论文/矩阵条件数与数值计算的稳定性_课堂小论文版.md" --style course_essay --ruled --ink-style blue-black --renderer blender --blender-bin "D:\Blender\blender.exe" --seed 42 --device auto --samples 32 --photo-height 4096 --save-blend --output-dir output/rendered_v12_blender
```

只看构图时可以用下面的低采样命令。单页使用原文页号，机位和形变由种子与页号共同决定。需要逐字节回归时请比较第 4 阶段 PNG。即使机位和纹理相同，Cycles 输出的最终 JPEG 也可能有细微像素差异。

```powershell
python -m src.cli render --paper "论文/矩阵条件数与数值计算的稳定性_课堂小论文版.md" --style course_essay --ruled --ink-style blue-black --renderer blender --pages 2 --samples 8 --photo-height 1600 --output-dir output/blender_preview
```

- 已在 Blender 4.5 LTS 上验证。依次查找 `--blender-bin`、环境变量 `BLENDER_BIN`、PATH、Windows 下的 `D:\Blender\blender.exe`。显式路径错误时直接报错。系统 Python 无需安装 bpy，Blender 自带的 Python 也无需安装 OpenCV。
- `--device auto` 按 OptiX、CUDA、CPU 的顺序选取能枚举到的设备。可指定 `optix`、`cuda` 或 `cpu`。若已选中的 GPU 在渲染时发生驱动或显存错误，命令会报错，可用 `--device cpu` 重试。
- `--photo-height` 控制相机输出的像素高度，宽度按 A4 比例计算。默认输出 2896 × 4096。第 4 阶段仍生成 300 dpi 的 2480 × 3508 墨迹，改变照片尺寸不会重新定义字距或笔宽。
- `--paper-photos` 指向信纸目录。优先使用 `20261213T145857009746Z_0deb16bafb4c.jpg`，该文件缺失时查找整幅画面都是信纸且能识别栏线的图片。带桌面边框的照片会破坏整页 UV 对齐，需事先裁到纸面。Blender 模式与 `--synthetic-bg`、`--no-stationery-fit` 互斥。
- `--pages 1,3` 只生成指定页。建议预览单独使用输出目录，每次的 `report.json` 只记录本次选页，旧照片不会自动清理。至少两页时生成本次的 `overview.jpg`。

## 输出与场景

| 文件 | 用途 |
| --- | --- |
| `photo_page_NN.jpg` | 经轻微镜头边缘衰减、锐化和传感器颗粒处理的最终照片，JPEG 质量 96，4:4:4 |
| `stationery_albedo.png` | 去除原始大范围照明差异的整幅信纸，保留原始像素位置 |
| `ink_rgba_page_NN.png`、`flat_page_NN.png` | 透明墨迹和白底预览 |
| `bump_page_NN.png`、`roughness_page_NN.png` | 自动导出的笔压凹痕和粗糙度，不必另加 `--export-pbr` |
| `page_NN.blend` | 加 `--save-blend` 后，按文档顺序保存第一张选中页，五张纹理全部内嵌 |
| `report.json` | 记录设备、采样、版本、各页耗时和输出路径。每页 `background.corners` 为相机投影的四角坐标，单位为像素，从左上顺时针排列 |

打开场景后按 F12 可查看 Cycles 原始结果。实体视图只显示几何与基础材质色。要在相同机位换一页，在手稿材质中一起替换 `Ink | straight RGBA`、`Nib indentations` 和 `Dry ink roughness` 三张纹理，后两张保持 Non-Color。最后的相机处理和 JPEG 编码在外部 Python 中完成。CLI 每次从脚本重建场景，自行调整的 .blend 不会被当作输入。

## 实现与验证

1. `blender.py` 在排版前确定信纸。原图的校徽、红线和页码框参与定位。对空白像素做加权平滑，以局部纸色估算每通道原光照，再归一到统一纸白。该过程是单照片估计，细微原纸纹与局部色差会保留。
2. 每次命令只启动一次 Blender，临时清单使用绝对路径。每页重置场景，避免长文档累计纹理和网格。纸张、笔迹、凹痕和粗糙度都按同一套归一化 UV 取样，再由网格一起变形。纹理原始分辨率可以不同。
3. `cycles_scene.py` 构造 210 × 297 mm 的手稿和两张垫纸。手稿厚 0.1 mm，边角微卷。浅黄木桌的年轮与纤维同时控制颜色和表面法线。左上暖色面光与冷色环境光共同照明。相机根据变形后四角调整焦距和移轴，光圈设为 f/13，保留公式细节。
4. 宿主端只读取本次 Blender 进程的临时 PNG 和结果清单。脚本失败时返回错误，避免把上次的同名照片记入新报告。

默认测试通过模拟进程覆盖命令行和批量传参。加入真实 CPU 渲染可在 PowerShell 中运行以下命令，需要 Blender、川大信纸和项目已有的排版依赖。

```powershell
$env:RUN_BLENDER_TESTS = '1'
python -m unittest discover -s tests -v
```
