# 从论文到整页笔画

在项目根目录运行 `python -m src.stage1_layout.extractor`，默认读取 `src.config.PAPER_MD`，生成未扰动的 `output/layout_ast.json`。可用 `--include-appendix` 保留附录，`--ruled-paper` 使用横线纸，`--output` 指定其他输出路径。脚本使用本地 KaTeX 字体与 Edge，浏览器离线运行。自定义浏览器路径可设置 `EDGE_PATH`。

```python
from src.config import OUTPUT_DIR
from src.stage2_strokes import StrokePlanner
from src.stage3_perturb import perturb_layout
from src.storage import read_json

layout = read_json(OUTPUT_DIR / "layout_ast.json")
changed = perturb_layout(layout, seed=42)
planner = StrokePlanner(seed=42)
plans = [planner.plan_page(page) for page in changed["pages"]]
```

先扰动字形框，再生成笔画。`plans` 中的字典可直接序列化，也可以逐页调用 `plan_page`。要在内存中重新排版，可调用 `src.stage1_layout.extractor.extract_layout()`。

## 坐标和来源

- 各页从 0 编号，左上角为原点，x 向右、y 向下。字形框 `x, y, w, h` 表示墨迹位置和尺寸，单位为目标像素。`baseline_y` 是排版基线，`font_size_px` 是原字号。`line_id` 将行内公式及其各级上下标归到同一书写行。`eq_id` 可在本页 `equations` 中查到原始 TeX。
- `symbol_id` 用作样本键。数学负号 `−` 的键是 `-`，双竖线统一用 `‖`。伸缩定界符、分式线、积分号、求和号和帽形重音只在 `structures` 中绘制。图框的 `alt` 参与原清单计数，纸面只写图和图注。`series` 来自表 1。
- 上下标的 `script_base_id` 指向底数末尾的字形或结构。例如 `\left(t^{i-1}\right)^2` 中，`i-1` 关联 `t`，`2` 关联右括号。扰动时两组上标分别计算可用宽度。
- 扰动返回新对象，原坐标在 `original`。`fallback_glyphs` 的宽高已包含缩放和碰撞修正。渲染时将字形墨迹适配到最终框，围绕中心应用水平切变 `shear` 和顺时针角度 `angle`（度），无需再次应用 `scale`。`strokes` 的 `[x, y, p]` 已是最终坐标，p 为 0 到 1 的笔压。
- `coverage_stats` 按字形计数。`user_samples` 是 `hanzi_override` 与 `math_symbols` 之和，再加 `sdt`、`builtin_math`、`builtin_label`（缺省为 0）和 `font_fallback` 得到 `total_glyphs`。图内文字也计入相应来源，`figure_*` 是这部分的明细，汇总时不重复相加。`structures` 单独计数，包含整张矢量图。
- 采样目录默认是 `data/user_samples`。数学符号和汉字补录直接读采集应用的格式。`hanzi_strokes.json` 可用 `{"字": [{"strokes": [[[0, 0, 0.6], [1, 1, 0.8]]]}]}` 表示一个或多个候选。每条笔画单独成组，采集时间戳不进入绘图计划。

## V2 的书写与落墨

`python -m src.cli render --seed 42 --output-dir output/rendered_v2` 生成完整文稿。只重绘一页时可追加 `--pages 6`。同一字符的多个笔迹候选会避开上次使用的版本，CLI 会回放前面各页的选样。直接调用 `plan_page` 时，按页序复用同一个 `StrokePlanner` 可复现这个历史。

正文保留 DOM 的起点 `origin_x` 与逻辑字宽 `advance`，再按连贯的字号、倾斜、字距、基线和笔压状态逐字推进。公式作为整体预留空间。较高的分式和求和式会按纸张红线间距缩小，分数线净空另行检查。表格以单元格为单位移动，保留表头和上下边线。

计划中的笔压保持原始值。落墨时每页按笔迹来源积分，以弧长给笔压的一阶和二阶矩加权，再以约 0.45 px 的等距样本计算起收笔。`python -m unittest tests.test_v2_realism -v` 检查数字倾角与横向残差、连续字距、实际笔宽、图内来源和版面净空。真实样本与指定信纸缺失时，实稿测试会跳过。

排版器依赖当前锁定的 KaTeX 语法树和 HTML 结构。更换 KaTeX 版本后可运行 `python -m unittest tests/test_inventory_and_capture.py tests/test_stage1_to_3.py`，检查原文计数、公式逐项映射及笔画覆盖率。
