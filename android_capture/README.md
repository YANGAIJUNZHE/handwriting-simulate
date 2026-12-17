# 手写采集

在项目根目录用 PowerShell 运行。默认 APK 位于 `android_capture/app/build/outputs/apk/debug/app-debug.apk`，支持 Android 8.0 及以上系统。

```powershell
python -m src.cli adb-install
python -m src.cli adb-sync --dry-run
python -m src.cli adb-sync
python -m src.cli render --seed 42
```

平板需开启 USB 调试并授权这台电脑。连接多台设备时，使用 `adb devices` 查看序列号，给命令追加 `--serial DEVICE`。安装支持 `--apk PATH` 和 `--no-launch`。应用也能直接安装使用，首次启动会从 APK 读取内置清单。ADB 安装推送的清单优先，重新生成的 QA 文件也可通过再次安装送到平板。

在数学页为每项写三份，点缩略图可确认删除某份。参考字和补录每字保存一份，再次保存会更新该字。仅手写笔默认开启，点一次切到笔加触控。未保存的草稿只保留在内存，退出应用前请保存。拍照时尽量保留纸张四角和一圈桌面。

## 文件与合并

平板目录是 `/sdcard/Android/data/com.handwriting.capture/files/handwriting_capture/`。卸载或清除应用数据前请先同步。同步时请暂停书写和电脑端网页采集，避免两个写入同时发生。

- `adb-install` 执行覆盖安装，推送清单、可选 QA 文件和电脑端的样本。平板已有同名且修改时间相同或更新的样本文件会保留。参考图和清单按一组判断。对于修改时间较早的平板采集文件，安装前会在临时目录合并两端记录。
- `adb-sync` 先在临时目录校验 JSON、参考图和 JPEG，再合入电脑的 `data/`。数学变体按 ID 去重。补录和参考字按每字的 `created_at` 取较新者，参考图跟随同一条记录。建议两端开启自动校时。相同 ID 或相同时间的记录内容冲突、同名照片内容冲突都会中止导入。已有的 Colab 生成结果优先使用电脑副本。
- 两个命令都不会把一端的删除操作传播到另一端。已在两端保存的数学变体可能在下一次合并时重新出现。`--dry-run` 显示合并后的预期覆盖率，不改电脑采集目录。
- 收集齐参考字后，将 `data/inventory.json` 和 `data/user_samples/sdt_refs/` 中 20 张 PNG 供 `colab/sdt_hanzi_generator.ipynb` 读取。参考图需先经过模型生成轨迹，补录字和数学样本则可直接用于渲染。

如果需要网页采集，在一个终端运行 `python -m src.cli capture`，另一个终端运行 `python -m src.cli adb-reverse`，平板浏览器打开 `http://127.0.0.1:8765/`。自定义端口时两条命令用相同的 `--port`。

## 构建与测试

```powershell
.\android_capture\build.ps1 --offline clean testDebugUnitTest assembleDebug
python -m unittest discover -s tests -v
```

脚本调用本机已缓存的 Gradle 8.11.1，使用 JDK 21、SDK 35 和 Build Tools 35.0.0。SDK 路径在 `local.properties`。调试签名保存在项目的 `.android/`，请保留这份密钥以便后续覆盖安装，不要公开分发密钥。

若 Windows 只读环境在 javac 关闭 JAR 时提示 `AccessDeniedException`，可运行 `.\android_capture\build.ps1 -Isolated --offline --no-daemon clean testDebugUnitTest assembleDebug`。首次会把 SDK 35、工具和本机 Gradle 依赖缓存复制到项目的忽略目录，构建结束后恢复 `local.properties`。

JVM 测试用应用的存储类将合成笔画写到 `app/build/test-exports/`。Python 测试优先使用这份导出，在未构建 Android 项目时读取同一测试生成的 `fixtures/jvm-export.zip`。这些样本仅用于格式和数据流测试，不代表真实字形。
