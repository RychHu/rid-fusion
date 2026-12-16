# RID Fusion Studio v0.4.0

[![CI](https://github.com/RychHu/rid-fusion/actions/workflows/ci.yml/badge.svg)](https://github.com/RychHu/rid-fusion/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE) · [English guide](README_EN.md)

RID Fusion Studio 是一个面向无人机 Remote ID（RID）研究的可解释多来源观测关联与状态融合原型。仓库包含完整 Python 源码、Windows WPF 桌面界面、统一数据格式、场景模拟、异常检测、算法对比、报告导出和测试。

> 当前项目是研究与专利实施演示原型，不是实际无线电监听设备，也不是执法、适航或空域审批系统。

## 它解决什么问题

同一架无人机的位置、速度和高度可能由不同接收方式产生，数据会出现噪声、漏报、字段缺失和时间差。项目将这些观测转换为统一对象，然后依次执行：

1. 字段规范化与缺失值显式记录；
2. 按目标身份和时间窗进行观测关联；
3. 使用协方差加权生成可解释融合状态；
4. 保留每个结果使用的观测ID、协议贡献和不确定度；
5. 检查身份冲突、重复播放、异常速度、时间倒退和位置跳变；
6. 支持多目标场景、回放、算法对比和报告导出。

注意：Wi-Fi 和 BLE 在这里是 RID 消息承载/观测来源；NR 与 LoRa 是实验扩展来源，不应表述为通用法定 RID 标准。

## 融合流程（Fusion pipeline）

```mermaid
flowchart TD
    S["模拟轨迹与噪声"] --> T["模拟观测"]
    T --> O["RIDObservation"]
    F["CSV / JSON / JSONL"] --> V["逐行校验并记录错误"]
    V --> O
    O --> A["按目标和时间分组"]
    A --> G["检查空间一致性并标记冲突"]
    G --> W["逐字段逆方差加权"]
    O --> E["异常检查"]
    G --> E
    W --> B["物理状态与证据编号"]
    E --> B
    T -.-> H["辅助注意力表征"]
    S -.-> C["用参考真值评估三种算法"]
    G --> C
    B --> R["命令行、桌面端与报告"]
    C --> R
```

导入记录和模拟观测共用 [批量处理流程（batch pipeline）](rid_fusion/pipeline.py)。默认按目标和 `round(timestamp / 0.75)` 分组，以组内第一条观测为位置参考。冲突记录保留在计算中，需要结合原始证据复核。多头注意力（multi-head attention）按目标和末次观测时间分别计算，采用固定种子初始化，尚未训练。天气参数用于辅助表征（auxiliary embedding），不影响物理状态的权重或模拟噪声。

## 模拟结果（Simulation results）

![三种算法水平误差对比](docs/comparison.svg)

每次模拟一个目标，持续 30 秒，步长 1 秒，速度 8 m/s，航向 45°，无风无降水。使用 Wi-Fi、BLE 和实验性 NR，随机种子（random seed）取 42 至 51。下表对每次运行的水平均方根误差（horizontal RMSE）取算术平均，数值越低越好。

| 方法 | 10 次模拟平均值 |
|---|---:|
| 最佳单来源（best single source） | 2.736 m |
| 简单平均（simple average） | 2.988 m |
| 逆方差加权（inverse-variance weighting） | **2.345 m** |

在这组模拟中，逆方差加权（inverse-variance weighting）比最佳单来源（best single source）降低约 14.3%，比简单平均（simple average）降低约 21.5%。实测效果仍需独立参考真值（ground truth）验证。运行 `python scripts/benchmark.py --check` 可重新计算并核对图表。

## 功能

- 单目标与最多 20 目标的可复现实验；
- 5 个后端固定场景，以及桌面端扩展场景模板；
- CSV、JSON、JSONL 观测文件导入与逐帧回放；
- 协方差加权、简单平均、最佳单来源三种方法对比；
- 结构化 JSON、CSV、Markdown 报告；
- 协议特定编码、跨模态注意力语义表征；
- 少样本适配（few-shot adaptation）实验，用同一模拟轨迹上独立留出的样本评价嵌入重建（embedding reconstruction）误差；
- Windows 城市搜索、当前位置与天气参数回填；
- 白色主题 WPF 原生桌面界面。

## 快速开始

需要 Python 3.9+，推荐 Python 3.12。

```powershell
git clone https://github.com/RychHu/rid-fusion.git
cd rid-fusion
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

启动桌面端：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\desktop\Run-RIDFusion.ps1
```

也可以双击根目录的 `启动_RID_Fusion.vbs`。

第一次使用建议打开“融合实验”，保留默认参数并点击“运行融合”。航向角（heading）从正北开始顺时针计量，速度分量（velocity components）依次为东、北、上。

在“数据导入与回放”中，选择文件并点击“导入并分析”。滑块显示截至所选帧（frame）的轨迹。“导出所选文件的分析报告”会按当前选项重新读取文件。单目标模拟报告使用“融合实验”页的参数。

## 命令行

```powershell
# 单目标融合
python -m rid_fusion.desktop_api fusion --duration 10 --seed 42 --protocols wifi_ble_nr

# 三目标场景
python -m rid_fusion.desktop_api multi --duration 10 --count 3 --spacing-m 80

# 导入示例数据
python -m rid_fusion.desktop_api import --path sample_data/observations_example.csv --bucket 1

# 导入后直接导出报告。示例应接收 9 条观测，生成 3 个状态
python -m rid_fusion.desktop_api import --path sample_data/observations_example.csv --format json --output reports/sample.json

# 算法对比
python -m rid_fusion.desktop_api compare --duration 10

# 内置自检
python -m rid_fusion.desktop_api selftest
```

命令输出统一采用：

```json
{"ok": true, "data": {}}
```

## 输入数据

最小字段：

| 字段 | 含义 |
|---|---|
| `uas_id` | 无人机/目标ID |
| `protocol` | `WIFI`、`BLE`、`NR`、`LORA` 或规范化名称 |
| `timestamp_utc` | 观测时间，UTC 秒数 |
| `lat_deg` | 纬度，-90 到 90 |
| `lon_deg` | 经度，-180 到 180 |

高度、三轴速度、RSSI、SNR、测量方差和接收机ID均为可选字段。未知值应留空或使用 `null`，不要用 0 代替未知值。完整说明见 [`sample_data/数据格式说明.txt`](sample_data/数据格式说明.txt) 和 [`sample_data/rid_observation_schema.json`](sample_data/rid_observation_schema.json)。

导入时，`--bucket` 只控制回放帧（replay frame）的宽度。逐行 JSON（JSON Lines）有坏行时，其余有效记录仍参与计算，错误列在 `data.import.issues`。导入报告没有参考真值（ground truth），不提供精度排名。

默认保留所有有效记录。勾选“重复记录只计权一次”或在导入命令中添加 `--deduplicate` 可启用去重（deduplication）。仅当目标、来源时间、协议、接收机和非空记录摘要（record digest）均一致时才排除后续重复项，原始事件仍可核对。JSON 报告记录文件摘要（SHA-256）、无效行、参与计算和被排除的观测编号。重复编号会追加 `#row-N` 以区分。

## 输出解释

- `received_observations`：接收到的有效观测数；
- `associated_groups`：目标ID与时间窗形成的关联组数；
- `fused_states`：生成的融合状态数；
- `uncertainty_m`：依据输入方差计算的水平分散程度，不是真实误差保证；
- `protocol_weights`：不同来源对当前位置结果的计算贡献；
- `evidence_count`：该状态使用的原始观测数量；
- `anomalies`：触发确定性检查规则的事件，不等同于违法或攻击结论。

桌面轨迹图中，灰色虚线是模拟参考轨迹；彩色点是各目标的融合位置。导入数据没有参考真值，因此灰线只表示导入状态连线。

## 项目结构

```text
rid-fusion/
├─ rid_fusion/             Python 核心源码
│  ├─ pipeline.py          文件导入与模拟共用的批处理流程
│  ├─ models.py            统一观测、关联组与融合状态
│  ├─ association.py       时空关联与身份冲突标记
│  ├─ classical_fusion.py  协方差加权融合
│  ├─ anomaly.py           可解释异常检查
│  ├─ importers/           CSV/JSON/JSONL 导入
│  ├─ reporting.py         JSON/CSV/Markdown 报告
│  └─ desktop_api.py       桌面端 JSON 命令接口
├─ desktop/                WPF XAML 与 PowerShell 控制层
├─ sample_data/            示例数据与 JSON Schema
├─ examples/               Python 使用示例
├─ tests/                  核心与 v0.4 回归测试
├─ scripts/                验证和可选 EXE 构建脚本
├─ packaging/              PyInstaller 入口
└─ 启动_RID_Fusion.vbs      Windows 快捷启动入口
```

## 验证与构建

[持续集成（Continuous Integration, CI）](.github/workflows/ci.yml) 在 Linux 和 Windows 上使用 Python 3.9 与 3.13，检查代码格式、自动测试、安装后自检和结果图。Windows 还会调用后端（backend），验证桌面端（WPF）的单目标、多目标绘图及示例文件回放。

```powershell
# 完整验证
.\scripts\validate.ps1 -Python .\.venv\Scripts\python.exe

# 可选：生成便携版后端 EXE
.\scripts\build_backend.ps1 -Python .\.venv\Scripts\python.exe
```

仓库默认只提交源码，不提交 Python 运行时、DLL、`.pyd` 和编译后的 EXE。便携安装包应通过 GitHub Release 单独发布。

## 与低空监管垂类模型的关系

该项目当前主要支撑“RID 多来源数据规范化、关联、融合和统一监管对象生成”的数据底座。它还没有实现真实 ADS-B/视觉/飞行计划接入、空域规则库、向量知识库、RAG 或垂类大模型训练，因此不能单独表述为已经完成低空监管垂类大模型。

## 许可证

[MIT License](LICENSE)
