# RID Fusion Studio

[![CI](https://github.com/RychHu/rid-fusion/actions/workflows/ci.yml/badge.svg)](https://github.com/RychHu/rid-fusion/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE) · [中文版](README.md)

RID Fusion turns several drone Remote ID (RID) observations into a time-ordered set of position and velocity estimates. For each estimate you can inspect the contributing records, the relative weight of each protocol and any conflicting evidence. Run it from Python, the command line or the Windows desktop client.

**Try it with the included data.** The [sample CSV](sample_data/observations_example.csv) contains nine observations. The default pipeline accepts all nine and produces three states. No radio hardware, API key or trained model is required.

## Install and run

Use Python 3.9 or later in a virtual environment. The backend depends on NumPy. The desktop requires Windows and Windows PowerShell.

```sh
git clone https://github.com/RychHu/rid-fusion.git
cd rid-fusion
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux. Then run

```sh
python -m pip install -e .
rid-fusion selftest
rid-fusion import --path sample_data/observations_example.csv --output reports/sample.json --format json
```

Inspect `data.import.accepted_rows`, `data.import.issues` and `data.state_count` in the console response. Open `reports/sample.json` for the full states. For example, match a state's `used_observation_ids` to the source records, then check `protocol_weights` and `identity_conflict` before interpreting its position.

To launch the Windows client from the repository root, run

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\desktop\Run-RIDFusion.ps1
```

Choose **融合实验** and click **运行融合**. In simulation mode the dashed line represents the reference trajectory. Imported records have no reference trajectory. Their connecting line is only a visual aid. In **数据导入与回放**, choose the file and select **导入并分析**. The slider reveals states through the selected frame. **导出所选文件的分析报告** rereads that file with the current replay exclusion setting. The separate simulation export uses the single-target parameters.

## How fusion works

```mermaid
flowchart TD
    S["Seeded trajectory + sensor noise"] --> T["Simulated tokens"]
    T --> O["RIDObservation"]
    F["CSV / JSON / JSONL"] --> V["Validate rows and record issues"]
    V --> O
    O --> A["Associate by target ID and time bin"]
    A --> G["Check spatial consistency and flag conflicts"]
    G --> W["Inverse-variance weighting per field"]
    O --> E["Anomaly checks"]
    G --> E
    W --> B["Physical states and evidence IDs"]
    E --> B
    T -.-> H["Auxiliary attention embeddings"]
    S -.-> C["Compare three methods against truth"]
    G --> C
    B --> R["CLI / Windows client / Reports"]
    C --> R
```

1. [Import](rid_fusion/importers/files.py) normalises decoded records. [Simulation](rid_fusion/signals.py) provides an alternative input with known reference positions.
2. [Association](rid_fusion/association.py) groups by target ID and `round(timestamp / 0.75)` by default. Adjacent bins stay separate even if the samples are close in time. Equal timestamps preserve input order. Each group uses its first observation as the spatial reference and its last timestamp as the state time.
3. [Physical fusion](rid_fusion/classical_fusion.py) weights each available value by the reciprocal of its variance, then normalises the weights. A measurement with variance 4 m² has four times the influence of one with 16 m². A missing component contributes no weight. Local longitude differences wrap across ±180°.
4. [Anomaly checks](rid_fusion/anomaly.py) flag conflicting locations, repeated evidence, time regressions, excessive speed and jumps. Conflicting observations remain in the estimate. Review the underlying records before trusting a flagged state.
5. The [batch pipeline](rid_fusion/pipeline.py) returns groups, states and events. The [simulation engine](rid_fusion/fusion.py) also produces auxiliary attention embeddings. Each target and end timestamp gets its own sequence of source vectors. The multi-head attention uses seeded, untrained projections. These embeddings and their weather context do not set the physical weights or change simulated sensor noise.

## Reproducible comparison

![Mean horizontal RMSE for three algorithms on ten simulated runs](docs/comparison.svg)

Each run simulates one target for 30 seconds with a 1-second step, speed 8 m/s, heading 45°, zero wind and precipitation, and Wi-Fi, BLE and experimental NR observations. Seeds 42 through 51 are weighted equally. [Evaluation](rid_fusion/comparison.py) matches each estimate to the closest timestamp for the same target, computes horizontal root mean square error (RMSE) in metres, then the chart averages the ten run-level RMSEs.

| Method | Decision rule | Mean RMSE |
|---|---|---:|
| Best single source | Select the lowest reported horizontal variance | 2.736 m |
| Simple average | Equal weight per available value | 2.988 m |
| Inverse variance | Give more weight to lower-variance readings | **2.345 m** |

The weighted estimate reduced mean RMSE by about **14.3%** relative to the best single source and **21.5%** relative to simple averaging in this simulation. The simulator supplies the noise model. Correlated errors, miscalibrated variances or conflicting identities can change the ranking in field data.

```sh
rid-fusion compare --duration 30 --seed 42 --protocols wifi_ble_nr
python scripts/benchmark.py --check
```

The first command shows one seed. The second recomputes all ten and checks the SVG. Run `python scripts/benchmark.py` to regenerate it after reviewing a change. A score with zero matched samples is `null`. An imported file alone cannot establish accuracy.

## Command reference

Use `rid-fusion <command> --help` for options. The equivalent module invocation is `python -m rid_fusion.desktop_api`.

```sh
rid-fusion presets --describe
rid-fusion fusion --duration 10 --seed 42 --protocols wifi_ble
rid-fusion multi --duration 10 --count 3 --spacing-m 80
rid-fusion import --path sample_data/observations_example.csv --bucket 1
rid-fusion export --duration 30 --format md --output reports/run.md
rid-fusion adaptation --seed 42
```

- **Simulation** accepts `wifi`, `wifi_ble`, `wifi_ble_nr` or `all` (adds LoRaWAN). Multi-target mode supports 1–20 targets. The spacing argument controls the radius of the starting circle. Headings increase clockwise from north. Straight tracks sample from zero up to but excluding the requested duration.
- **Replay** uses `--bucket` in seconds to build frames from the first observation. It does not change association bins.
- **Reports** use `--format json|csv|md`. Use `import --path ... --output ...` for recorded data and `export` for simulation. JSON retains evidence and events, CSV gives one row per state, and Markdown gives a readable summary. Use a separate output path. Existing reports at that path are replaced.
- **Adaptation** compares a meta-trained linear projection before and after ten NR examples on up to twenty separate samples from the same simulated trajectory. It evaluates embedding reconstruction, with a separate random baseline. It provides no evidence of cross-city positioning accuracy.
- **Automation** reads the JSON success envelope `{"ok": true, "data": ...}`. Runtime errors return a nonzero exit status and a JSON error on stderr. Invalid command syntax uses argparse help. Check rejected row counts even on success.

## Data contract

Supply UTF-8 CSV with headers, JSON as an array or an object containing `observations` or `rows`, or JSONL with one object per nonblank line. See the [schema](sample_data/rid_observation_schema.json) and [sample](sample_data/observations_example.csv).

| Field | Meaning |
|---|---|
| `uas_id` | Target identity, 1–64 characters |
| `protocol` | Source label such as `WIFI`, `BLE`, `NR` or `LORA` |
| `timestamp_utc` | Numeric UTC seconds, consistent across sources |
| `lat_deg`, `lon_deg` | Latitude in [−90, 90] and longitude in [−180, 180] degrees |
| `alt_m`, `vx_ms`, `vy_ms`, `vz_ms` | Optional altitude in metres [−500, 10000] and east, north, up velocity components in m/s |
| `horizontal_variance_m2`, `vertical_variance_m2`, `velocity_variance_ms2` | Optional positive variances. Import defaults are 100 m², 225 m² and 4 (m/s)² |
| `observation_id`, `receiver_id`, `receive_timestamp_utc` | Optional provenance and arrival time |

Leave missing values blank or use JSON null. Zero is a measurement. Malformed JSONL records and invalid rows appear in `issues` by nonblank record number. A malformed JSON document fails as a whole. Supply stable observation IDs if you need to match evidence across file revisions.

## Python API

```python
from rid_fusion.importers import load_observation_file
from rid_fusion.models import FusionConfig
from rid_fusion.pipeline import process_observations

batch = load_observation_file("sample_data/observations_example.csv")
if batch.issues:
    print(batch.issues)
result = process_observations(batch.observations, FusionConfig())
for state in result["states"]:
    print(state.track_key, state.timestamp_utc, state.protocol_weights)
```

`horizontal_std_m` (console `uncertainty_m`) is the square root of the sum of the two horizontal variance estimates. It reflects the assumed independent noise model. It is neither measured error nor a calibrated confidence radius. Protocol contributions sum across observations from the same protocol. Duplicate observations can therefore bias the estimate. The default file import flags possible replays and retains them. Pass `--deduplicate` to count a repeated source record once. For Python batches, set `FusionConfig(enable_dedup=True)`. The engine constructor defaults to enabling this option. Duplicate detection requires matching target, source time, protocol, receiver and nonempty record digest. Distinct source readings keep their own weights.

JSON import reports include the file SHA-256, rejected rows, used IDs and `excluded_observations`. A repeated supplied ID gains a `#row-N` suffix to keep records distinguishable. CSV labels starting with a formula character get a leading apostrophe for spreadsheet display. Use JSON for exact labels.

## Development and scope

```sh
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
python -m pytest
python scripts/benchmark.py --check
```

[CI](.github/workflows/ci.yml) builds and installs the package, checks style, runs tests, exercises the installed command outside the checkout and verifies the chart on Linux and Windows with Python 3.9 and 3.13. Windows jobs also exercise the WPF client with the backend, draw single and multiple tracks, and step through sample replay frames. On Windows, run `.\scripts\validate.ps1 -Python .\.venv\Scripts\python.exe` for local validation.

The optional Windows build script `.\scripts\build_backend.ps1 -Python .\.venv\Scripts\python.exe` packages and tests the backend. For portable use, copy the contents of `dist/RIDFusionBackend/` into the repository’s `backend/` folder, including the runtime directory. The client prefers that executable over the Python environment.

This is a batch research prototype for decoded observations. It does not capture radio traffic, authenticate aircraft, establish compliance or make enforcement decisions. Wi-Fi and BLE are RID observation sources. NR and LoRaWAN are experimental extensions. Distances use a local approximation. For long paths or polar operations, validate against a geodetic model and independent reference data.

[MIT License](LICENSE)
