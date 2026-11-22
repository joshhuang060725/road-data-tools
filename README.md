# Road Data Tools

車載前鏡頭資料的「自動標註 → 人工修正 → 匯出訓練資料」工具組。

| 目錄 | 用途 | 執行環境 |
|---|---|---|
| [`road_data_viewer/`](road_data_viewer/) | **Road Data Studio**：本機網頁標註／審核工具（瀏覽器介面 + Python 服務器） | Python 3.10+ 標準庫 |
| [`road_data_pipeline/`](road_data_pipeline/) | 自動標註流程（teacher 模型推論、車頭方向、追蹤 ID、關鍵幀、3D 路面位置）與網頁用的推論 worker | Python 3.12 + torch / ultralytics / opencv |

標註類別：0 車輛（12 個 3D 角點 + 前後中點）、1 行人（17 點）、2 車道線（15 點）、3 路標、4 卡車、5 機車（只有框）。

## 快速開始

只用標註工具（不需推論）：

```bash
cd road_data_viewer
python3 run_viewer.py --root /path/to/dataset_finish --port 8766 --open-browser --no-relabel
```

要用推論功能：

```bash
cd road_data_pipeline
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 目錄結構

```text
.
├── README.md / HANDOFF.md / ROADMAP.md   總覽、交接說明、技術路線
├── road_data_viewer/                      標註工具（只用標準庫）
│   ├── run_viewer.py                      HTTP 服務器 + API
│   ├── index.html                         整個前端（無建置步驟）
│   ├── lane_geometry.py                   車道線幾何（viewer 與 pipeline 共用）
│   └── start_mac.command / start_windows.bat
└── road_data_pipeline/                    自動標註流程
    ├── run_pipeline.py                    流程 runner（各階段的進入點）
    ├── run_mac_dataset_pipeline.sh        Mac 預設路徑的包裝腳本
    ├── relabel_worker.py                  給標註工具用的常駐推論 worker
    ├── mac_dataset_audit.py … add_world_positions.py   各流程階段（見 pipeline HANDOFF）
    ├── label_store.py / camera_model.py / car_rigid.py / frame_pitch.py / …   共用模組
    ├── pose_project/src/                  行人遮擋關節補全模型
    ├── legacy/                            已併入 build、不在預設流程的舊補強腳本
    └── tools/                             除錯／預覽用小工具
```

## 未包含在此倉庫的檔案

以下檔案不公開，需自行放到對應位置：

| 位置 | 內容 |
|---|---|
| `road_data_pipeline/models/` | `yolo11n.pt`、`yolo11x.pt`、`yolo11m-pose.pt`、`yolo11n-pose.pt`（可從 [Ultralytics](https://github.com/ultralytics/ultralytics) 下載）；車輛關鍵點 teacher `carkeypoint-*.onnx`、行人遮擋補全 `checkpoint.pt` |
| `road_data_pipeline/calibration/` | `sensing_front.json`（相機校正）、`sensing_front.fitted.json`（由 `camera_model.py --dump` 產生）、`car_template.json`（由 `car_rigid.py` 學習） |

資料集、預覽圖與冒煙測試資料含真實道路影像，同樣不在倉庫內。

## 文件

- [HANDOFF.md](HANDOFF.md)：整體架構、資料流程、本輪功能與已知問題
- [ROADMAP.md](ROADMAP.md)：技術路線（分階段的改進計畫）
- [road_data_viewer/README.md](road_data_viewer/README.md)：操作說明與快捷鍵
- [road_data_viewer/HANDOFF.md](road_data_viewer/HANDOFF.md)：程式結構與 API
- [road_data_pipeline/HANDOFF.md](road_data_pipeline/HANDOFF.md)：流程各階段、模型與 worker 協定
