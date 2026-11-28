# 交接說明：自動標註流程（road_data_pipeline）

整體流程與標註工具見上層的 [../HANDOFF.md](../HANDOFF.md)。

## 環境

- Python 3.12。套件見 `requirements.txt`（本機實際版本：torch 2.15、ultralytics 8.4、opencv-python 5.1、numpy 2.5、pillow 13）。
- `.venv` 不能搬到別台機器，要重建：

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

- 裝置：Mac 用 `--device mps`，Windows 用 `--device cuda`（請裝對應 CUDA 版的 torch），也可以用 `cpu`。
- 環境變數（都有預設值）：
  - `ROAD_MODEL_DIR`：預設 `road_data_pipeline/models`
  - `ROAD_POSE_PROJECT`：預設 `road_data_pipeline/pose_project`（舊版 build 的預設是 `D:/Lab/...`，已改掉；`ROAD_LAB_ROOT` 不再使用）
  - 個別模型可再用 `ROAD_CAR_MODEL`、`ROAD_PERSON_DETECTOR`、`ROAD_PERSON_CROP_POSE`、`ROAD_VEHICLE_DETECTOR`、`ROAD_COMPLETER` 覆蓋。

## 模型（`models/`，約 170 MB，不在倉庫內，需自行放入）

| 檔案 | 用途 |
|---|---|
| `carkeypoint-20251209-StableDiffusion-Rep-9_4GFlops.onnx` | 車輛／車道線／路標 teacher（車輛 12 角點） |
| `yolo11n.pt` | 行人偵測（PersonStage 第一步） |
| `yolo11m-pose.pt` | 行人裁切放大後的 17 點姿態 |
| `yolo11x.pt` | 卡車／機車（COCO truck、bus、motorcycle） |
| `checkpoint.pt` | 行人遮擋關節補全（`pose_project/src/train_occluded_skeleton.py`） |
| `yolo11n-pose.pt` | 舊版行人流程，保留備用 |

## 執行流程

```bash
# Mac（SRC/OUT 路徑寫在腳本裡）
./run_mac_dataset_pipeline.sh                                 # 全部階段
./run_mac_dataset_pipeline.sh --stages tracks,world           # 只跑部分階段
./run_mac_dataset_pipeline.sh --stages build --packages <pkg>

# 通用
.venv/bin/python run_pipeline.py --source SRC --output OUT --device mps|cuda|cpu [--stages ...] [--packages ...]
```

標註工具的任務頁也能啟動同一個 runner。階段（固定照這個順序執行；已是最新的資料包會跳過，中斷後可直接重跑）：

| 階段 | 腳本 | 產出（在 `OUT/pose_dataset/` 下） |
|---|---|---|
| audit | `mac_dataset_audit.py` | `OUT/recording_audit.json`、`OUT/can_context/`（相機與 CAN 時間配對） |
| links | （runner 內） | 找出完整的 camera 資料包，不建 symlink |
| build | `build_vehicle_person_pose.py`（+ `person_stage.py`、`camera_car_structure.py`） | `labels/<split>/<pkg>.txt`、`packages/<pkg>.json` |
| heading | `add_vehicle_heading.py` | 車輛／卡車的前後中點、`heading_reports/` |
| check | `check_vehicle_person_pose.py` | `validation.json`、預覽圖 |
| tracks | `add_track_ids.py` | `tracks/<split>/<pkg>.json`（追蹤 ID，不改標籤） |
| keyframes | `select_keyframes.py` | `keyframes/<split>/<pkg>.json`、`keyframes_summary.json`（人工標註／YOLO 訓練用的關鍵幀；依 CAN 累積行駛 4 m 或轉向 3° 取一幀，間隔 3～30 幀、停車 150 幀；沒有 CAN 時每 10 幀。dataset1116：117,318 幀中選 10,185 幀） |
| world | `add_world_positions.py`（+ `car_rigid.py`、`frame_pitch.py`） | `world/<split>/<pkg>.jsonl`（每幀俯仰修正、車輛路面位置） |

- 流程執行中會建立鎖檔 `pose_dataset/.pipeline_lock.json`，同時只能跑一個。
- 退出碼：0 成功、1 階段錯誤、2 參數錯誤、3 已鎖定、143 取消。

## 其他檔案

| 檔案 | 用途 |
|---|---|
| `label_store.py` | 每包一個標籤檔的讀寫，以及共用訓練匯出重排（`export_training_row` / `training_data_yaml`）；只用標準庫。內部 56 欄格式不變。 |
| `camera_model.py` | 相機模型（針孔 + 一參數除法畸變 + 高度與 yaw/pitch/roll）。`--dump` 會產生 `calibration/sensing_front.fitted.json` 給網頁用 |
| `car_rigid.py` | 學習／擬合車輛剛體模板（`calibration/car_template.json`） |
| `frame_pitch.py` | 每幀俯仰修正：有車道線時用車道線平行性估計，沒有時用 CAN 縱向加速度 |
| `relabel_worker.py` | 標註工具的常駐推論 worker（見下一節） |
| `lane_track.py` | 網頁「車道線追蹤」的演算法（worker op `track_lane`） |
| `legacy/add_vehicle_types.py`、`legacy/add_missing_persons.py` | 舊的單獨補強步驟；功能已併入 build，不在預設流程中（保留給舊資料補跑，`--revert` 可還原） |
| `tools/preview_world.py` | 畫出 world 結果的預覽圖 |
| `pose_project/src/train_occluded_skeleton.py` | 行人遮擋關節補全的模型定義與訓練（build 透過 `ROAD_POSE_PROJECT` 載入 `Completer`） |
| `calibration/` | `sensing_front.json`（校正原始資料）、`sensing_front.fitted.json`、`car_template.json`（不在倉庫內） |
| `smoke/` | 小型冒煙測試資料（含實車影像，不在倉庫內） |

`../road_data_viewer/lane_geometry.py`（只用標準庫）由 `add_track_ids.py` 與 `lane_track.py` 透過 `sys.path` 共用，搬動時要一起改。

改了相機校正後要重新產生 fitted 參數，並重跑 `world` 階段：

```bash
.venv/bin/python camera_model.py calibration/sensing_front.json --dump
```

## relabel_worker 協定

由 `road_data_viewer/run_viewer.py` 以子行程啟動，透過 stdin/stdout 交換 JSON lines，**不寫任何檔案**。

1. 啟動：worker 先輸出 `{"progress": ...}`，最後輸出 `{"ready": true}`，或帶 `error` 的 `{"ready": false}`。
2. 請求：每行一個請求，`op` 決定處理方式：
   - 沒有 `op`：重新自動標註（`image`、`mode` full/region、`classes`、`attempt`…）。
   - `complete_car`：剛體補點。先試模板擬合，條件是 ≥5 點、分布在 ≥2 層、殘差 ≤ 框高 8% 或 ≤ 6 px；不合格就退回逐層幾何補點。
   - `fit_car`：只回傳模板擬合結果，給網頁畫疊圖。
   - `transfer_car`：結構套用。從來源幀建立這台車的 3D 形狀，再對目標幀擬合位置與方向。
   - `track_lane`：車道線追蹤（`lane_track.py`）。從一幀的線（`seed`）或上一段的 `state` 開始，依序處理 `targets`。每幀先用光流的法向分量預測（沿線方向的流動不採用，所以線不會往下滑出畫面），再吸附到門檻 0.10 的 teacher 車道線，並保留起點幀使用者與模型之間的橫向偏差；模型沒有偵測到時，改用線兩側的影像剖面與前一幀比對。連續 5 幀只靠光流、線離開畫面、碰到其他已標的線時停止。回傳 `items`（mode：model／image／flow／kept／same）、`state`、`reason`、`joined`。

角點可以落在影像外半張圖以內（`OFF_IMAGE = 0.5`），最後由輸出端夾回邊界。

## 地雷

- 12 槽物件訓練匯出已於 2026-11-28 實作在 `label_store`，viewer 直接匯入：內部 `0→0 car、4→1 truck、1→2 person、5→3 motorcycle`；車道線／路標不匯出。`legacy` 仍可選舊 17 槽。
- `output_row` 只有 `label_store` 一份實作，viewer 直接匯入；影像外點夾回邊界後設 v=0。
- `camera_model.py` 有改時，`road_data_viewer/index.html` 的相機模型移植也要改。
- `run_pipeline.py` 的 `STAGES` 改了時，`run_viewer.py` 的 `PIPELINE_STAGES` 也要改。
- 標籤一律 56 欄（類別、框 4 欄、17 組 x y v），沒用到的點填 `0 0 0`。
- 外接碟是 exFAT（每個檔至少佔 256 KB），不要再產生一幀一檔的輸出；要訓練請用標註工具的匯出功能。
