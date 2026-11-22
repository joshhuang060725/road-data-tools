# 交接說明：Road Data Tools

更新日期：2026-11-18

車載前鏡頭資料的「自動標註 → 人工修正 → 匯出訓練資料」工具組，分兩部分：

| 目錄 | 用途 | 執行環境 |
|---|---|---|
| `road_data_viewer/` | **Road Data Studio**：本機網頁標註／審核工具（瀏覽器介面 + Python 服務器） | 只需 Python 3.10+ 標準庫 |
| `road_data_pipeline/` | 自動標註流程（teacher 模型推論、車頭方向、追蹤 ID、3D 地面位置）、相機模型、網頁「重新自動標註／剛體補點」用的推論 worker | Python 3.12 + torch / ultralytics / opencv |

細節請看各自的交接文件：

- [road_data_viewer/HANDOFF.md](road_data_viewer/HANDOFF.md)：程式結構、API、修改與測試方法
- [road_data_pipeline/HANDOFF.md](road_data_pipeline/HANDOFF.md)：流程各階段、模型、環境建置、worker 協定
- [road_data_viewer/README.md](road_data_viewer/README.md)：使用者操作說明（所有功能與快捷鍵）

---

## 1. 快速開始

### 只用標註工具（不需推論）

```bash
cd road_data_viewer
python3 run_viewer.py --root /path/to/dataset1116_finish --port 8766 --open-browser --no-relabel
```

Mac 可直接執行 `./start_mac.command`；資料不在預設位置時，先設定 `ROAD_DATA_ROOT=/path/to/dataset1116_finish`。Windows 用 `start_windows.bat "E:\path\dataset1116_finish"`。之後開 <http://127.0.0.1:8766>。

### 要用推論功能（重新自動標註、剛體模板補點、結構套用、跑整個流程）

```bash
cd road_data_pipeline
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt          # Windows：.venv\Scripts\pip
```

模型檔放在 `road_data_pipeline/models/`（不在倉庫內，需自行放入，清單見 [README](README.md)）。服務器會自動找 `road_data_pipeline/.venv` 的 Python 啟動 worker，也可用 `--relabel-python` 或環境變數 `ROAD_RELABEL_PYTHON` 指定。

---

## 2. 資料流程

```text
原始資料 SRC（dataset1116/）                 輸出 OUT（dataset1116_finish/）
  compress/<資料包>/*.jpg   ──┐
  can_staging/              ──┤  run_pipeline.py
                              └─► audit → links → build → heading → check → tracks → keyframes → world
                                       │
                                       ▼
                         OUT/pose_dataset/labels/<split>/<資料包>.txt   （每包一個檔，56 欄 YOLO-pose）
                         OUT/pose_dataset/tracks/、world/、packages/ …
                                       │
                         Road Data Studio 讀取並修改 ◄── 人工標註
                                       │
                         OUT/web_edits/<split>/<資料包>/<幀>.txt     （只存修改過的幀；原始 labels 不動）
                                       │
                         任務頁「匯出訓練資料集」→ YOLO images/ + labels/ 結構
```

- 影像**不複製**，直接讀 `SRC/compress/<資料包>/`（`packages/<資料包>.json` 的 `image_dir`）。
- 類別：0 車輛（12 角點 + 前後中點）、1 行人（17 點）、2 車道線（15 點）、3 路標、4 卡車、5 機車（只有框）。
- 標籤一行 56 欄：`class cx cy w h` + 17×`(x y v)`，全部正規化到 0–1。網頁可把點拖到影像外（−0.5～1.5）存在 web_edits，**所有輸出都會夾回邊界並標為遮擋 v=1**（`output_row`）。

目前使用中的資料位置（換機器要改）：

| 項目 | Mac | Windows |
|---|---|---|
| 原始資料 SRC | `/Volumes/Josh_T7/Datalist/dataset1116` | — |
| 完成資料 OUT | `/Volumes/Josh_T7/Datalist/dataset1116_finish` | `D:\Lab\outputs\dataset1116_finish` |
| 推論 Python | `road_data_pipeline/.venv` | `D:\SummerLab\.venv-cuda\Scripts\python.exe` |

這些路徑寫死在 `start_mac.command`、`start_windows.bat`、`run_mac_dataset_pipeline.sh` 與 `run_viewer.py`（推論 Python 候選清單），都可用參數或環境變數覆蓋。

---

## 3. 本輪（2026-11-17～18）加入的功能

全部集中在標註工作區左側的「輔助」面板（◧，按 A 開關）。使用方式見 viewer README。

1. **單應性輔助**：依相機校正畫路面距離線、車道寬、地平線，滑鼠顯示路面座標（G 鍵）。網頁端移植了 `camera_model.py`（數值與 Python 一致到小數 3 位）。
2. **剛體補點**：車輛缺角時，優先用學到的剛體模板擬合補齊（中位誤差約框高 10–12%）；擬合不好就退回逐層幾何補點。可顯示「剛體模板」虛線疊圖檢查。
3. **追蹤 ID 整條操作**：以軌跡為單位刪除（整條／往前／往後／指定範圍）、改類別、翻轉、拆分軌跡、整條剛體補點；可多選軌跡；復原記錄寫在檔案裡，重新整理後仍可復原。
4. **以此幀結構套用**：把一幀標準的車輛 3D 形狀，依相機透視與距離套到同一軌跡的其他幀。
5. **機車顯示／匯出開關**：預設不顯示、不匯出類別 5，標籤檔不變。
6. **點可拖出影像**：輸出時自動夾回邊界並標為遮擋。
7. **鋼筆工具（車道線）**：選取車道線後顯示貝茲錨點曲線，拖錨點／手柄調整，雙擊加錨點、Alt＋點刪除；點依原本的弧長位置重新放上曲線。
8. **車道線追蹤**（取代原本的「鋼筆參考」5 星預覽）：選一條線（漏標的先用畫筆補一條）按「往前／往後追蹤」，一路追到失敗或接上既有的線，再一次接受全部或接受到某幀。演算法在 `road_data_pipeline/lane_track.py`。實測（24 條線、40 幀）：中位誤差約 3 px，舊版手繪線光流 24 次有 16 次在 15 幀內就停。
9. **關鍵幀**（`road_data_pipeline/select_keyframes.py`，流程中的 keyframes 階段）：30 fps 對 YOLO 太密，人工只標關鍵幀。依 CAN 累積行駛 4 m 或轉向 3° 取一幀（最少間隔 3 幀，行進中最多 30 幀、停車 150 幀），高速與轉彎自動變密、停車變疏；dataset1116 共 10,185 幀（約 8.7%）。網頁「篩選」的「只看關鍵幀」（K 鍵）只在關鍵幀間切換，進度條上方紫色刻度標示關鍵幀；「匯出訓練資料集」可選「只取關鍵幀」。所有幀仍保留給時序模型。

---

## 4. 注意事項與已知問題

- **改了 `run_viewer.py` 或 pipeline 的 Python 檔後要重啟服務器**；只改 `index.html` 重新整理網頁即可（服務器每次都從磁碟讀，且不快取）。
- 追蹤相關功能需要 `pose_dataset/tracks/`（`add_track_ids.py` 或流程的 `tracks` 階段）；每幀俯仰修正需要 `pose_dataset/world/`（`world` 階段），沒有時俯仰當 0。
- 推論相關功能（剛體模板、結構套用、重新自動標註）需要 worker 能啟動；用 `--no-relabel` 時會退回網頁端幾何計算或停用。
- `road_data_pipeline/.venv` **不能複製到別台機器**（路徑寫死在 venv 內），打包時已排除，需照第 1 節重建。
- 同一套規則有兩份實作，修改時要一起改：
  - `output_row`：`road_data_viewer/run_viewer.py` 與 `road_data_pipeline/label_store.py`
  - 相機模型：`road_data_pipeline/camera_model.py` 與 `index.html` 的 camera model 區段
  - 流程階段清單：`run_viewer.py` 的 `PIPELINE_STAGES` 與 `run_pipeline.py` 的 `STAGES`
- 跑 build 時 ultralytics 會印大量 `NMS time limit exceeded` 警告，不影響結果。
- 沒有自動化測試。驗證方式見 [road_data_viewer/HANDOFF.md](road_data_viewer/HANDOFF.md) 的「安全測試」：用 symlink 建一個測試根目錄，在另一個 port 啟動，不會改到正式資料。

---

## 5. 建議的下一步

完整的技術路線（分階段、優先順序與完成標準）見 [ROADMAP.md](ROADMAP.md)。以下是本輪留下的具體待辦：

- 時序模型訓練：輸入用交叉推論（A 半錄影訓練的 YOLO 跑 B 半，反之亦然），避免 YOLO 對訓練過的幀背答案；答案用人工關鍵幀加追蹤補齊的標記。建議把 CAN 車速、yaw rate 也當輸入，並對高速／轉彎片段過採樣、分組評估。
- `add_track_ids.py` 的配對門檻（MAX_AGE、IoU）是固定值，高速時容易斷軌換號，可改成依車速調整。
- 結構套用（以此幀結構套用）目前只改角點、不改框；可考慮依投影結果微調框。
- 剛體模板只針對類別 0 車輛；卡車目前只有逐層幾何補點。
- 鋼筆的錨點不存檔，復原或換幀後會依點重新擬合（形狀相同，錨點位置可能不同）。
- 硬寫的 Windows 路徑（`D:\SummerLab`、`D:\Lab`）可改成設定檔。
