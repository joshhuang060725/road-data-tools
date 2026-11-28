# 交接說明：Road Data Studio（road_data_viewer）

操作說明見 [README.md](README.md)，整體流程見上層的 [../HANDOFF.md](../HANDOFF.md)。這份文件寫給要**修改程式**的人。

## 檔案

| 檔案 | 內容 |
|---|---|
| `run_viewer.py`（約 2500 行） | HTTP 服務器（`ThreadingHTTPServer`，只用標準庫）、標籤讀寫、匯出、軌跡操作、自動標註工作佇列、推論 worker 管理 |
| `index.html`（約 1770 行） | 整個前端：HTML + CSS + JavaScript 都在同一個檔，沒有建置步驟、沒有外部套件 |
| `start_mac.command` / `start_windows.bat` | 啟動器（預設資料路徑寫死在裡面） |
| `bench/` | 換幀效能測試：`bench_paging.py`（伺服器層）、`browser_bench.py` + `harness.html`（headless Chrome 跑真正的頁面）、`test_concurrency.py`（平行冷啟動只建一次 report 的回歸測試）、`test_stamp_cache.py`（帳本／overrides 被改寫但 mtime 不變時快取不可過時），見「換幀效能與快取」 |
| `README.md` | 使用者說明（功能、快捷鍵、資料儲存位置） |

## 後端 `run_viewer.py`

主要結構：

- `RelabelWorker`：以子行程啟動 `../road_data_pipeline/relabel_worker.py`（JSON lines 協定），供「重新自動標註」「剛體補點」「剛體模板疊圖」「結構套用」使用。Python 依序找：`--relabel-python` → `ROAD_RELABEL_PYTHON` → `road_data_pipeline/.venv` → `D:\SummerLab\.venv-cuda` → 目前的 Python。
- `AutoLabelJobs`：任務頁「自動標註」，在背景跑 `road_data_pipeline/run_pipeline.py`，解析 `@@progress` 行。`PIPELINE_STAGES` 必須與 `run_pipeline.py` 的 `STAGES` 一致。
- `DatasetExport`：匯出訓練資料集（YOLO images/labels）。
- `Viewer`：資料存取的核心，包括 packages、frames、`current_rows`／`current_objects`（套用 web_edits）、`save_frame`，以及軌跡相關：
  - `tracks`：讀 `tracks/` 並套用 `_track_overrides` 拆分
  - `frame_track_ids`
  - `track_op`：delete / class / flip / majority / reverse / rigid / transfer / split，範圍為 all / forward / backward / range
  - `lane_track`：每次追一段（最多 60 幀），把目標幀的同軌跡線、其他車道線、是否已修正交給 worker 的 `track_lane`
  - `lane_apply`：一次寫入多幀追蹤結果；沒有 ID 的線會配新的車道線軌跡 ID（`new_track_id(lane=True)`，記在 `_track_overrides` 的 extra）。復原記錄會連 extra 一起還原（undo 項目的 `extras`）
  - `frame_extras`：`save_frame` 與 `lane_apply` 共用的「哪些物件需要 extra 才能保住 ID」計算
  - `push_track_undo` / `track_undo`
  - `export_yolo` / `export_coco`
- 模組函式：
  - `serialize_labels`：驗證並序列化，點的範圍是 `PT_MIN..PT_MAX` = −0.5..1.5
  - `output_row`：從 `road_data_pipeline.label_store` 共用；輸出時把影像外的點夾回邊界，並設 v=0
  - `flip_object`、`clip_box`

API（`make_handler`）：

| 方法 | 路徑 |
|---|---|
| GET | `/api/meta`（含相機參數；每包 `keyframes` 數）、`/api/frames`（每幀 `key`＝關鍵幀原因或空字串，讀 `pose_dataset/keyframes/`）、`/api/frame`（含俯仰 `pitch`）、`/api/image`、`/api/export`（`exclude=5` 排除機車）、`/api/review`、`/api/fs`、`/api/track-report`、`/api/track-gaps`、`/api/track-undo`、`/api/relabel/status`、`/api/autolabel`、`/api/autolabel/source`、`/api/export-dataset` |
| POST | `/api/save-frame`、`/api/track-op`（可 `dry_run`）、`/api/track-undo`、`/api/lane-track`、`/api/lane-apply`、`/api/complete-car`（`fit_only` 只回模板）、`/api/relabel`、`/api/relabel/start`、`/api/relabel/stop`、`/api/autolabel/jobs`、`/api/autolabel/cancel`、`/api/export-dataset`、`/api/job`、`/api/review` |

寫入位置（全部在資料根目錄 `<root>/web_edits/` 下，原始 labels 永不修改）：

```text
web_edits/<split>/<package>/<stem>.txt      修改過的幀（56 欄，點可在 -0.5..1.5）
web_edits/_track_overrides/<package>.json   軌跡拆分 + 手動加入框的軌跡 ID（extra）
web_edits/_track_undo/<package>.json        軌跡操作復原堆疊（每包最近 20 步；含 ID 帳本的前一版）
web_edits/_track_ids/<package>.json         追蹤 ID 帳本：每個寫過的幀存每列的 ID、框、類別、鎖定
web_edits/_review/<package>.json            審核狀態與問題標記
web_edits/_jobs.json                        任務狀態
```

所有寫入都用 `atomic_write`（暫存檔 + rename）。

## 前端 `index.html`

JavaScript 以 `/* ---------------- 區段名稱 ---------------- */` 分段，主要區段：

| 區段 | 重點 |
|---|---|
| constants / state | `CLS`（類別定義）、`KP`（點名稱）、全域狀態 `S`（`S.cur` 目前幀、`S.sel` 選取、`S.tool`、`S.drag`、`S.draw`、`S.undo`） |
| camera model | `camFor` / `camProject` / `camRay` / `camGround`，移植自 `camera_model.py`，兩邊要同步 |
| drawing | `draw()`：依序畫影像、物件、`drawGround`、`drawGhost`、`drawBez`、重新標註候選、問題標記 |
| canvas interaction | pointerdown / move / up / dblclick 的工具分派（select、draw、pen、issue、relabel）；拖曳種類記在 `S.drag.kind` |
| 車道線畫筆／鋼筆 | `penCurve`、`finishPen`（手繪），以及 `bezFit`、`bezSync`、`applyBez`、`bezHit`、`bezDrag`、`bezInsert`、`bezDelete`、`drawBez`（錨點曲線） |
| track IDs / track checks | `trackOp`、`trackRun`、`askRange`、`trackUndo` |
| lane tracking | `runLaneTrack`（分段呼叫 `/api/lane-track`，可停止）、`acceptLaneTrack`（全部／到此幀）、`laneStrip`、`renderLaneGuide`、`drawLanePreview`；狀態在 `S.laneGuide` |
| left aux panel | `renderAux()`：左側「輔助」面板的所有開關與按鈕 |
| car rigid-structure completion | `rigidComplete`、`jsGeometryFill`（沒有 worker 時的網頁端逐層幾何） |
| save / restore | `saveFrame`：連同每個物件的軌跡 ID（`tids`）一起送出 |

慣例：

- 程式碼刻意寫得很密，多為一行一個函式，修改時沿用既有寫法。
- 座標：物件存正規化座標（0–1）；畫布用 `toC(nx, ny)` 轉換；`evPos(e)` 回傳 `{cx, cy, nx, ny}`；鋼筆內部用影像像素。
- 編輯物件前先 `pushUndo()`，改完呼叫 `markDirty()` 或 `refresh()`。
- 機車（類別 5）的顯示都經過 `shownClasses()` / `visCls()` 過濾。

## 換幀效能與快取（2026-11-28）

換幀慢的原因（實測，dataset1116 已修改 1795/1800 幀的包）：伺服器讀影像只要 1–3 ms、`/api/frame` 約 1 ms，都不是瓶頸。真正的問題是每次換幀，前端都會送 `/api/track-gaps`（漏標候選，預設開啟）。伺服器每次都從頭重建整包的 `track_rows`（讀＋解析 1800 幀，並用 IoU 對回軌跡 ID），約 0.6–0.9 s 的純 Python CPU。連續換幀時這些請求會堆積（實測中位數 18 s），佔滿瀏覽器對同一主機的 6 條連線，下一幀的影像和標籤只能排隊。存檔後的 `loadTrackCheck` 也會整包重算一次（約 0.8 s）。

改法：
- 後端
  - `track_rows` 依幀快取（`rows_cache`）：沿用的條件是軌跡 sidecar／overrides、packed labels、已知軌跡 ID 的集合都沒變，且該幀 web_edits 的 (mtime, size) 與該幀的 ID 帳本（`_track_ids`）項目都沒變。帳本每次存檔都會改寫，所以按幀比對項目，而不是比整個檔案；存一幀只重算那一幀。`tracks()` 的鍵是 sidecar、overrides、帳本三個檔的 (mtime, size)（`file_stamp`），加上本行程自己寫入 overrides／帳本的次數（`write_gen`，由 `write_overrides`／`write_ledger` 遞增，並同時丟掉 `overrides_cache`／`ledger_cache`）；`ledger()`／`track_overrides()` 的解析快取也以 (mtime, size) 為鍵。帳本有變時 report 會重建（rows 沿用，約 30 ms）。
  - `_report_rows` 把 report 與 rows 一起快取，`gap_candidates` 直接用。
  - 每包一把 RLock（`pkg_lock(name)`）：同一包的平行請求只填一次 `packed()`／`tracks()`、只建一次 rows／report（single-flight），不同包之間互不阻塞。鎖可重入（`track_rows` → `tracks` → `packed`）；任何路徑都不會在持有一包的鎖時再去拿另一包的鎖。快取鍵用穩定的 `packed_stamp`（packed labels 的 mtime, size），不用 `id()`。之前冷啟動時，8 個平行請求會各讀一次 labels、各建一次 report（9 次，4.8 s），現在是 1 次（0.9 s）。
  - 車頭反轉檢查從 O(n²) 改成 ±7 幀滑動窗。
  - `/api/frames` 的各類別數量依幀快取（`frame_counts`）。
  - `/api/image` 加 `ETag`／`Last-Modified`／`Cache-Control: private, max-age=86400`，並支援 304。
  - 輸出與舊版逐欄位相同：已比對 4 個包的 track-report、track-gaps，以及存檔後的 frames／frame／report／gaps。
- 前端
  - `loadImage` 改成 10 張已解碼 `<img>` 的 LRU（`IMG`，`decode()` 在主執行緒外解碼）。`preload(i, dir)` 依換幀方向預取後 3 幀＋前 1 幀。一律是原尺寸影像，所以放大與精細點位不受影響。
  - `navTo`：按住方向鍵或拖曳進度條／時間軸時，只保留最新的目標（latest-wins）。載入中的請求不會再被下一次按鍵作廢，載完直接跳到最新目標。
  - `loadGapCandsSoon`：停在一幀 180 ms 後才查漏標候選，並 abort 過時的請求；播放中不查，停止播放時補查。
  - 存檔後的軌跡檢查延後 600 ms（`loadTrackCheckSoon`）。

沒有做「縮圖／降解析度預覽快取」：影像 I/O 與解碼加起來只佔一次換幀的數 ms（見下表）。另外 JPEG 縮放要第三方套件（PIL），會破壞「服務器只用標準庫」的原則。

實測（headless Chrome 跑真正的 `index.html`，`bench/browser_bench.py`，包 `20261116_1430…`，Apple Silicon，資料在 T7 exFAT）：

| 情境 | 舊版 | 新版 |
|---|---|---|
| 按一下下一幀到顯示（中位數／p90／最大） | 234–294 / 1190–1419 / 1522–3616 ms | 6.5 / 9 / 10–19 ms |
| 按住方向鍵 2 s（30 Hz）前進幀數 | 4–5 幀（約 2 幀/s） | 60 幀（28.6 幀/s，每幀都畫出） |
| 同上，模擬慢碟（每張影像 +120 ms） | 112–148 / 857–1067 ms；按住 1–2 幀/s | 6.5 / 8 ms；按住前進 28 幀/s，畫出 24 幀 |
| 伺服器層，每 120 ms 換一幀（`bench_paging.py`） | frame+image p90 112 ms；track-gaps 中位數 20 s（堆積） | p90 6 ms；track-gaps 6 ms |
| `/api/track-gaps`（單次） | 580–665 ms | 3–8 ms |
| 存檔後 `/api/track-report` | 800 ms | 33 ms |
| 重新開包 `/api/frames`（已快取） | 150–160 ms | 15–20 ms |

重現方式（在測試根目錄上跑，見下方「安全測試」）：

```bash
python3 bench/bench_paging.py --url http://127.0.0.1:8767 --package <包名>     # 伺服器層：每步 frame+image，並像舊前端一樣送 track-gaps
python3 bench/browser_bench.py --url http://127.0.0.1:8767 --package <包名> [--image-delay 120]   # 瀏覽器層（需要 Chrome）
python3 bench/test_concurrency.py --root <資料根目錄> --package <包名> [--threads 8]           # 回歸測試：report_builds 與 packed_reads 都必須是 1，兩包冷讀取要平行（唯讀）
python3 bench/test_stamp_cache.py --root <資料根目錄> --package <有帳本的包>                  # 回歸測試：在暫存根目錄改寫帳本／overrides 並固定 mtime，快取不可過時
```

要比對舊版，可以用 `git show <舊 commit>:road_data_viewer/run_viewer.py` 與 `index.html` 另開一個 port 啟動，再對兩個 port 各跑一次。

## 修改後如何生效

- 只改 `index.html`：重新整理網頁即可（每次請求都從磁碟讀，`Cache-Control: no-store`）。
- 改 `run_viewer.py` 或 pipeline 的 Python：要重啟服務器（推論 worker 也會跟著重啟）。

## 安全測試（不動正式資料）

```bash
mkdir -p /tmp/rds_test/web_edits
ln -s /Volumes/Josh_T7/Datalist/dataset1116_finish/pose_dataset /tmp/rds_test/pose_dataset
python3 run_viewer.py --root /tmp/rds_test --port 8767 --no-relabel
# 測完：rm /tmp/rds_test/pose_dataset && rm -rf /tmp/rds_test
```

`pose_dataset` 只會被讀取，所有修改都寫進測試用的 `web_edits`。如果要測推論功能，拿掉 `--no-relabel` 即可（需要 pipeline 的 venv）。

前端沒有自動化測試，本輪的驗證方式：

- 在瀏覽器 console 直接呼叫內部函式（例如 `bezSync()`、`goFile(...)`、`trackOp(...)`）。
- 用 `PointerEvent` 模擬拖曳。
- 後端用 Python 直接建立 `Viewer(Path(root))` 呼叫方法。

## 追蹤 ID 帳本與重新追蹤

- `frame_track_ids` 先查帳本（`Viewer.ledger`）：列的類別＋框簽章相同就直接用存的 ID；不同時用框重疊（`LEDGER_MIN_IOU` = 0.3，同追蹤群組，車道線除外）對回上次存的框；剩下的才走原本「對回原始標籤」的路徑。
- 寫入帳本的地方：`save_frame`（頁面送來的 `tids`；沒有 ID 的新框繼承同位置被替換掉的舊框 ID，見 `_inherit_ids`；頁面儲存＝鎖定，傳播等沒有 `tids` 的寫入不鎖定）、`track_op`、`retrack_apply`；「恢復原始標籤」會刪掉該幀的帳本。復原時一併還原帳本。
- 帳本每筆記 `ns`（寫入時已有幾個拆分），讀取時只套用之後的拆分。
- `retrack`（`GET /api/retrack`）：用 `road_data_pipeline/add_track_ids.track_package` 對目前標籤重跑關聯，和現有 ID 比較，產生 `fill`／`merge`／`split` 建議（兩個 ID 曾同幀出現就不建議合併）。`POST /api/retrack/apply` 帶 `signature`（標籤變了就拒絕）與 `accept`，只寫帳本。

## 地雷

- 12 槽訓練匯出已於 2026-11-28 實作：共用 `label_store.export_training_row`，固定內部類別映射 `0→0 car、4→1 truck、1→2 person、5→3 motorcycle`；車道線／路標不進物件模型。`legacy` 才保留 17 槽／內部類別格式。
- `output_row` 現由 `run_viewer.py` 直接匯入 `road_data_pipeline/label_store.py`，不能在 viewer 另寫不同規則。
- `frames` API 的 `classes` 是**各類別的數量陣列**（索引＝類別），不是物件類別清單。
- 軌跡 ID 不寫在標籤裡：原始列用 `tracks/` 的順序對應；web_edits 改過的幀依框位置（IoU ≥ 0.5）對回原始列，手動新增的框靠 `_track_overrides` 的 `extra`。
- 車道線點一律夾在影像內（0–1）；其他類別的點可到 −0.5..1.5。
- 依幀快取（`rows_cache`、`count_cache`）以 `edits_signature` 的 (mtime, size) 判斷 web_edits 有沒有變。所有寫入都要經過 `atomic_write`；不要在服務器執行中用外部工具改 web_edits 後，又讓 mtime 與大小都不變。`track_rows` 回傳的物件是共用的快取，呼叫端不可修改（要改請先複製）。
- 原始影像視為不會變（瀏覽器快取 1 天，ETag 依 mtime 與大小）。如果重新產生了同名影像，重新整理頁面即可（ETag 會變）。
