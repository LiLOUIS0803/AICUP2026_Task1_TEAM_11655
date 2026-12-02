# AI CUP 2026 圍棋棋力與風格預測競賽 — 競賽一：從圍棋棋譜集辨識玩家（TEAM_11655）

本 repo 是 TEAM_11655 在競賽一（v2 題組）最終提交的完整程式，包含資料處理、特徵抽取、訓練與預測。

| 項目 | 結果 |
| --- | --- |
| 最終提交 | `submission_player_v2_q7w3q5w2_match_orig2.csv` |
| Public | 0.8793757 |
| Private | 0.8893598（第 19 名） |

## 方法概要

1. **逐手特徵。** 用 KataGo HumanSL 網路（`b18c384nbt-humanv0`）讀取玩家自己每一手落子前的局面，棋力設定固定為 Fox 1d 對 1d。每一手取以下三部分，共 517 維：
   - 最後一層 trunk 在實際落點的 384 維向量；
   - 5 個純量：落點的 log p、log(1 + 排名)、策略熵、預測目差 / 20、勝率差；
   - 棋力差異塊：把雙方棋力改設為 9d 與 10k 各再推論一次，與 1d 向量相減後各投影到 64 個主方向，共 128 維。
2. **玩家辨識模型。**
   - 架構：兩層 Transformer（寬 128、4 heads），輸入是落子 token 加上上述特徵；依手數分三段平均池化後，輸出 128 維 L2 正規化的棋局嵌入。
   - 訓練：GE2E 加 cosine 分類器（8,783 位玩家、約 107 萬盤棋），30,000 步，權重隨機初始化。
3. **集成與配對。**
   - 共 12 個模型，分成兩組：q7 為 5 個 128 手模型加 2 個 64 手模型，權重 3；q5 為另外 5 個 128 手模型，權重 2。
   - 每個模型的分數是 z(kNN1) + 2·z(中心相似度)，再加上依讓子分布算出的似然。
   - 最後以 Sinkhorn 軟配對微調排序：溫度 0.4，每位候選人最多 1.25 題。
4. **原題 800 題**沿用比賽前期的結果檔，詳見下方〈原題 800 題〉。

完整說明見比賽報告。

## 目錄

```
experiments/strength/       SGF 解析與重播（go.py）、原始 CSV 轉 SQLite（run.py audit）
experiments/paper_strength/ SE∞ 局面編碼（只有 both_se 的匯入需要）
experiments/stylometry/
  both_data.py both_more.py scale_data.py big_data.py   訓練／留出玩家切分與落子 token
  both_hsl.py both_hslp.py both_hslx.py both_hslpca.py  HumanSL 逐手特徵
  big_train.py both_train.py both_setrain.py            模型（TokenEncoder）與訓練
  both_simulate.py both_valens.py both_review.py        本地評估池與代理評估
  both_assign.py both_predict.py both_merge_orig.py     計分、軟配對、輸出提交檔
  both_orig.py big_predict.py                           原題 800 題（前期流程，見下）
  both2.json                                            最終方法的設定檔
scripts/
  prepare_data.sh      步驟 1：資料處理（CPU），會呼叫 make_splits.py 與 make_index.py
  make_splits.py       選出本地評估用的留出玩家
  make_index.py        各特徵集的列索引
  extract_features.sh  步驟 2：HumanSL 特徵（GPU）
  make_init.py         訓練用的架構設定檔（不含權重）
  train_final.sh       步驟 3：訓練 12 個模型（GPU）
  predict_final.sh     步驟 4：預測與輸出提交檔（GPU）
```

## 環境

- 正式訓練在 Ubuntu Linux、NVIDIA GeForce RTX 4090（24 GB）上進行；開發在 Windows 11 上。
- Python ≥ 3.10，需要 CUDA 版 PyTorch。

```bash
pip install -r requirements.txt   # torch numpy pandas scipy sgfmill
```

腳本都是 bash，請在 repo 根目錄執行。

## 外部資源與資料放置

| 路徑 | 內容 | 取得方式 |
| --- | --- | --- |
| `training/train_*.csv` | 官方訓練資料（10 個棋力等級 CSV） | 競賽資料 v1.1 |
| `task1/tests_v2/tests/` | 官方 v2 測試資料（`player_identification_*`、`sample_submission_player_v2.csv`） | 競賽資料 |
| `tools/KataGo/python/` | KataGo v1.15.3 的 `python/` 目錄 | 見下方指令 |
| `tools/humansl/b18c384nbt-humanv0.ckpt` | HumanSL PyTorch checkpoint | [KataGo v1.15.0 release](https://github.com/lightvector/KataGo/releases/tag/v1.15.0) |

```bash
git clone --depth 1 --branch v1.15.3 --filter=blob:none --sparse https://github.com/lightvector/KataGo tools/KataGo
git -C tools/KataGo sparse-checkout set python
mkdir -p tools/humansl   # 從上方 release 頁面下載 b18c384nbt-humanv0.ckpt 放入此處
```

KataGo 的原始檔不需修改。`both_hsl.py` 在執行時才替換 KataGo Python 棋盤的三個部分，以加快特徵抽取：
- 改用 Python list 取代逐格讀取的 NumPy 陣列；
- 改寫征子搜尋；
- 以 flood fill 計算 pass-alive。

修改後輸入平面與原版逐值相同。

本 repo 只含程式碼，不含競賽資料、外部模型與本隊訓練出的權重；所有中間檔都由下列步驟產生。

## 重現步驟

| 步驟 | 指令 | 輸入 | 輸出 |
| --- | --- | --- | --- |
| 1 資料 | `bash scripts/prepare_data.sh` | `training/*.csv`、`task1/tests_v2/tests/` | `experiments/strength/results/first/data.sqlite`；`results/{scale400,big1}/plan.json`；`results/both2/plan.json`、`tokens.npz`、`more.npz`、`more_val.npz`；`results/both2/semove/*_index.npy` |
| 2 特徵 | `bash scripts/extract_features.sh` | 步驟 1 的輸出、HumanSL checkpoint、KataGo `python/` | `results/both2/hsl_profile_pca.npz`、`results/both2/semove_hslf/`（約 125 GB） |
| 3 訓練 | `PARALLEL=2 bash scripts/train_final.sh` | 步驟 1、2 的輸出 | `results/both2/arms/qh*/best.pt`（12 個，各約 6.5 MB） |
| 4 預測 | `bash scripts/predict_final.sh` | 步驟 3 的模型、原題 800 題的兩個結果檔（見下） | 最終提交檔 `results/both2/submission_player_v2_q7w3q5w2_match_orig2.csv` |

`results/` 指 `experiments/stylometry/results/`。

**步驟說明**

- **步驟 1：資料處理。**
  - `experiments.strength.run audit`：解析並重播全部 SGF，以完整落子序列去除重複棋局，存成 SQLite。
  - `make_splits.py`：選出 600 位留出玩家（400 位「final」、200 位驗證），每個棋力組各 40 位與 20 位，條件是至少有 120 盤不與他人重複的執黑棋局。
  - `both_data.prepare`：留出玩家組成兩個本地評估池（每人 10 盤參考棋、400 題 1/2/3/5 盤的查詢）。凡是評估池用到的棋局，不論執哪一方，都從訓練集移除。每盤棋轉成該玩家自己前 128 手的落子 token。
  - `both_more.build`：最終擬合額外加入的身分，包括留出玩家在評估池以外的棋局，以及第一版題目的候選人。
  - `make_index.py`：各特徵集的列順序。
- **步驟 2：特徵抽取。**
  - 可重複執行，中斷後會從斷點繼續。
  - 第一次執行 `both_hslp` 時，會以 `all` 前 15,000 盤自己的第 0–63 手擬合 9d、10k 差異向量的主方向，存成 `hsl_profile_pca.npz`。
  - 以 RTX 4090 每秒約 5,100 個局面估算，全量約需一天。
- **步驟 3：訓練。**
  - 每個模型 30,000 步，每步 128 位玩家 × 4 盤。AdamW，學習率 1e-3，前 500 步暖身後以 cosine 衰減，梯度裁剪 5，bfloat16 混合精度。
  - 種子：qh128_s0–4 為 30–34，qh64_s0–1 為 20–21，qh128_s5–9 為 35–39。
  - 在 RTX 4090 上約每步 0.09–0.13 秒，一個模型約 1 小時；`PARALLEL=2` 同時訓練兩個。
  - 由於最終擬合已把留出玩家納入訓練（`--more --more-val`），採用最後一步的權重。
- **步驟 4：預測。** `both_predict.py` 的計分方式：
  - 每個模型分別算出 z(kNN1) 與 z(中心相似度)；
  - 依模型權重加總（q7 重複 3 次、q5 重複 2 次）；
  - 以 `both_assign.py` 做 Sinkhorn 軟配對，輸出每題前 5 名；
  - `both_merge_orig.py` 填入原題 800 題，並檢查題目順序與每列 Top-5 是否都是該題候選人。

**重要模組的輸入與輸出**

| 模組 | 輸入 | 輸出 |
| --- | --- | --- |
| `both_hsl.py --sets S [--late]` | SGF（經 `both_se.official_games` 等）、`results/both2/semove/{S}_index.npy` | `$HSL_DIR/{S}[_late]_scalars.npy` [G, 64, 5]、`_pt_trunk.npy` [G, 64, 384] |
| `both_hslp.py --sets S [--late]` | 上一列的輸出、`hsl_profile_pca.npz` | `$HSL_DIR/{S}[_late]_x_prof.npy` [G, 64, 128] |
| `both_setrain.py` | `SEMOVE_DIR` 下的特徵、`results/both2/plan.json`、`tokens.npz`、`more*.npz` | `results/both2/arms/<name>/best.pt` |
| `both_predict.py` | checkpoints、`SEMOVE_DIR` 下 `official`／`questions` 的特徵、官方測試 CSV | 1,600 列 Top-5 提交檔與同名 `.json` 統計 |
| `both_merge_orig.py` | 上一列的提交檔、`original800_val7.csv`、`big1/submission_knn3_assign.csv` | 最終提交檔 |

`--late` 表示自己的第 64–127 手，128 手模型同時讀取前後兩半。

## 原題 800 題

v2 的 1,600 題中，有 800 題沿用第一版題目，最終檔對這部分的處理如下：

- **原題 Public 400 題：** 沿用第一版 Public 得分 1.0 的結果檔 `results/big1/submission_knn3_assign.csv`（`big_predict.py`：4 個只讀黑棋落點的模型，kNN3 + 0.5 中心 + 讓子似然，再以 Hungarian 演算法一對一指派）。
- **原題 Private 400 題：** 取自 `results/both2/original800_val7.csv`（`both_orig.py`：7 個以微調 SE∞ 特徵訓練的模型重新計分，同樣一對一指派）。

這兩個結果檔由比賽前期的流程產生，該流程另需 SE∞ 模型與其特徵。本 repo 附上兩支計分程式，但不含前期模型的完整重新訓練腳本，也不附這兩個結果檔。`predict_final.sh` 的新題部分（pub2、priv2 共 800 題）不依賴它們；最後的合併步驟需要把兩個檔案放在上述路徑。

## 與比賽時的差異與驗證狀態

| 項目 | 說明 |
| --- | --- |
| 留出玩家名單 | 比賽時的名單由前期實驗產生，另排除了兩批早期試驗的 48 位玩家。`make_splits.py` 依相同條件與種子重新選出，名單不會完全相同。最終模型以 `--more --more-val` 訓練，所有玩家都進入訓練，差別只在於哪些棋局留在評估池而不用於訓練 |
| 棋力差異主方向 | 比賽時以前期試驗集的 15,000 盤隨機樣本擬合；本 repo 改用 `all` 的前 15,000 盤 |
| `--init` 檔 | 比賽時指向前期的雙色模型；`--scratch` 只讀其架構設定，`make_init.py` 產生同樣設定、不含權重的檔案。已核對由它建出的模型與最終 checkpoint 的設定和每個參數的形狀完全相同 |
| 已驗證 | 43 個 Python 模組在乾淨環境逐一 import 成功；`make_splits.py` 與 `both_data.make_plan` 已在完整訓練資料上執行（7,383 位訓練玩家、約 73 萬盤，兩個評估池各 400 題）；以比賽時的結果檔執行 `both_merge_orig.py`，輸出與實際上傳的最終檔逐位元組相同 |
| 未驗證 | 比賽期間步驟 1–4 在伺服器上以同一份程式執行；整理成本 repo 後伺服器已清空，GPU 步驟（特徵抽取、訓練、預測）沒有再從頭完整重跑 |

## 參考資源

- KataGo（D. J. Wu），HumanSL 模型 `b18c384nbt-humanv0`，MIT License：https://github.com/lightvector/KataGo
- SE∞：Chen, Shih & Wu, *Strength Estimation and Human-Like Strength Adjustment in Games*, ICLR 2025
- GE2E loss：Wan et al., ICASSP 2018
