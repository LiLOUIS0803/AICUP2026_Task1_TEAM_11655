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
   - 訓練：GE2E 加 cosine 分類器（8,783 位玩家、約 107 萬盤棋），30,000 步。
3. **集成與配對。**
   - 共 12 個模型，分成兩組：q7 為 5 個 128 手模型加 2 個 64 手模型，權重 3；q5 為另外 5 個 128 手模型，權重 2。
   - 每個模型的分數是 z(kNN1) + 2·z(中心相似度)，再加上依讓子分布算出的似然。
   - 最後以 Sinkhorn 軟配對微調排序：溫度 0.4，每位候選人最多 1.25 題。
4. **原題 800 題**沿用比賽前期的結果檔，詳見下方〈原題 800 題〉。

完整說明見比賽報告。

## 目錄

```
experiments/strength/      SGF 解析與重播（go.py）、原始 CSV 轉 SQLite（run.py audit）
experiments/paper_strength/ SE∞ 局面編碼（只有 both_se 的匯入需要）
experiments/stylometry/
  scale_data.py big_data.py both_data.py both_more.py   訓練／留出玩家切分與落子 token
  both_hsl.py both_hslp.py both_hslx.py both_hslpca.py  HumanSL 逐手特徵
  big_train.py both_train.py both_setrain.py            模型（TokenEncoder）與訓練
  both_simulate.py both_valens.py both_review.py        本地評估池與代理評估
  both_assign.py both_predict.py both_merge_orig.py     計分、軟配對、輸出提交檔
  both_orig.py big_predict.py                           原題 800 題（前期流程，見下）
  both2.json both.json big.json scale.json              設定檔
scripts/
  prepare_data.sh      步驟 1：資料處理（CPU）
  make_index.py        步驟 1b：特徵集的列索引
  extract_features.sh  步驟 2：HumanSL 特徵（GPU）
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

## 本 repo 的 Release 檔案

請到 GitHub Releases 下載，在 repo 根目錄解壓縮，檔案會落在對應路徑。

| 檔案 | 內容 |
| --- | --- |
| `weights.zip` | 12 個最終模型 `results/both2/arms/qh*/best.pt`、棋力差異的主方向 `hsl_profile_pca.npz`，以及架構來源 `both1/arms/both64_opp_long/best.pt` |
| `splits.zip` | 400 位最終留出玩家 `scale400/plan.json`、200 位驗證玩家 `big1/plan.json`、48 位排除的試驗玩家 `pilot1` 與 `action_pilot1` 的 `manifest.json`、特徵集列索引 `both2/semove/{local,official,questions}_index.npy`、原題 800 題結果檔 `big1/submission_knn3_assign.csv` 與 `both2/original800_val7.csv` |
| `submission_player_v2_q7w3q5w2_match_orig2.csv` | 實際上傳的最終提交檔，供核對 |

## 用法 A：只用釋出的權重重現提交檔

1. 放好上述資料與外部資源，解壓 `weights.zip` 與 `splits.zip`。
2. 依序執行：

```bash
export HSL_DIR=experiments/stylometry/results/both2/semove_hslf
for half in "" "--late"; do python3 -m experiments.stylometry.both_hsl  --sets official questions $half; done
for half in "" "--late"; do python3 -m experiments.stylometry.both_hslp --sets official questions $half; done
bash scripts/predict_final.sh
```

輸出為 `experiments/stylometry/results/both2/submission_player_v2_q7w3q5w2_match_orig2.csv`，可與 Release 中的檔案比對。

## 用法 B：從原始資料完整重新訓練

| 步驟 | 指令 | 輸入 | 輸出 |
| --- | --- | --- | --- |
| 1 資料 | `bash scripts/prepare_data.sh` | `training/*.csv`、`task1/tests_v2/tests/`、`splits.zip` | `experiments/strength/results/first/data.sqlite`；`results/both2/plan.json`、`tokens.npz`、`more.npz`、`more_val.npz` |
| 1b 索引 | `python3 scripts/make_index.py` | 步驟 1 的輸出 | `results/both2/semove/{all,more}_index.npy` |
| 2 特徵 | `bash scripts/extract_features.sh` | HumanSL checkpoint、KataGo `python/`、`hsl_profile_pca.npz` | `results/both2/semove_hslf/`（約 125 GB） |
| 3 訓練 | `PARALLEL=2 bash scripts/train_final.sh` | 步驟 2 的特徵 | `results/both2/arms/qh*/best.pt`（12 個，各約 6.5 MB） |
| 4 預測 | `bash scripts/predict_final.sh` | 步驟 3 的模型、`splits.zip` 中的原題結果檔 | 最終提交檔 |

`results/` 指 `experiments/stylometry/results/`。

**步驟說明**

- **步驟 1：資料處理。**
  - 解析並重播全部 SGF，以完整落子序列去除重複棋局。
  - 600 位留出玩家（400 位最終評估、200 位驗證）與 48 位試驗玩家，他們下過的棋局不論執哪一方，都從訓練集移除。
  - 每盤棋轉成該玩家自己前 128 手的落子 token。
- **步驟 2：特徵抽取。** 可重複執行，中斷後會從斷點繼續。以 RTX 4090 每秒約 5,100 個局面估算，全量約需一天。
- **步驟 3：訓練。**
  - 每個模型 30,000 步，每步 128 位玩家 × 4 盤。AdamW，學習率 1e-3，前 500 步暖身後以 cosine 衰減。
  - 在 RTX 4090 上約每步 0.09–0.13 秒，一個模型約 1 小時。
  - 由於最終擬合已把驗證玩家納入訓練（`--more --more-val`），採用最後一步的權重。
- **步驟 4：預測。** `both_predict.py` 的計分方式：
  - 每個模型分別算出 z(kNN1) 與 z(中心相似度)；
  - 依模型權重加總（q7 重複 3 次、q5 重複 2 次）；
  - 以 `both_assign.py` 做 Sinkhorn 軟配對，輸出每題前 5 名。

**重要模組的輸入與輸出**

| 模組 | 輸入 | 輸出 |
| --- | --- | --- |
| `both_hsl.py --sets S [--late]` | SGF（經 `both_se.official_games` 等）、`results/both2/semove/{S}_index.npy` | `$HSL_DIR/{S}[_late]_scalars.npy` [G, 64, 5]、`_pt_trunk.npy` [G, 64, 384] |
| `both_hslp.py --sets S [--late]` | 上一列的輸出、`hsl_profile_pca.npz` | `$HSL_DIR/{S}[_late]_x_prof.npy` [G, 64, 128] |
| `both_setrain.py` | `SEMOVE_DIR` 下的特徵、`results/both2/plan.json`、`tokens.npz`、`more*.npz` | `results/both2/arms/<name>/best.pt` |
| `both_predict.py` | checkpoints、`SEMOVE_DIR` 下 `official`／`questions` 的特徵、官方測試 CSV | 1,600 列 Top-5 提交檔與同名 `.json` 統計 |
| `both_merge_orig.py` | 上一列的提交檔、`original800_val7.csv`、`big1/submission_knn3_assign.csv` | 最終提交檔，並檢查題目順序與 Top-5 合法性 |

`--late` 表示自己的第 64–127 手，128 手模型同時讀取前後兩半。

## 原題 800 題

v2 的 1,600 題中，有 800 題沿用第一版題目，最終檔對這部分的處理如下：

- **原題 Public 400 題：** 沿用第一版 Public 得分 1.0 的檔案 `big1/submission_knn3_assign.csv`。
- **原題 Private 400 題：** 取自 `original800_val7.csv`。這是前期以微調 SE∞ 特徵訓練的 7 個模型重新計分的結果（`both_orig.py`）。

這兩個檔案由比賽前期的流程產生，在 `splits.zip` 中直接提供。該流程需要另外的 SE∞ 模型與特徵，本 repo 沒有附完整的重新訓練腳本。

## 驗證狀態

| 項目 | 結果 |
| --- | --- |
| 本 repo 的 43 個 Python 模組 | 已在乾淨環境逐一 import 成功 |
| `both_merge_orig.py` 以 Release 檔案合併 | 輸出與實際上傳的最終檔逐位元組相同 |
| 步驟 1–4 | 比賽期間在伺服器上以同一份程式執行；整理成本 repo 後，因伺服器已清空，未再從頭完整重跑 |

## 參考資源

- KataGo（D. J. Wu），HumanSL 模型 `b18c384nbt-humanv0`，MIT License：https://github.com/lightvector/KataGo
- SE∞：Chen, Shih & Wu, *Strength Estimation and Human-Like Strength Adjustment in Games*, ICLR 2025
- GE2E loss：Wan et al., ICASSP 2018
