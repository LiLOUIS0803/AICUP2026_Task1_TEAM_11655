"""Render an evidence-only local experiment report; tolerates blocked stages."""
import json
from pathlib import Path
from .data import RANKS

def build(config):
    out=Path(config["output_dir"])
    def read(name):
        p=out/(name+".json")
        return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else None
    audit=read("audit"); split=read("splits"); smoke=read("smoke_summary")
    pilot=read("pilot_summary"); plan=read("pilot_plan"); evaluation=read("evaluation"); blocked=read("blocked")
    legality=read("legality_summary")
    verification=read("verification")
    smoke_features=read("smoke_feature_summary")
    forecast=read("pilot_budget_forecast")
    rules_verification=read("rules_semantics_verification")
    def label_changes(tag):
        pairs=read(tag+"_pairs")
        if not pairs: return None
        valid=[p for p in pairs if p['reanalysis']['status']=='ok']
        if not valid: return None
        n=len(valid)
        return {"n":n,"good_le_1_flip_fraction":sum((p['base']['score_loss_clipped']<=1)!=(p['reanalysis']['score_loss_clipped']<=1) for p in valid)/n,
                "blunder_gt_3_flip_fraction":sum((p['base']['score_loss_clipped']>3)!=(p['reanalysis']['score_loss_clipped']>3) for p in valid)/n}
    text=["# 第一個圍棋棋力分類實驗", "", "日期：2026-10-28。結果由實際執行輸出產生，缺少的階段不提供虛構分數。", "",
        "## 方法與事前設定", "", "KataGo 一般模型抽取有限搜尋下的決策品質，CatBoost 十類分類。沒有使用 Human SL、Transformer、微調或神之一手偵測。棋力順序固定 D、C、B、A、1D、2D、3D、4D、5D、6D。", "",
        "採 player_id 分組，盡量逐類 60/20/20 切分；seed 與完整參數見 config.json。模型權重讓每位訓練棋手總權重相同。rank 僅作標籤；player_id、game_id、檔名、執色均未作預測特徵。", "",
        "每局依目標棋手落子數劃分不重疊的前／中／後三等分，各在該段中央取最多連續 10 次自身落子。保留雙方落子歷史；缺失與區塊邊界都會中斷連續特徵。", "",
        f"基準 {config['visits']} visits；重算 {config['high_visits']} visits，配額約為全體 pilot 決策的 {config['stability_fraction']:.0%}，但樣本僅取 train，依棋力與階段分層，以免用 test 校準搜尋。推薦落點取 KataGo moveInfos 的 order=0，再分別重新搜尋推薦／實際落點後的局面；分支相同則共享同一結果。這是有限搜尋相對推薦落點的損失估計，非精確最優 regret，推薦也不保證單純最大化目差。", "",
        "引擎固定回報黑方視角，再依落子棋手轉換：白方目差取負、勝率取 1-p。保留原始負目損與勝率損失；A 同時包含原始及截斷統計，B 的連續特徵使用截斷目損。失敗保留錯誤，從未補成 0。", "",
        "資料未提供規則／貼目時，使用 Chinese rules、komi 7.5，另於 train 小樣本比較 6.5。這些為分析假設，不能稱為原對局的真實勝率。", "",
        "A 含全局與各階段的品質、尾部失誤與有效長度／缺失統計。B 加入各區塊最長好棋／失誤、rolling-5 統計與大失誤後最多 3 手表現。B-shuffled 在各區塊內成對打亂目損／勝率損失，缺失位置保留，三個固定 seed，train／validation／test 均重算並重新訓練。門檻僅為第一版固定操作定義。", "",
        "每局產生十類機率，對每位棋手選取的棋局作算術平均。這是 selected-game player proxy；**並非正式 5/10/15/20 盤測試題組評估**。validation 選停止迭代與 argmax(p)／argmax(U)，寫入 frozen_validation_choices.json 後才計算 test。test 僅比較事前指定對照，不用來挑模型或門檻。", "",
        "穩定度閘門事前設定：重算目損的 P90 絕對差不超過設定值、重算後目損小於 -0.5 的比例不超過設定值、失敗率不超過設定值。所有原始負值比例另行報告。閘門不通過則不訓練分類器。", ""]
    if audit:
        text += ["## 真實資料與切分", "", f"全量掃描 {audit['total_rows']:,} 列；格式／座標解析失敗 {audit['parse_errors']:,} 列。耗時 {audit['elapsed_seconds']:.1f} 秒。", "",
            "| 棋力 | 棋局列數 | 棋手數 |", "| --- | ---: | ---: |"]
        text += [f"| {r['rank']} | {r['n']} | {r['players']} |" for r in sorted(audit["rank_rows"],key=lambda r:RANKS.index(r['rank']))]
        text += ["",f"不同標籤的棋手：{len(audit['conflicting_players'])}。完整落子序列重複：{audit['duplicate_sequences']}。SGF 文字重複：{audit['duplicate_sgf']}。", "",
            f"棋盤大小：{audit['board_sizes']}。pass：{audit['passes']}。規則／貼目缺失：{audit['metadata']}。", "",
            "各棋手局數分布及執色分布保存在 audit.json；可從 data.sqlite 的 players 表查每位棋手局數。初始格式稽核後，所有 smoke／pilot 棋局都會完整重播，另有下節記錄的全資料 CPU 重播。檢查提子、自殺、簡單劫與交替落子。KataGo v1.18.2 的 Chinese 別名使用 SIMPLE ko，OGS/KGS 別名才是 POSITIONAL ko；兩者不可混同。", "",
            "game_id 在不同等級檔案重複編號，採 source+game_id 辨識同檔棋局，並以完整落子歷史（含盤面大小、初始棋子、起始方）雜湊跨檔檢查。相同落子序列跨集合時，移除其全部觀測；同棋手重複序列只留一列。被移除的列與原因留在 data.sqlite。", ""]
    if split:
        text += [f"跨集合序列群：{split['cross_sequence_groups']}；跨集合來源棋局編號群：{split['cross_id_groups']}。移除統計：{split['excluded']}。", "", "各類與切分棋手數（完整資料，實驗取樣數另見下表）：", "", "| 棋力 | 集合 | 棋手數 |", "| --- | --- | ---: |"]
        text += [f"| {r['rank']} | {r['split']} | {r['n']} |" for r in split['players']]
        text += [""]
    if legality:
        matched=legality.get('protocol')=='katago-v1.18.2-native-aliases-v2'
        error_label='依本次 native 規則的非法／重播錯誤' if matched else '較嚴格的早期診斷標記（待別名核對，不等同 native Chinese 非法棋譜）'
        text += ["## 全資料合法性重播", "",
            f"另以 {legality['workers']} 個 CPU worker 對全資料重播：已檢查 {legality['checked']:,}/{legality['total']:,} 局，完成狀態 {legality['complete']}；{error_label} {legality['illegal_or_replay_error']:,} 局，累計 {legality['elapsed_seconds']/3600:.3f} 小時。詳見 legality_summary.json、legality.sqlite。此項不佔 GPU 搜尋預算，但與 GPU 工作共享 CPU。", ""]
        if matched:
            text += [f"規則別名核對：初始被標記 {legality.get('initial_flagged_games',0)} 局，其中 {legality.get('reclassified_as_valid_under_native_rules',0)} 局在 native 規則下完整重播通過。早期多加的 positional 診斷保存在 rules_correction_audit 表，沒有抹除原紀錄。", ""]
        if rules_verification and rules_verification['all_selected_pass_stricter_check']:
            text += ["本輪 500 局均通過先前較嚴格的檢查；引擎請求始終為 Chinese（simple ko）。此次修正不改變選取樣本或 KataGo 數值，只修正全資料標記的規則解讀。", ""]
    if smoke:
        text += ["## 實際 smoke test", "",f"{smoke['games']} 局，{smoke['decisions']} 個目標決策，成功 {smoke['valid_decisions']}；失敗率 {smoke['failure_fraction']:.2%}。主抽特徵 {smoke['elapsed_analysis_seconds']:.1f} 秒，平均每決策 {smoke['seconds_per_decision']:.3f} 秒（含前局面與兩分支；為批次端到端時間，非單一節點神經網路時間）。含敏感度／重算共 {smoke['elapsed_total_seconds']:.1f} 秒。", "",
            f"原始負目損比例 {smoke['negative_raw_fraction']:.2%}；推薦與實際落點相同 {smoke['same_move_count']} 次，零損失檢查 {smoke['same_move_zero_loss']}；快取重用檢查 {smoke['cache_reuse_passed']}。", "",
            f"搜尋穩定度：`{json.dumps(smoke['stability'],ensure_ascii=False)}`", "",
            f"重算造成的門檻判定變化（256 visits 亦非真值）：{label_changes('smoke_stability')}。", "",
            f"貼目敏感度（6.5 相對 7.5）：`{json.dumps(smoke['komi_sensitivity'],ensure_ascii=False)}`", ""]
        if smoke_features:
            text += [f"真實 smoke 特徵核對：{smoke_features['games']} 局，A 共 {smoke_features['A_features']} 個、B 共 {smoke_features['B_features']} 個數值特徵；三個打亂種子均保持 A 完全不變，識別碼未進特徵，連續長度不超過區塊有效上限。未在這 20 局上估計分類成績。詳見 smoke_features.csv、smoke_feature_summary.json。", ""]
    if plan:
        text += ["## Pilot 規模與耗時", "",f"規劃每類最多 {plan['players_cap_per_class']} 位、每人最多 {plan['games_cap']} 局，實際 {plan['players']} 位、{plan['games']} 局；預估 {plan['estimated_pilot_seconds']/3600:.2f} 小時。先減少每人局數，再等比例減少棋手。", "", "| 棋力 | 集合 | 棋手數 | 棋局數 |", "| --- | --- | ---: | ---: |"]
        text += [f"| {r['rank']} | {r['split']} | {r['players']} | {r['games']} |" for r in plan['counts']]
        text += [""]
        if forecast:
            text += [f"以 smoke 的小批次 256 visits 實測延遲重新估算，含 20% 餘裕約 {forecast['pilot_seconds_with_20pct_margin']/3600:.2f} 小時，仍低於剩餘 {forecast['available_seconds']/3600:.2f} 小時預算；沒有改變樣本選取。原始初估保留在 pilot_plan.json，更新估算另存 pilot_budget_forecast.json。", ""]
    if pilot:
        text += [f"實際抽特徵與重算耗時 {pilot['elapsed_seconds']/3600:.3f} 小時；{pilot['decisions']} 個決策、成功 {pilot['valid_decisions']}；失敗率 {pilot['failure_fraction']:.2%}；原始負目損 {pilot['negative_raw_fraction']:.2%}。", "", f"Pilot train 搜尋穩定度：`{json.dumps(pilot['stability'],ensure_ascii=False)}`", ""]
        text += [f"Pilot 重算的門檻判定變化：{label_changes('pilot_stability')}。這是有限搜尋的敏感度，不是相對棋理真值的錯誤率。", ""]
    if evaluation:
        text += ["## A／B／B-shuffled 評估", "", "每位棋手等權重。下列分數與分類比例均使用 test，兩種決策均報告；validation 選擇以 ✓ 標示。", "", "| 方法 | 決策 | 競賽分數 | Accuracy | 差一級 | 差兩級以上 |", "| --- | --- | ---: | ---: | ---: | ---: |"]
        for name,values in evaluation['test'].items():
            for mode in ('argmax_p','argmax_U'):
                m=values[mode]; chosen=' ✓' if evaluation['validation'][name]['decision']==mode else ''
                text.append(f"| {name} | {mode}{chosen} | {m['competition_score']:.4f} | {m['accuracy']:.4f} | {m['off_by_one']:.4f} | {m['off_by_two_or_more']:.4f} |")
        text += ["", "Validation 選擇（未看 test）：", "", "| 方法 | 決策 | 分數 | 最佳迭代索引（由 0 起） | 訓練秒數 |", "| --- | --- | ---: | ---: | ---: |"]
        for name,m in evaluation['validation'].items():
            text.append(f"| {name} | {m['decision']} | {m['validation'][m['decision']]['competition_score']:.4f} | {m['best_iteration']} | {m.get('fit_seconds',0):.2f} |")
        text += ["", "實際進入分類器的有效樣本（不含整局分析失敗者）：", "", "| 棋力 | 集合 | 棋手數 | 棋局數 |", "| --- | --- | ---: | ---: |"]
        text += [f"| {r['rank']} | {r['split']} | {r['players']} | {r['games']} |" for r in evaluation['split_counts']]
        text += ["",f"Validation 選定 A／B 中的部署候選：{evaluation['selected_model']}。", "",
            f"CatBoost 訓練與評估階段共 {evaluation.get('training_evaluation_elapsed_seconds',0):.2f} 秒（不含另記入分析預算的補充 QC）。", "",
            f"Train-only 類別先驗基準（固定用 argmax U）：{evaluation['train_prior_baseline']['competition_score']:.4f}。", "",
            f"A 減先驗基準，配對棋手 bootstrap：{evaluation['paired_A_minus_prior']}。", "",
            f"B 減 A，配對棋手 bootstrap：{evaluation['paired_B_minus_A']}。", "",
            f"固定相同決策方式的 B 減 A：{evaluation.get('paired_B_minus_A_by_decision',{})}。", "",
            f"三個 shuffled seed 的分數平均 {evaluation['shuffle_score_mean']:.4f}、樣本標準差 {evaluation['shuffle_score_std']:.4f}。B 減 shuffled 平均的配對 bootstrap：{evaluation['paired_B_minus_shuffled_mean']}。", "",
            "每類指標、完整混淆矩陣見 evaluation.json 與各方法的 *.confusion.csv；逐局與棋手機率分別見 *.test_game_probabilities.csv、*.test_player_probabilities.csv。三個 shuffled seed 只衡量此打亂操作的變異，沒有涵蓋重新切分或模型訓練 seed 的全部不確定性。", "", "## 結論", ""]
        signal=evaluation['paired_A_minus_prior']['ci95'][0]>0
        extra=evaluation['paired_B_minus_A']['ci95'][0]>0
        order=evaluation['paired_B_minus_shuffled_mean']['ci95'][0]>0
        text += [f"- 平均決策品質彙整是否有棋力訊號：{'本 pilot 的 A 高於 train-only 先驗，配對區間支持存在訊號；仍不等同於只用單一平均目損的證明。' if signal else '證據不足以確認 A 優於 train-only 先驗。'}",
            f"- 連續表現是否有額外增益：{'B-A 的配對區間支持正向增益。' if extra else 'B-A 的配對區間未支持穩定正向增益。'}",
            f"- 是否超過抽樣／亂數波動：{'B 同時優於 A 與 shuffled 平均，這次配對抽樣支持順序特徵有用；仍需其他切分和訓練 seed 重複。' if extra and order else '不足以宣稱連續增益超過抽樣與打亂亂數波動。'}",
            "- 下一步：先增加棋手與每位棋手棋局、重複切分並縮小信賴區間；若重算差異或負目損仍明顯，優先提高分析精度。此實驗不足以直接支持加入關鍵局面特徵；更不能證明模型理解棋理。", ""]
    else:
        text += ["## 結論與阻礙", "", "A／B／B-shuffled 尚未產生有效分類成績；平均品質訊號、連續增益與是否超過抽樣波動均為證據不足。不能由 smoke test 推論棋力分類有效。", ""]
        if blocked: text += [f"實際阻礙：{blocked['error']}", ""]
        text += ["下一步先排除執行阻礙；若搜尋穩定度閘門失敗，先提高分析 visits、縮小樣本，不能用不可靠特徵硬跑分類。", ""]
    text += ["## 可重跑命令與輸出", "", "```powershell", "python -m unittest experiments.strength.test_pipeline -v", "python -u -m experiments.strength.run all", "```", "",
        "可用 audit、smoke、pilot、train 分階段執行；修改設定須指定新的 output_dir，避免覆蓋不同實驗。逐手原始值、錯誤、取樣位置／block ID 在 smoke.json／pilot.json。SQLite 快取保存完整歷史請求、分支位置、規則、貼目、搜尋預算，以及模型、引擎、設定雜湊，成功結果可續跑重用。", "",
        "## 來源", "", "- [任務資料說明](https://github.com/AILAB-NDHU/aicup2026-go-dataset)", "- [官方 KataGo Analysis Engine](https://github.com/lightvector/KataGo/blob/master/docs/Analysis_Engine.md)", "- [v1.18.2 規則別名原始定義](https://github.com/lightvector/KataGo/blob/v1.18.2/cpp/game/rules.cpp#L268)", "- 引擎與模型實際版本、雜湊與設定見 engine_provenance.json。", ""]
    if verification:
        text += [f"已執行的必要測試：{verification['unit_tests']['tests']} 項，全部通過；範圍包含 SGF／座標／pass、提子／自殺／劫、黑白視角、相同分支零損失、分組／重複隔離、區塊與缺失邊界、成對打亂、計分／邊界決策與完整歷史快取識別。", "",
                 "十份原始 CSV 的 SHA-256 見 data_hashes.json；Python／作業系統資訊見 environment.json。", ""]
    (out/"REPORT.md").write_text("\n".join(text),encoding="utf-8")

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--config',default='experiments/strength/config.json')
    args=p.parse_args(); build(json.loads(Path(args.config).read_text(encoding='utf-8')))
