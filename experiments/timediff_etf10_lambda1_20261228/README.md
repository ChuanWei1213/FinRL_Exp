# E0 λ=1.0：10 檔 ETF（SPY VTI QQQ VUG VTV IJH IWF IVW VGT IJR）

檢查 Dow 10 上的 E0 結果換一組標的後是否還在。R／H／C／D × 3 事件 × PPO seeds 1–10，共 120 個模型。
Dow 10 的同 λ 對照在 `../timediff_e0_lambda1_20261228/`。

## 檔案

- `download_prices.py`、`prices_etf10.source.json`：Yahoo 股價下載程式，以及實際使用檔案的雜湊。
- `train_lambda1.sh`：訓練 TimeDiff（λ=1.0，10,000 步）。`check_lambda1.py`：生成品質初檢。
- `generate_lambda1_train_x25.py`、`check_x25.py`：25 倍候選，只生成 train；以及驗收。
- `run_ppo.sh`、`run_ppo.py`、`summarize_ppo.py`：D 組校準、訓練、回測與彙整。
- `finrl_etf10.patch`：執行時對 FinRL `488d67d7` 的兩處改動（ETF 標的；沒有合成驗證路徑時略過）。**沒有套用到本 repo 的 `finrl/`**，直接套用會讓 Dow 10 實驗改用 ETF。
- `results/`：逐 seed 回測、配對差、D 組參數和路徑驗收。

## 重現

程式是執行時的原樣，路徑固定為 `/mnt/sda1/juliana/etf10`，換機器要改。工作資料夾需要：

- `TimeDiff/`：TimeDiff 分支 `etf10-ijr` 的 `998fca1`，並附 `SOURCE_COMMIT`。
- `FinRL_Exp/`：本 repo 的 `488d67d7`，套用 `finrl_etf10.patch`。
- `prices_etf10.csv`：下載程式輸出的 `prices_2004.csv`。Yahoo 會回溯調整還原價，重新下載的雜湊可能不同。
- 生成後建立連結 `lambda_1p0/f0 -> generation_x25`。

## 讀結果時注意

- `tables.md` 有兩種選模：`best_validation`（2018–2019 真實驗證期）和 `final32`（固定練到 258,048 步）。C／D 的優勢主要出現在 `final32`；`best_validation` 下各組差距小很多，多數區間含 0。
- E0 用事件的真實報酬和波動當條件，不是可實現的績效。
- 生成的熊市與 H 路徑標的間相關性偏低（0.50、0.43，真實 0.91），和 H 組的比較要小心。
- D 組參數在 ETF 上重新校準，和 Dow 10 不同。
- 模型、合成路徑和股價不在 repo。
