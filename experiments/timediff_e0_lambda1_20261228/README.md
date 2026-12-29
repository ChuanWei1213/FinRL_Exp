# E0 λ=1.0：Dow 10

沿用原 E0 的日期、訓練長度（258,048 步）和 PPO seeds 1–10，只把 TimeDiff 的 λ 從 0.5 改為 1.0。
`run_all.sh` 可續跑：補足候選（5 倍不足改 25 倍）→ 建 bank → 訓練 120 個模型 → 回測。彙整用 `summarize.py`。
需要先有 λ=1.0 的生成結果 `$TIMEDIFF_FINRL_ROOT/e0_lambda1/generation/f0`。

- `results/`：逐 seed 回測、配對差、彙整表。
- `tables.md` 同時列出驗證期選模和固定最後一次更新。C／D 的優勢主要出現在後者；前者各組差距小很多，多數區間含 0。
- 2020 急跌加到 25 倍候選後仍只有 582/800 條路徑。
- E0 用事件的真實報酬和波動當條件，不是可實現的績效。
- 模型和合成路徑不在 repo。ETF 版本見 `../timediff_etf10_lambda1_20261228/`。
