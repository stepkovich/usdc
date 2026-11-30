# Graph Report - USDC  (2026-11-18)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 851 nodes · 2011 edges · 63 communities (38 shown, 25 thin omitted)
- Extraction: 99% EXTRACTED · 1% INFERRED · 0% AMBIGUOUS · INFERRED: 20 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `e6dc2023`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Ml5hEngine
- daily_judge.py
- reentry_test/script.py
- numpy
- LobBot
- os
- time
- pandas
- main.py
- zlib
- recorder.py
- Executor
- nn_probe/script.py
- glob
- nn_v6/script.py
- Decimal
- vwap_colleague/script.py
- unified
- unwrap
- chronos_storm/script.py
- storm_book/script.py
- storm-h1/script.py
- storm-h2/script.py
- storm-m15/script.py
- storm-m30/script.py
- storm-m5/script.py
- SymbolFilters
- storm_oi/script.py
- usdc_maker/script.py
- nn_confirm/script.py
- zipfile
- horizon_sweep/script.py
- storm_exam/script.py
- storm_usdc_oos/script.py
- gate_keeper/script.py
- ml5h_exam1h/script.py
- storm_xray/script.py
- book_lab/script.py
- ml5h_dipconfirm/script.py
- ml5h_dipexam/script.py
- ml5h_diptrend/script.py
- ml5h_stopsens/script.py
- storm_plus_book/script.py
- io
- regime_gate/script.py
- storm_dip/script.py
- exit_levers/script.py
- gated_map/script.py
- meta_freeze/script.py
- storm_meta/script.py
- meta_chain.sh
- .__init__
- .resync
- tg_notify.sh
- retrain_server.sh
- system_audit.sh
- daily_judge.sh script

## God Nodes (most connected - your core abstractions)
1. `Executor` - 34 edges
2. `Ml5hEngine` - 29 edges
3. `LobBot` - 29 edges
4. `api_code()` - 20 edges
5. `main()` - 15 edges
6. `fire()` - 14 edges
7. `main()` - 12 edges
8. `SymbolFilters` - 8 edges
9. `main()` - 8 edges
10. `writer_task()` - 8 edges

## Surprising Connections (you probably didn't know these)
- `hourly_report()` --uses--> `Ml5hEngine`  [INFERRED]
  main.py → ml5h/engine.py
- `main()` --calls--> `init()`  [EXTRACTED]
  main.py → bot/telegram.py
- `main()` --calls--> `Ml5hEngine`  [EXTRACTED]
  main.py → ml5h/engine.py
- `main()` --calls--> `Executor`  [EXTRACTED]
  main.py → bot/executor.py
- `hourly_report()` --references--> `Config`  [EXTRACTED]
  main.py → bot/config.py

## Import Cycles
- None detected.

## Communities (63 total, 25 thin omitted)

### Community 0 - "Ml5hEngine"
Cohesion: 0.07
Nodes (10): fire(), init(), notify_daily(), notify_entry(), notify_error(), notify_stop(), notify_tp(), send() (+2 more)

### Community 1 - "daily_judge.py"
Cohesion: 0.06
Nodes (18): fetch(), get_symbol(), fetch(), get_symbol(), parse(), fetch(), get_symbol(), parse() (+10 more)

### Community 2 - "reentry_test/script.py"
Cohesion: 0.05
Nodes (8): _fday(), simulate(), _fday(), CNNNet, LSTMNet, CNNNet, day_skill(), LSTMNet

### Community 3 - "numpy"
Cohesion: 0.13
Nodes (4): measure(), api_code(), LobBot, main()

### Community 4 - "LobBot"
Cohesion: 0.08
Nodes (18): med_norm(), trade_sim(), med_norm(), qskill(), make_feats(), senior_trend(), simulate(), _add_npz() (+10 more)

### Community 5 - "os"
Cohesion: 0.11
Nodes (20): feature_row(), g_cross(), make_features(), sym_id(), csv_path(), daterange(), dl(), download_days() (+12 more)

### Community 6 - "time"
Cohesion: 0.08
Nodes (15): build_arrays(), find_zip(), log(), make_feats(), build_arrays(), find_zip(), log(), make_feats() (+7 more)

### Community 7 - "pandas"
Cohesion: 0.07
Nodes (8): med_norm(), exit_price(), med_norm(), exit_price(), med_norm(), med_norm(), med_norm(), eval_cell2()

### Community 8 - "main.py"
Cohesion: 0.12
Nodes (12): gate_trades(), make_feats(), collect(), make_feats(), collect(), make_feats(), gate_trades(), make_feats() (+4 more)

### Community 9 - "zlib"
Cohesion: 0.10
Nodes (10): eval_cell(), med_norm(), eval_horizons(), log(), make_feats(), make_feats(), run_exam(), walk_forward() (+2 more)

### Community 11 - "Executor"
Cohesion: 0.13
Nodes (10): fetch(), get_symbol(), med_norm(), parse(), simulate_by_sym(), collect(), make_feats(), fetch() (+2 more)

### Community 12 - "nn_probe/script.py"
Cohesion: 0.12
Nodes (7): make_feats(), stop_sim(), sym_id(), gate_trades(), make_feats(), sym_id(), make_feats()

### Community 13 - "glob"
Cohesion: 0.17
Nodes (5): Config, load_dotenv(), LobConfig, ML5HConfig, Mode

### Community 14 - "nn_v6/script.py"
Cohesion: 0.19
Nodes (9): compute_row(), _ladder_feats(), make_depth_handler(), handler(), make_trade_handler(), handler(), run(), SymState (+1 more)

### Community 16 - "Decimal"
Cohesion: 0.17
Nodes (6): day_start(), funding_at(), load_15m(), prep(), rsi_series(), run()

### Community 18 - "vwap_colleague/script.py"
Cohesion: 0.14
Nodes (13): driver, options, max-file, max-size, services, unified, build, container_name (+5 more)

### Community 20 - "unwrap"
Cohesion: 0.19
Nodes (3): chronos_batch(), make_feats(), storm_metrics()

### Community 21 - "chronos_storm/script.py"
Cohesion: 0.19
Nodes (5): build_arrays(), eval_horizons(), log(), make_feats(), qcode_of()

### Community 22 - "storm_book/script.py"
Cohesion: 0.19
Nodes (5): build_arrays(), eval_horizons(), log(), make_feats(), qcode_of()

### Community 23 - "storm-h1/script.py"
Cohesion: 0.19
Nodes (5): build_arrays(), eval_horizons(), log(), make_feats(), qcode_of()

### Community 24 - "storm-h2/script.py"
Cohesion: 0.19
Nodes (5): build_arrays(), eval_horizons(), log(), make_feats(), qcode_of()

### Community 25 - "storm-m15/script.py"
Cohesion: 0.19
Nodes (5): build_arrays(), eval_horizons(), log(), make_feats(), qcode_of()

### Community 27 - "storm-m5/script.py"
Cohesion: 0.21
Nodes (5): build_arrays(), eval_pnl(), log(), make_feats(), qcode_of()

### Community 28 - "SymbolFilters"
Cohesion: 0.20
Nodes (3): fit_net(), Net, trade_money()

### Community 29 - "storm_oi/script.py"
Cohesion: 0.24
Nodes (4): build_arrays(), log(), make_feats(), qcode_of()

### Community 30 - "usdc_maker/script.py"
Cohesion: 0.25
Nodes (3): CNNNet, raw_windows(), train_cnn()

### Community 31 - "nn_confirm/script.py"
Cohesion: 0.22
Nodes (3): collect(), make_feats(), pnl_col()

### Community 32 - "zipfile"
Cohesion: 0.31
Nodes (4): frame_of(), make_feats(), read_zip(), run_family()

### Community 33 - "horizon_sweep/script.py"
Cohesion: 0.29
Nodes (3): install(), hourly_report(), main()

### Community 35 - "storm_exam/script.py"
Cohesion: 0.29
Nodes (4): collect(), make_feats(), qrank(), trail_pnl()

### Community 41 - "ml5h_dipconfirm/script.py"
Cohesion: 0.29
Nodes (3): gate_trades(), null_pct(), sym_id()

### Community 42 - "ml5h_dipexam/script.py"
Cohesion: 0.29
Nodes (3): gate_trades(), make_feats(), senior_ok()

### Community 43 - "ml5h_diptrend/script.py"
Cohesion: 0.29
Nodes (3): collect_trades(), make_feats(), pnl_for()

### Community 44 - "ml5h_stopsens/script.py"
Cohesion: 0.33
Nodes (3): deploy.sh script, notify(), monthly_retrain.sh script

### Community 45 - "storm_plus_book/script.py"
Cohesion: 0.33
Nodes (3): dl(), metrics_frame(), oi_feats()

### Community 48 - "regime_gate/script.py"
Cohesion: 0.33
Nodes (3): collect(), lim_pnl(), make_feats()

### Community 49 - "storm_dip/script.py"
Cohesion: 0.33
Nodes (3): collect(), make_feats(), race_pnl()

### Community 52 - "meta_freeze/script.py"
Cohesion: 0.83
Nodes (3): say(), meta_chain.sh script, tg()

## Knowledge Gaps
- **25 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Executor` connect `recorder.py` to `horizon_sweep/script.py`, `monthly_retrain.sh`, `config.py`, `lightgbm`, `unified`, `storm_meta/script.py`, `storm-m30/script.py`?**
  _High betweenness centrality (0.063) - this node is a cross-community bridge._
- **Should `Ml5hEngine` be split into smaller, more focused modules?**
  _Cohesion score 0.0693815987933635 - nodes in this community are weakly interconnected._
- **Why does `Ml5hEngine` connect `Ml5hEngine` to `lightgbm`, `horizon_sweep/script.py`?**
  _High betweenness centrality (0.056) - this node is a cross-community bridge._
- **Should `daily_judge.py` be split into smaller, more focused modules?**
  _Cohesion score 0.056429232192414434 - nodes in this community are weakly interconnected._
- **Why does `LobBot` connect `numpy` to `lightgbm`, `horizon_sweep/script.py`?**
  _High betweenness centrality (0.049) - this node is a cross-community bridge._
- **Should `reentry_test/script.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05 - nodes in this community are weakly interconnected._
- **Should `numpy` be split into smaller, more focused modules?**
  _Cohesion score 0.13086770981507823 - nodes in this community are weakly interconnected._