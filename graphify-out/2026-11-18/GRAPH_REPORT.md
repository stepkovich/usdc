# Graph Report - USDC  (2026-11-18)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 852 nodes · 2012 edges · 65 communities (39 shown, 26 thin omitted)
- Extraction: 99% EXTRACTED · 1% INFERRED · 0% AMBIGUOUS · INFERRED: 23 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `adcd42e9`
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
- config.py
- lightgbm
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
- nn_candles/script.py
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
- monthly_retrain.sh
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
- backfill.sh
- judge_server.sh

## God Nodes (most connected - your core abstractions)
1. `Executor` - 34 edges
2. `Ml5hEngine` - 29 edges
3. `LobBot` - 29 edges
4. `api_code()` - 20 edges
5. `main()` - 16 edges
6. `fire()` - 14 edges
7. `main()` - 12 edges
8. `SymbolFilters` - 8 edges
9. `feature_row()` - 8 edges
10. `signals_and_rows()` - 8 edges

## Surprising Connections (you probably didn't know these)
- `hourly_report()` --uses--> `Ml5hEngine`  [INFERRED]
  main.py → ml5h/engine.py
- `hourly_report()` --uses--> `LobBot`  [INFERRED]
  main.py → lob/engine.py
- `main()` --calls--> `init()`  [EXTRACTED]
  main.py → bot/telegram.py
- `main()` --calls--> `Ml5hEngine`  [EXTRACTED]
  main.py → ml5h/engine.py
- `main()` --calls--> `Executor`  [EXTRACTED]
  main.py → bot/executor.py

## Import Cycles
- None detected.

## Communities (65 total, 26 thin omitted)

### Community 0 - "Ml5hEngine"
Cohesion: 0.07
Nodes (10): fire(), init(), notify_daily(), notify_entry(), notify_error(), notify_stop(), notify_tp(), send() (+2 more)

### Community 1 - "daily_judge.py"
Cohesion: 0.11
Nodes (20): feature_row(), g_cross(), make_features(), sym_id(), csv_path(), daterange(), dl(), download_days() (+12 more)

### Community 2 - "reentry_test/script.py"
Cohesion: 0.07
Nodes (13): build_arrays(), eval_pnl(), log(), make_feats(), qcode_of(), build_arrays(), log(), make_feats() (+5 more)

### Community 3 - "numpy"
Cohesion: 0.09
Nodes (16): med_norm(), trade_sim(), med_norm(), qskill(), stop_sim(), sym_id(), gate_trades(), make_feats() (+8 more)

### Community 5 - "os"
Cohesion: 0.09
Nodes (15): build_arrays(), find_zip(), log(), make_feats(), build_arrays(), find_zip(), log(), make_feats() (+7 more)

### Community 6 - "time"
Cohesion: 0.08
Nodes (7): make_feats(), run_exam(), run_config(), sym_id(), med_norm(), med_norm(), eval_cell2()

### Community 7 - "pandas"
Cohesion: 0.09
Nodes (13): gate_trades(), make_feats(), collect(), make_feats(), _add_npz(), funding_feats(), gate_trades(), gate_trades() (+5 more)

### Community 8 - "main.py"
Cohesion: 0.12
Nodes (5): Config, install(), api_code(), hourly_report(), main()

### Community 9 - "zlib"
Cohesion: 0.10
Nodes (9): make_feats(), sym_id(), gate_trades(), null_pct(), sym_id(), sym_id(), make_feats(), gate_trades() (+1 more)

### Community 10 - "recorder.py"
Cohesion: 0.15
Nodes (11): Archive, compute_row(), _ladder_feats(), make_depth_handler(), handler(), make_trade_handler(), handler(), run() (+3 more)

### Community 13 - "glob"
Cohesion: 0.16
Nodes (7): med_norm(), exit_price(), med_norm(), build_dataset(), evaluate(), load_bookshelf(), load_new()

### Community 14 - "nn_v6/script.py"
Cohesion: 0.12
Nodes (3): CNNNet, day_skill(), LSTMNet

### Community 15 - "config.py"
Cohesion: 0.17
Nodes (4): load_dotenv(), LobConfig, ML5HConfig, Mode

### Community 17 - "lightgbm"
Cohesion: 0.17
Nodes (5): _fday(), simulate(), _fday(), walk_forward(), make_feats()

### Community 18 - "vwap_colleague/script.py"
Cohesion: 0.17
Nodes (6): day_start(), funding_at(), load_15m(), prep(), rsi_series(), run()

### Community 19 - "unified"
Cohesion: 0.14
Nodes (13): driver, options, max-file, max-size, services, unified, build, container_name (+5 more)

### Community 21 - "chronos_storm/script.py"
Cohesion: 0.19
Nodes (3): chronos_batch(), make_feats(), storm_metrics()

### Community 22 - "storm_book/script.py"
Cohesion: 0.19
Nodes (3): fetch(), get_symbol(), parse()

### Community 23 - "storm-h1/script.py"
Cohesion: 0.19
Nodes (5): build_arrays(), eval_horizons(), log(), make_feats(), qcode_of()

### Community 24 - "storm-h2/script.py"
Cohesion: 0.19
Nodes (5): build_arrays(), eval_horizons(), log(), make_feats(), qcode_of()

### Community 25 - "storm-m15/script.py"
Cohesion: 0.19
Nodes (5): build_arrays(), eval_horizons(), log(), make_feats(), qcode_of()

### Community 26 - "storm-m30/script.py"
Cohesion: 0.19
Nodes (5): build_arrays(), eval_horizons(), log(), make_feats(), qcode_of()

### Community 27 - "storm-m5/script.py"
Cohesion: 0.19
Nodes (5): build_arrays(), eval_horizons(), log(), make_feats(), qcode_of()

### Community 29 - "storm_oi/script.py"
Cohesion: 0.18
Nodes (5): fetch(), get_symbol(), collect(), make_feats(), oi_feats()

### Community 30 - "usdc_maker/script.py"
Cohesion: 0.21
Nodes (6): fetch(), fetch_parse(), get_symbol(), make_feats(), parse(), simulate()

### Community 31 - "nn_confirm/script.py"
Cohesion: 0.20
Nodes (3): fit_net(), Net, trade_money()

### Community 32 - "zipfile"
Cohesion: 0.24
Nodes (3): dl(), metrics_frame(), oi_feats()

### Community 33 - "horizon_sweep/script.py"
Cohesion: 0.22
Nodes (4): eval_horizons(), log(), make_feats(), signals()

### Community 34 - "nn_candles/script.py"
Cohesion: 0.25
Nodes (3): CNNNet, raw_windows(), train_cnn()

### Community 35 - "storm_exam/script.py"
Cohesion: 0.22
Nodes (3): collect(), make_feats(), pnl_col()

### Community 36 - "storm_usdc_oos/script.py"
Cohesion: 0.31
Nodes (4): frame_of(), make_feats(), read_zip(), run_family()

### Community 37 - "gate_keeper/script.py"
Cohesion: 0.32
Nodes (5): fetch(), get_symbol(), med_norm(), parse(), simulate_by_sym()

### Community 38 - "ml5h_exam1h/script.py"
Cohesion: 0.29
Nodes (3): make_feats(), senior_trend(), simulate()

### Community 39 - "storm_xray/script.py"
Cohesion: 0.29
Nodes (4): collect(), make_feats(), qrank(), trail_pnl()

### Community 44 - "ml5h_stopsens/script.py"
Cohesion: 0.29
Nodes (3): collect_trades(), make_feats(), pnl_for()

### Community 45 - "storm_plus_book/script.py"
Cohesion: 0.38
Nodes (3): fetch(), get_symbol(), parse()

### Community 46 - "monthly_retrain.sh"
Cohesion: 0.33
Nodes (3): deploy.sh script, notify(), monthly_retrain.sh script

### Community 49 - "storm_dip/script.py"
Cohesion: 0.33
Nodes (3): collect(), lim_pnl(), make_feats()

### Community 54 - "meta_chain.sh"
Cohesion: 0.83
Nodes (3): say(), meta_chain.sh script, tg()

## Knowledge Gaps
- **26 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Executor` connect `Executor` to `main.py`, `Decimal`, `unwrap`, `.__init__`, `SymbolFilters`?**
  _High betweenness centrality (0.063) - this node is a cross-community bridge._
- **Should `Ml5hEngine` be split into smaller, more focused modules?**
  _Cohesion score 0.06638714185883997 - nodes in this community are weakly interconnected._
- **Why does `Ml5hEngine` connect `Ml5hEngine` to `main.py`?**
  _High betweenness centrality (0.057) - this node is a cross-community bridge._
- **Should `daily_judge.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1111111111111111 - nodes in this community are weakly interconnected._
- **Why does `LobBot` connect `LobBot` to `main.py`, `.resync`?**
  _High betweenness centrality (0.049) - this node is a cross-community bridge._
- **Should `reentry_test/script.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06756756756756757 - nodes in this community are weakly interconnected._
- **Should `numpy` be split into smaller, more focused modules?**
  _Cohesion score 0.08739495798319327 - nodes in this community are weakly interconnected._