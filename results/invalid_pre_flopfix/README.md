# Invalid extraction results (before commit 2738528)

Do not cite, plot or merge anything in this directory.

Every student recorded here was evaluated after the FLOP accounting had run one
real SGD step (learning rate 0.1, Gaussian-noise inputs, random targets, train
mode) on it; two steps for the `best` and `jbda` attacks. See the commit message
of 2738528 and `tests/test_flops.py::test_cost_measurement_never_touches_the_model`.

Affected fields in every record: `student_clean_acc`, `student_aa_acc`,
`student_pgd40_acc`, `fidelity_clean`, `fidelity_adv`, `tau`, the watermark
rates, and everything derived from them (`defenses.jsonl`, `analysis_*.json`,
fig1, fig2, `table1_leverage.md`).

Not affected, and therefore not moved: `../victim_cache.json` and
`../victim_cache_parts/` (victim accuracies), `../margins.jsonl` and
`../margin_shards/` (victim boundary margins). The attacker FLOP counts in these
records (`c_query`, `c_synthesis`, `c_student`, `c_total`) are also correct.
`figures_n1000/fig3_margin_cdf.*` is derived from the unaffected margins and was
moved only to keep the figure set together.

The files are kept for the record. They were moved out of `results/` because
`scripts/run_sweep.py` skips any run it finds in `results/results.jsonl` or in a
shard, which would have turned the rerun into a no-op.
