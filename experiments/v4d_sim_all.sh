#!/bin/sh
# All validation runs on the study laptop, no GPU. Finished parts are skipped, so an interrupted run can simply be started again.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1
V=results/v4d_sim/validate; C=analysis/v4d_checked; L=results/v4d_sim/logs; E=results/v4d_sim/e2e
mkdir -p $L
[ -f $E/truth_qwen25new.csv ] || python experiments/v4d_sim_e2e.py write
for t in flan qwen; do [ -f $C/original/${t}_policy.csv ] || python experiments/v4d_analyze.py model $t --original --out $C/original > $L/$t.log 2>&1 & done
for t in llama32 qwen3 gemma3 phi4mini qwen25new; do [ -f $E/tables/${t}_policy.csv ] || python experiments/v4d_sim_e2e.py model $t > $L/$t.log 2>&1 & done
wait
echo "analyses done $(date +%T)"
for s in null_mixed small_mixed large_mixed small null large signals_equal null_n150 small_n150 large_n150 null_noisy large_noisy null_strong_base small_strong_base; do
  [ -f $V/${s}_summary.csv ] || python experiments/v4d_sim.py validate $s 240 150 || exit 1
done
[ -f $C/near_zero_rule.csv ] || python experiments/v4d_sim_rule.py || exit 1
[ -f $C/signal_interval_draws.csv ] || python experiments/v4d_sim_draws.py || exit 1
[ -f $C/sim_family_null.csv ] || python experiments/v4d_sim.py family null 400 || exit 1
[ -f $C/sim_family_signals_equal.csv ] || python experiments/v4d_sim.py family signals_equal 200
echo "all done $(date +%T)"
