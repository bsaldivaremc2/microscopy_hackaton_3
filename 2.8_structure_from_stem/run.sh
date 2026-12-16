#!/usr/bin/env bash
# Reproduce 2.8 end to end (about 45 min on one 12 GB GPU).
set -e
cd "$(dirname "$0")"
python -c "from huggingface_hub import snapshot_download as d; import data as S; d('knc6/microscopygpt-c2db-stem', repo_type='dataset', local_dir=S.D + '/hf')"
python protos.py                                   # prototype ids of training structures
for s in 0 1; do
  python cnn.py --full --cls_w 0.0 --seed $s       # lattice / n_atoms regressors
  python cnn.py --full --cls_w 0.5 --seed $s       # + prototype classifier
done
python predict.py                                  # -> results/*.csv(.zip), results/test_metrics.json
