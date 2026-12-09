#!/bin/bash
# One command on a Vast GPU box:  bash run_hisum.sh 2000
# Downloads Mr. HiSum labels (Google Drive) + needed YouTube-8M shards, builds pieces, trains, writes REPORT.
set -euo pipefail
TARGET=${1:-2000}
cd "$(dirname "$0")"
pip install -q h5py xgboost gdown pandas scikit-learn matplotlib scipy
mkdir -p dataset
[ -s dataset/mr_hisum.h5 ]   || gdown -q 1ahLq7h-VE410cVTsRl1Kwno4mIQeQdkr -O dataset/mr_hisum.h5
[ -s dataset/metadata.csv ]  || gdown -q 1GhUSEzPif5h2sUtHsSK9zn4qlEqeKcgY -O dataset/metadata.csv
ls -la dataset
python hisum_build.py --target "$TARGET" --out data_hisum
python hisum_train.py --data data_hisum --out results_hisum
tar czf results_hisum.tgz results_hisum data_hisum/videos.csv
echo "ALL DONE $(date)"
