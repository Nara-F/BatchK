set -eu
bash src/bench.sh
python src/replay.py --budget-us "$1" --round "$2"
