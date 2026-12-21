#!/usr/bin/env bash
# End-to-end loopback smoke or closed-loop throughput sample.
set -euo pipefail
lanes=${1:-2}
batch=${2:-32}
calls=${3:-2}
port=${4:-50051}
k=${5:-10}
mkdir -p build
tmp=$(mktemp -d build/service.XXXXXX)
python3 - "$tmp" "$k" <<'PY'
from pathlib import Path
import random,sys
p=Path(sys.argv[1])
rng=random.Random(42)
with (p/'db').open('w') as f:
    print(100000,128,file=f)
    for i in range(100000):
        f.write(str(i%100)+" "+" ".join(rng.choices(list("012345678"),k=127))+"\n")
(p/'query').write_text('1'+' 0'*127)
(p/'expected').write_text(''.join(f'{(i%1000)*100+99-i//1000} {99-i//1000}\n' for i in range(int(sys.argv[2]))))
PY
build/server "$tmp/db" "$lanes" "$batch" "$port" "$k" > "$tmp/server.log" 2>&1 &
pid=$!
cleanup() {
    if kill -0 "$pid" 2>/dev/null; then kill -TERM "$pid"; wait "$pid"; fi
}
trap cleanup EXIT
for i in {1..300}; do
    if grep -q '^READY' "$tmp/server.log"; then break; fi
    if ! kill -0 "$pid" 2>/dev/null; then cat "$tmp/server.log"; exit 1; fi
    sleep .1
done
grep '^READY' "$tmp/server.log"
if build/client '1' 1 1 "$port" "$k" > "$tmp/error" 2>&1; then exit 1; fi
grep 'RPC 3 ' "$tmp/error"
q=$(cat "$tmp/query")
build/client "$q" 1 1 "$port" "$k" > "$tmp/warm"
head -n "$k" "$tmp/warm" | diff - "$tmp/expected"
build/client "$q" 16 "$calls" "$port" "$k" > "$tmp/result"
head -n "$k" "$tmp/result" | diff - "$tmp/expected"
tail -1 "$tmp/result"
kill -TERM "$pid"
wait "$pid"
trap - EXIT
rm -f "$tmp"/{db,query,expected,server.log,error,warm,result}
rmdir "$tmp"
