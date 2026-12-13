#!/bin/bash
# Jenkins Freestyle "Execute shell" step.
# Credentials bindings (Jenkins Credentials):  KAGGLE_USERNAME + KAGGLE_KEY (secret text / username-password),
#                                              DOCKER_USER + DOCKER_TOKEN.
# Job env (or edit here): APP_PORT (default 8000), KAGGLE_ACCELERATOR (see "kaggle kernels push --help").
set -euo pipefail

APP_PORT="${APP_PORT:-8000}"
APP_URL="${APP_URL:-http://localhost:$APP_PORT}"
ACCEL="${KAGGLE_ACCELERATOR:-NvidiaTeslaT4}"   # verify the T4 x2 name with: kaggle kernels push --help
ROLL=fa23-bcs-018
IMAGE="$DOCKER_USER/$ROLL-food101"
BATCH_DS="$KAGGLE_USERNAME/$ROLL-batch"
CKPT_DS="$KAGGLE_USERNAME/$ROLL-ckpt"
KERNEL="$KAGGLE_USERNAME/$ROLL-train"
MAX_WAIT=$((12*3600))                          # keep waiting while Kaggle queues/runs (up to 12 h)
export KAGGLE_USERNAME KAGGLE_KEY

wait_dataset_ready() {                         # $1 = owner/slug
  local deadline=$((SECONDS+3600)) s
  sleep 30                                     # let the new version register before trusting "ready"
  while [ $SECONDS -lt $deadline ]; do
    s=$(kaggle datasets status "$1" 2>&1 || true); echo "dataset $1: $s"
    echo "$s" | grep -qi '^ready' && return 0
    echo "$s" | grep -qiE 'error|fail' && { echo "dataset $1 failed"; return 1; }
    sleep 15
  done
  echo "dataset $1 not ready in time"; return 1
}

# ---- (1) find the batch file added/changed by the latest commit ----
BATCH=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '^data/batch_.*\.csv$' | tail -n1 || true)
if [ -z "$BATCH" ]; then echo "No batch file in the latest commit - nothing to do."; exit 0; fi
BNAME=$(basename "$BATCH" .csv)
echo "Batch file: $BATCH ($(wc -l < "$BATCH") lines)"

rm -rf batch_upload ckpt_upload kaggle_out; mkdir -p batch_upload kaggle_out
cp "$BATCH" batch_upload/
cat > batch_upload/dataset-metadata.json <<EOF
{"title": "$ROLL-batch", "id": "$BATCH_DS", "licenses": [{"name": "CC0-1.0"}]}
EOF
kaggle datasets version -p batch_upload -m "$BNAME build $BUILD_NUMBER"
wait_dataset_ready "$BATCH_DS"

# ---- (2) start retraining on Kaggle (T4 x2) ----
sed -i "s#KAGGLE_USER#$KAGGLE_USERNAME#g" kaggle/kernel-metadata.json
kaggle kernels push -p kaggle/ --accelerator "$ACCEL"

# ---- (3) poll until finished: wait while queued/running, fail only on a Kaggle error ----
START=$SECONDS; FAILS=0
while true; do
  if OUTP=$(kaggle kernels status "$KERNEL" 2>&1); then
    FAILS=0; echo "[$(( (SECONDS-START)/60 )) min] $OUTP"
    L=$(echo "$OUTP" | tr 'A-Z' 'a-z')
    case "$L" in
      *complete*) break ;;
      *error*|*cancel*|*fail*) echo "Kaggle reported an error: $OUTP"; exit 1 ;;
    esac                                        # queued / running / new -> keep waiting
  else
    FAILS=$((FAILS+1)); echo "status call failed ($FAILS): $OUTP"      # transient CLI/network problem
    [ $FAILS -ge 30 ] && { echo "Kaggle CLI unreachable too long"; exit 1; }
  fi
  [ $((SECONDS-START)) -gt $MAX_WAIT ] && { echo "Waited 12 h without a result"; exit 1; }
  sleep 60
done

# ---- (4) download the results ----
kaggle kernels output "$KERNEL" -p kaggle_out
kaggle_log=$(ls kaggle_out/*.log 2>/dev/null || true); [ -n "$kaggle_log" ] && grep -m1 "GPU count" "$kaggle_log" || true
[ -f kaggle_out/model.pt ] && [ -f kaggle_out/metrics.json ] || { echo "model.pt/metrics.json missing"; exit 1; }
cp kaggle_out/model.pt kaggle_out/metrics.json .

# ---- Gate ----
OLD=$(curl -sf --max-time 10 "$APP_URL/accuracy" | python3 -c 'import sys,json;print(json.load(sys.stdin)["accuracy"])' 2>/dev/null || echo 0)
NEW=$(python3 -c 'import json;print(json.load(open("metrics.json"))["accuracy"])')
echo "running app accuracy=$OLD  new accuracy=$NEW"
if python3 -c "import sys;sys.exit(0 if float('$NEW')>float('$OLD') else 1)"; then
  python3 - <<EOF
import json
m = json.load(open("metrics.json"))
m["model_version"] = "build-$BUILD_NUMBER"
m["trained_on_batch"] = "$BNAME"
json.dump(m, open("metrics.json", "w"), indent=2)
EOF
  mkdir -p ckpt_upload && cp model.pt metrics.json ckpt_upload/
  cat > ckpt_upload/dataset-metadata.json <<EOF
{"title": "$ROLL-ckpt", "id": "$CKPT_DS", "licenses": [{"name": "CC0-1.0"}]}
EOF
  kaggle datasets version -p ckpt_upload -m "build $BUILD_NUMBER ($BNAME) acc=$NEW"
  wait_dataset_ready "$CKPT_DS"

  echo "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
  docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
  docker push "$IMAGE:latest"
  docker push "$IMAGE:build-$BUILD_NUMBER"
  docker rm -f food101 || true
  docker run -d --name food101 --restart always -p "$APP_PORT:8000" "$IMAGE:latest"
  echo "model deployed"
else
  echo "model rejected"
fi
