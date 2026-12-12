# pdc-a2-fa23-bcs-018 (FA23-BCS-018)

Food-101 classifier: ResNet-50 fine-tuned on Kaggle T4 x2, served by FastAPI in Docker, retrained by Jenkins on every pushed `data/batch_*.csv`.

```
config/fa23-bcs-018.json   split config          split.py            instructor's split script (unchanged)
kaggle/train.py            first run + retrain   kaggle/kernel-metadata.json
app/main.py                /accuracy, /predict   Dockerfile          python:3.11-slim + CPU torch
jenkins/build.sh           "Execute shell" step of the Freestyle job
```

## One-time setup (not automated)
1. Kaggle (phone-verified): create private datasets `fa23-bcs-018-batch` (any placeholder `batch_00.csv`) and
   `fa23-bcs-018-ckpt` (placeholder file; it must NOT contain `model.pt` until the first model exists).
2. Part-I: run `kaggle/train.py` in a Kaggle notebook (GPU T4 x2, Food-101 attached, internet on). Run once with
   `BENCH=1` for the 1-GPU vs 2-GPU epoch times. Download `model.pt`, `metrics.json`.
3. Upload both files as a new version of the ckpt dataset, then `docker build` + push `:latest` and `:build-0`;
   run the container with `docker run -d --restart always -p 8000:8000 <user>/fa23-bcs-018-food101:latest`.
4. Jenkins (VM >= 4 GB, Docker + Kaggle CLI + python3 installed, `jenkins` user in the `docker` group): Freestyle job,
   SCM = this repo, trigger = "GitHub hook trigger for GITScm polling", webhook `http://<jenkins-ip>:8080/github-webhook/`,
   credentials bound as `KAGGLE_USERNAME`, `KAGGLE_KEY`, `DOCKER_USER`, `DOCKER_TOKEN`; shell step = `bash jenkins/build.sh`.
   Security: "Logged-in users can do anything" + "Allow anonymous read access".
5. Check the T4 x2 option name with `kaggle kernels push --help` and set `KAGGLE_ACCELERATOR` if it differs from the default.

## Pipeline behaviour
Waits on Kaggle for up to 12 hours while the run is queued or running and fails only if Kaggle reports an error
(plus a safeguard if the Kaggle CLI is unreachable for 30 consecutive polls). The assignment's 40-minute timeout was replaced
on request because Kaggle GPU runs can sit in a queue. Keep Jenkins and the app running, and push nothing to the repo, until
grading is announced as over.
