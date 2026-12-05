# Lab 6: Logging and monitoring with the ELK stack

For this lab I chose the ELK lab from the course repo
([Labs/ELK_Labs/ELK_Docker](https://github.com/raminmohammadi/MLOps/tree/main/Labs/ELK_Labs/ELK_Docker)).
The original runs Elasticsearch, Logstash, Kibana and Metricbeat with Docker Compose, and two Python scripts write
plain-text logs about model training and data drift for Logstash to read. I rebuilt it as a small ML monitoring
pipeline on the Elastic Stack 7.16.2. Two ML jobs (training and a drift monitor) run as containers and write JSON
logs, Filebeat ships them to Logstash, and Logstash parses them, raises alerts and routes them to separate indices.
A Kibana dashboard that's imported automatically shows the results.

![The ML Monitorings dashboard after a run](docs/dashboard.png)

## What I changed

### The logging pipeline (the lab's core concept)

| | Original lab | My version |
|---|---|---|
| Log format | Plain-text lines | JSON Lines, one JSON object per line, so every field arrives typed |
| Shipping | Logstash reads the log files itself. `filebeat.yml` exists, but Filebeat is never started | Filebeat tails `logs/*.jsonl` and sends each line to Logstash on port 5044 |
| Parsing | `codec => json` on plain text, then grok patterns that mostly don't match, and anything grok does extract is stored as text | A `json` filter, so numbers stay numbers and Kibana can chart them |
| Timestamps | The time Logstash read the line | The time the event happened (`date` filter) |
| Duplicates | Every Logstash restart re-reads the files and stores everything again | Each document's ID is a hash of its log line, so a re-sent line overwrites itself |
| Indices | `logstashtraining` and `logstashdriftdetection` | `ml-training`, `ml-drift` and `ml-app-logs`, picked by event type |
| Alerts | None | Three alert rules. Alerts are copied to `ml-alerts` and printed as `ALERT` lines |
| Startup | No healthchecks, and the Python scripts are started by hand on your machine | Healthchecks and an ordered startup, and the ML jobs run as containers in the same compose file |
| Kibana | Starts empty | A one-shot `kibana-setup` container imports the dashboard on startup |

The alert rules (in `logstash/logstash.conf`):

| Alert | Fires when |
|---|---|
| `low_training_f1` | a training run's validation F1 is below 0.92 |
| `data_drift` | 20% or more of the 30 features drifted in a batch |
| `performance_drop` | the model's F1 on a batch is below 0.85 |

The Elastic Stack features this uses: Filebeat's filestream input, Logstash's Beats input with the `json`, `date`,
`fingerprint` and `mutate` filters, conditionals that route events to different indices, Metricbeat's Docker and
stack monitoring modules, Kibana Lens, and Kibana's saved objects API for the dashboard import.

I also fixed bugs in the original. Its grok patterns didn't match the log lines (the drift F1 line uses different
wording, FPR and FNR were logged as numpy arrays, and `drift_type` was cut to one word), `filebeat.yml` expected TLS
certificates and a password this stack doesn't have, and Kibana was given `ELASTICSEARCH_URL`, the old 6.x setting
name. The first commit in this repo is the original lab, unchanged.

### Dataset, model and dashboard

- **Dataset:** [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic)
  from UCI (the copy that ships with scikit-learn), with 30 measurements per sample, instead of Iris and random
  `make_classification` data. Malignant is the positive class, so FPR and FNR are single numbers. 70% of the data is
  used for training and the other 30% is held out as "production" data for the drift monitor.
- **Model:** a sweep of 6 fixed RandomForest configs instead of a LogisticRegression with random hyperparameters
  (many of those combinations are invalid in current scikit-learn). Each run logs its parameters and metrics. The
  best run (200 trees, no depth limit) gets a validation F1 of about 0.97, and the drift monitor uses that saved model.
- **Drift detection:** the original didn't detect drift. It changed 5% of the rows in a new random dataset every
  minute and logged them as drift. Mine sends 20 batches of production rows through the model. Partway through, the
  size features (radius, perimeter and area) start reading a bit larger with each batch, to simulate a calibration
  problem, and a KS test on every feature compares each batch with the training data. The drift alert goes off a
  couple of batches before the model's F1 drops below 0.85, which is the point of watching for drift.
- **Dashboard:** the original has none, since Kibana starts empty. I built **ML Monitorings** in Kibana's Lens
  editor with seven panels: alert count, best validation F1, F1 per training run, drift share vs batch F1, an alert
  log, alerts by type, and container memory. It's exported to `kibana/ml_monitoring.ndjson`.

### Other changes

- The ML code moved into `ml/` with its own `Dockerfile`, and the Python packages are pinned in
  `ml/requirements.txt` (the original had no requirements file).
- 21 pytest tests in `ml/tests/`: unit tests for the logger, the training job and the drift monitor, and pipeline
  tests that check what actually ended up in Elasticsearch and Kibana. I split the drift monitor into small
  functions so each part can be tested. The tests run in a container, along with Logstash's own config check
  (step 6).
- The jobs now finish in a few minutes. The original training script ran for 20 minutes and the drift script for 10.
- Metricbeat only collects stack monitoring and Docker container metrics now (the default system module is off),
  and the Elastic version is set once, in `.env`.
- I removed `logstash_ingest_data/Air_Quality.csv`, which nothing used.

## How it works

```mermaid
flowchart LR
    subgraph J[ML jobs]
        TR[trainer] -- best model --> DM[drift-monitor]
    end
    subgraph S[Elastic Stack]
        FB[Filebeat] --> LS{Logstash}
        LS -- train_run --> T[(ml-training)]
        LS -- drift_batch --> D[(ml-drift)]
        LS -- other events --> A[(ml-app-logs)]
        LS -- alerts --> AL[(ml-alerts)]
        MB[Metricbeat] --> MI[("metricbeat-*")]
    end
    TR -- JSON logs --> FB
    DM -- JSON logs --> FB
    T & D & AL & MI --> K[Kibana dashboard]
    KS[kibana-setup] -- imports --> K
```

The services start in this order, each waiting for the healthchecks of the ones before it: Elasticsearch, then
Logstash and Kibana, then Filebeat, Metricbeat and kibana-setup, then the trainer. The drift monitor starts only
after training succeeds.

```
ml/                   the two ML jobs, their tests, Dockerfile and pinned packages
logstash/             the Logstash pipeline (parsing, alert rules, routing)
kibana/               the exported dashboard
docs/                 the dashboard screenshot
filebeat.yml          ships the jobs' logs to Logstash
metricbeat.yml        container metrics and stack monitoring
docker-compose.yml    all the services and their startup order
.env                  the Elastic Stack version
```

## What you need

| Tool | Version I used |
|---|---|
| Docker Desktop | Docker 29.8.2, Docker Compose v5.6.0 (any version with `docker compose` should work) |
| Git | any recent version |

- Install Docker Desktop (https://docs.docker.com/get-started/get-docker/) and start it. Give it at least 4 GB of
  memory under **Settings → Resources** (I used about 4.8 GB on an 8 GB MacBook Pro M2), and keep a few GB of disk
  free for the images.
- Install Git (https://git-scm.com/downloads).
- On Windows, run the commands in Git Bash or WSL.
- Step 4 uses `curl`, which already comes with macOS, Linux, Windows 10 and later, and Git Bash.

You don't need Python on your machine. Everything runs in containers: the Elastic Stack 7.16.2 (Elasticsearch,
Logstash, Kibana, Filebeat and Metricbeat, with the version set in `.env`) and the ML jobs on Python 3.12, with
numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0 and pytest 9.2.0 pinned in `ml/requirements.txt`.
Ports 9200 (Elasticsearch) and 5601 (Kibana) need to be free.

## Setup

```bash
git clone https://github.com/KD7789/mlops-lab6-kpd.git
cd mlops-lab6-kpd
docker compose up -d --build
```

The first `docker compose up` downloads the Elastic images (a few GB) and builds the ML image, which installs the
pinned Python packages, so it takes a few minutes. It starts the services in order and returns once training is
done and the drift monitor has started.

## Run it

The random seeds are fixed, so you should get the same results as me.

### Step 1: Watch the drift monitor

```bash
docker compose logs -f drift-monitor
```

It takes about 3–4 minutes. The first batches show no drifted features. From around batch 10, drifted features start
showing up and F1 drops as more of them drift. Press Ctrl+C after `Drift monitor finished`.

### Step 2: Check the training run

```bash
docker compose logs trainer
```

You should see six training runs with their validation F1 scores, and a line saying the best one was saved.

### Step 3: Check the alerts

```bash
docker compose logs logstash | grep ALERT
```

You should see 10 alerts: one for a weak training run, and the rest for the later drift batches, where most flag
both drift and a drop in performance. For example:

```
ALERT [data_drift] Batch 12: 7 of 30 features drifted
ALERT [data_drift,performance_drop] Batch 14: 9 of 30 features drifted,Batch 14: F1 0.7857 is below 0.85
```

### Step 4: Check what's stored in Elasticsearch

```bash
curl -s -X POST "localhost:9200/ml-*/_refresh" > /dev/null
curl -s "localhost:9200/_cat/indices/ml-*?v&s=index&h=index,docs.count"
```

You should see:

```
index       docs.count
ml-alerts           10
ml-app-logs          5
ml-drift            20
ml-training          6
```

Run the refresh line first: Elasticsearch 7 stops refreshing an index that nobody has searched for a while, so
without it the counts can look too low.

### Step 5: Open the dashboard

Go to http://localhost:5601/app/dashboards and click **ML Monitorings** (if Kibana shows a welcome screen, click
**Explore on my own**). It should look like the screenshot at the top: 10 alerts, a best validation F1 of about
0.97, drift share rising from around batch 10 while F1 falls, and the alert log listing each alert with
its reason.

### Step 6: Run the tests

```bash
docker compose build tests
docker compose run --rm tests
docker compose run --rm logstash-config-check
```

The first two commands build the test image and run 21 tests with pytest: 10 unit tests for the logger, the
training job and the drift monitor, and 11 pipeline tests that check what actually ended up in Elasticsearch and
Kibana (every run and batch stored once, numbers stored as numbers, the alert rules, and the imported dashboard). You
should see `21 passed`. If the stack isn't running or the drift monitor hasn't finished yet, the pipeline tests are
skipped and you'll see `10 passed, 11 skipped`.

The last command is Logstash's own syntax check of `logstash/logstash.conf`. Its output should end with
`Config Validation Result: OK. Exiting Logstash`.

### Step 7 (optional): Check the duplicate protection

Make Filebeat forget what it has already sent, so it ships every log line again:

```bash
docker compose rm -sf filebeat
docker volume rm mlops-lab6_filebeat_data
docker compose up -d filebeat
```

After about 30 seconds, `docker compose logs logstash | grep -c ALERT` shows more alerts than before, because
Logstash processed every line again. But the counts from step 4 don't change: the re-sent lines got the same IDs,
so they replaced the old documents instead of adding new ones.

## What a successful run looks like

- `docker compose ps -a`: elasticsearch, logstash and kibana are `Up (healthy)`, filebeat and metricbeat are `Up`,
  and kibana-setup, trainer and drift-monitor show `Exited (0)`, because they run once and stop.
- 10 alerts, and the document counts from step 4.
- `21 passed` from the tests, and `Config Validation Result: OK` from the Logstash check.
- The dashboard looks like the screenshot at the top.

Two things look odd but are normal: index health shows as `yellow`, because each index asks for a replica copy and
a single node has nowhere to put it, and **Container memory** only shows a few points at the right edge after a
fresh start, because the dashboard covers 7 days and the stack has only been up for a few minutes.

## Settings

The run counts and timings are environment variables on `trainer` and `drift-monitor` in `docker-compose.yml`
(`TRAIN_RUNS`, `TRAIN_INTERVAL_SECONDS`, `DRIFT_BATCHES`, `DRIFT_INTERVAL_SECONDS` and `DRIFT_START_BATCH`). The
alert thresholds are in `logstash/logstash.conf`.

## Stopping and starting over

`docker compose down` stops everything, and `docker compose up -d` starts it again with the data kept (the ML jobs
run again and add a second set of events). To start from scratch:

```bash
docker compose down -v
rm -rf logs models
docker compose up -d --build
```

This deletes all the Elasticsearch data, and the dashboard is imported again when the stack starts. On Linux or
WSL, the containers create `logs/` and `models/` as root, so you may need `sudo rm -rf logs models`.

## Troubleshooting

- **Elasticsearch exits with code 137, or containers keep restarting:** give Docker more memory (at least 4 GB).
- **Port 9200 or 5601 is in use:** stop whatever is using it, or change the port in `docker-compose.yml`.
- **The dashboard is empty:** it shows the last 7 days. Widen the time range in the top right, or start over.
- **The document counts look too low:** run the refresh line from step 4 first.

## Data source and license

Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B (CC BY 4.0)
