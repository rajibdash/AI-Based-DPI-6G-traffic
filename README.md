<h1 align="center">AI based Deep Packet Inspection 6G-DPI</h1>

<p align="center">
  <a href="https://github.com/rajibdash/AI-Based-DPI-6G-traffic/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/rajibdash/AI-Based-DPI-6G-traffic/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/rajibdash/AI-Based-DPI-6G-traffic/pkgs/container/dpi6g"><img alt="Docker image" src="https://img.shields.io/badge/Docker-ghcr.io-2496ED?logo=docker&amp;logoColor=white"></a>
  <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&amp;logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?logo=pytorch&amp;logoColor=white"></a>
  <a href="https://scikit-learn.org/"><img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.4+-F7931E?logo=scikitlearn&amp;logoColor=white"></a>
  <a href="https://numpy.org/"><img alt="NumPy" src="https://img.shields.io/badge/NumPy-1.26+-013243?logo=numpy&amp;logoColor=white"></a>
  <a href="https://matplotlib.org/"><img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-3.8+-11557C"></a>
  <a href="https://scapy.net/"><img alt="Scapy" src="https://img.shields.io/badge/Scapy-2.5+-2C5BB4"></a>
  <a href="https://opennetworking.org/onos/"><img alt="ONOS" src="https://img.shields.io/badge/SDN-ONOS-5A2D81"></a>
  <a href="https://mininet.org/"><img alt="Mininet" src="https://img.shields.io/badge/Emulation-Mininet-4B8BBE"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-green"></a>
</p>

AI-powered deep packet inspection (DPI) for secure and efficient traffic analysis in 6G programmable networks, using machine
learning (ML) and deep learning (DL). It flags suspicious traffic such as unauthorized AI agents, or IIoT devices on cellular
links whose transaction timing or protocol behaviour is irregular.

<mark>
Taming new age of cryptography with DPI and AI/ML-based encrypted traffic intelligence.
TLS 1.3, ESNI, ECH and QUIC.
</mark>

> **Status:** A research prototype. All results below were measured on **synthetic traffic**, not on a 6G network traffic data.

## 1. Overview

Here, the `dpi6g` is a Python package and command line tool that classifies network flows as benign or malicious **without reading
payloads**. It uses in this repo packet sizes, timing, direction, TCP flags and ports, so it also works on TLS 1.3 and QUIC traffic.

### 1.1 What the idea is in plain texts?

Most network users traffic is now encrypted, so a security tool can no longer look inside a packet to see what it carries. But the
encryption does not hide *behaviour*: how large the packets are in size, how often they are sent, and who does most of the talking.

It is like watching _sealed envelopes_ at a post office. You cannot read inside the letters, but a sender who posts one thin envelope
every morning looks very different from one who suddenly posts three hundred at midnight. The `dpi6g` learns what normal and what
malicious patterns look like, and flags the flows that match the malicious ones.

A **flow** is one conversation between two endpoints : all packets, in both directions, that share the same addresses, ports
and protocol. Every decision in this project is made or staged per traffic flow, not per packet.

### 1.2 What happens when you run it?

1. **Train.** `dpi6g train` generates labelled example traffic, teaches a neural network to tell the classes apart, and saves
   the result as a model file.
2. **Inspect.** `dpi6g inspect` loads that model, reads flows from a capture file (or generates demo flows), and gives each
   flow a score from 0 (looks benign) to 1 (looks malicious).
3. **Act.** Each score becomes an action: allow, rate-limit or drop. Alerts are printed with the reasons behind them, and can
   be sent to an SDN controller as blocking rules.

Separately, `dpi6g benchmark` trains ten different detectors on the same traffic and compares them. That produces the
results in [section 7](#7-simulation-results).

### 1.3 Features at a glance

| Capability | What is included |
|---|---|
| Traffic input | Capture files (pcap), synthetic traffic generator |
| Features | Packet sequences and 25 flow statistics; selection with PCA, RFE or information gain |
| Supervised models | DNN, CNN, LSTM, CNN-LSTM, Transformer |
| Unsupervised models | Autoencoder, GAN |
| Adaptive policy | Reinforcement learning (RL) that chooses allow, rate-limit or drop |
| Baselines | Signature rules, random forest |
| Privacy | No payloads or IP addresses in the features; simulated federated learning |
| Explainability | Feature importance, and the main reasons for each alert |
| Enforcement | ONOS flow rules (dry run by default), scaling logic for virtual network functions (VNFs) |

### 1.4 Traffic classes

The models learn ten kinds of traffic. These are the patterns the synthetic generator gives them:

| Class | Type | What it represents | Typical pattern |
|---|---|---|---|
| `web` | Benign | Browsing | Small requests, large replies, in bursts |
| `video` | Benign | Streaming | Mostly large incoming packets |
| `voip` | Benign | Voice calls | Small packets at a steady rate, both ways |
| `iiot_telemetry` | Benign | Industrial sensor reports | Small packets on a very regular schedule |
| `ddos` | Malicious | Flooding a server | Very fast small packets, almost all one way |
| `port_scan` | Malicious | Looking for open services | One to four tiny packets, often to admin ports |
| `c2_beacon` | Malicious | Malware contacting its operator | Slow, regular check-ins over HTTPS ports |
| `exfiltration` | Malicious | Stealing data | Large packets, mostly outgoing |
| `ai_agent` | Malicious | Unauthorized AI agent calling an API | Machine-paced exchanges of medium-sized packets |
| `iiot_anomaly` | Malicious | Compromised industrial device | Correct ports, but irregular timing and sizes |

## 2. Why need AI-Based DPI for 6G?

6G networks are expected around 2030, with more programmable features built on Software-Defined Networking (SDN), Network
Function Virtualization (NFV) and AI-native RAN. The same flexibility widens the attack surface, and attackers already use
AI to launch automated, polymorphic and zero-day attacks.

Conventional DPI matches packet headers and payloads against static rules. That approach struggles in 6G for three reasons:

1. **Cost:** excessive computation at Tbps line rates.
2. **Slow updates:** rules are maintained by hand while the topology keeps changing.
3. **Encryption:** end-to-end encrypted payloads (for example TLS 1.3) cannot be inspected without compromising privacy.

Next-generation DPI addresses this with **Encrypted Traffic Intelligence (ETI)**: ML and DL models, combined with behavioural
and statistical analysis, recover visibility from traffic patterns instead of payloads. This project explores that approach.

## 3. Architecture

### 3.1 Where it fits in the network?

```mermaid
flowchart TB
    subgraph Devices
        UE[Phones and vehicles]
        IOT[IIoT devices]
        AG[AI agents]
    end
    subgraph Edge
        SW[SDN switches]
        DPI[dpi6g inspection]
    end
    subgraph Control
        ONOS[ONOS controller]
    end
    UE --> SW
    IOT --> SW
    AG --> SW
    SW -->|captured traffic| DPI
    DPI -->|flow rules| ONOS
    ONOS -->|OpenFlow| SW
    SW --> CORE[Core and cloud services]
```

Devices send traffic through programmable (SDN) switches at the network edge. A copy of that traffic goes to `dpi6g`, which
decides whether each flow looks malicious. If it does, `dpi6g` asks the ONOS controller for a rule, and the controller installs
it on the switch, which then slows down or blocks that flow. Normal traffic continues to the core network untouched.

This is the intended deployment. Today `dpi6g` reads capture files; live capture is not implemented.

### 3.2 Inspection pipeline

```mermaid
flowchart LR
    P[pcap file] --> FT[Flow table]
    FT --> X[Feature extraction]
    G[Synthetic generator] --> X
    X --> M[Trained classifier]
    M --> E{Malicious score}
    E -->|below threshold| A[Allow]
    E -->|above threshold| R[Rate-limit]
    E -->|0.95 or higher| D[Drop]
    R --> W[Alert with reasons]
    D --> W
    R --> O[ONOS flow rule]
    D --> O
```

| Step | What happens? | Code |
|---|---|---|
| 1. Group packets | Packets are collected into flows. A flow is ready after 32 packets, when the connection closes, or after 15 idle seconds. | [flow.py](src/dpi6g/data/flow.py) |
| 2. Extract features | Each flow becomes numbers: a packet-by-packet sequence, and 25 summary statistics such as average size and timing regularity. | [extraction.py](src/dpi6g/features/extraction.py) |
| 3. Score | The model gives a probability for each of the ten classes. The malicious score is the sum over the six malicious ones. | [trainer.py](src/dpi6g/training/trainer.py) |
| 4. Decide | Below the threshold: allow. Above it: rate-limit. At 0.95 or higher: drop. | [engine.py](src/dpi6g/engine.py) |
| 5. Explain | For each alert, the three flow statistics that pushed the score up the most are listed. | [explain.py](src/dpi6g/explain.py) |
| 6. Enforce | The action becomes a flow rule that matches only this flow and expires after 60 seconds. | [controller.py](src/dpi6g/sdn/controller.py) |

The threshold is not fixed in the code. Training picks it so that about 2% of benign validation flows raise a false alarm.

`inspect` uses one of the five supervised models. The unsupervised models, RL policy and baselines are compared in the
benchmark only.

### 3.3 Worked example: a normal and a compromised sensor

These two flows come from `dpi6g inspect --demo 200` with a Transformer trained on the default configuration; exact scores can
differ slightly between machines. Both use the same industrial port (5684), so a port-based rule cannot
tell them apart. Their behaviour can:

| | Normal sensor | Compromised sensor |
|---|---|---|
| Packets in the flow | 22 | 25 |
| Average packet size | 98 bytes | 209 bytes |
| Variation in packet size (standard deviation) | 32 bytes | 113 bytes |
| Timing regularity (1 = perfectly steady) | 0.89 | 0.43 |
| Share of packets sent by the device | 55% | 76% |
| **Malicious score** | **0.005** | **0.965** |
| **Predicted class** | `iiot_telemetry` | `iiot_anomaly` |
| **Action** | Allow | Drop |

The normal sensor reports on a steady schedule with small packets. The compromised one sends larger packets at irregular
moments. The model names irregular timing (`cadence_regularity`) as the strongest reason for its alert.

### 3.4 The models

Different models look at a flow in different ways, which is why the project compares several:

| Model | How it looks at a flow? | Learns from |
|---|---|---|
| DNN | Summary statistics only | Labelled benign and malicious flows |
| CNN | Short patterns across neighbouring packets, plus statistics | Labelled flows |
| LSTM | The order and timing of packets, plus statistics | Labelled flows |
| CNN-LSTM | Short patterns first, then their order, plus statistics | Labelled flows |
| Transformer | How every packet relates to every other packet, plus statistics | Labelled flows |
| Autoencoder | Learns to reproduce normal flows; flows it reproduces badly are suspicious | Benign flows only |
| GAN | Like the autoencoder, with a second network that judges the reproductions | Benign flows only |
| RL policy | Learns by trial and reward which action to take | Rewards for good and bad decisions |
| Random forest | Many decision trees voting on the statistics | Labelled flows |
| Signature rules | Three hand-written rules for floods, scans and large uploads | Nothing; the rules are fixed |

The **Federated learning** is also simulated: five separate networks each train on their own traffic and share only model weights,
never the traffic itself.

### 3.5 A Development workflow

```mermaid
flowchart LR
    S1[Generate traffic] --> S2[Extract features]
    S2 --> S3[Train models]
    S3 --> S4[Set threshold on validation data]
    S4 --> S5[Benchmark on test data]
    S5 --> S6[Plot results]
```

The test data is kept aside until the benchmark, so the reported results come from flows the models have never seen.

## 4. Technology Stack

| Area | Tools |
|---|---|
| Language | Python 3.10+ |
| Deep learning | PyTorch |
| Classical ML | scikit-learn, NumPy |
| Packet capture files | Scapy (optional) |
| Plotting | Matplotlib |
| SDN and emulation | ONOS REST API, OpenFlow, Mininet |
| Packaging and CI | setuptools, Docker, pytest, GitHub Actions |

## 5. Repository Structure

```text
AI-Based-DPI-6G-traffic/
├── .github/workflows/ci.yml      # tests, package build, Docker image
├── configs/
│   ├── default.yaml              # settings behind the results below
│   └── quick.yaml                # fast smoke test
├── deploy/
│   ├── Dockerfile
│   └── mininet_topology.py       # edge-core-cloud network with a remote ONOS
├── docs/figures/
│   ├── measured/                 # charts of the benchmark below
│   ├── paper/, reported/         # third-party reference figures
│   └── ATTRIBUTION.md            # sources and licences of the figures
├── results/benchmark.json        # benchmark data
├── src/dpi6g/
│   ├── data/                     # flow table, pcap reader, synthetic traffic
│   ├── features/                 # feature extraction and selection
│   ├── models/                   # networks, anomaly detectors, RL policy, baselines
│   ├── training/                 # trainer, checkpoints, federated averaging
│   ├── evaluation/               # metrics and benchmark
│   ├── sdn/                      # ONOS rules, VNF scaling
│   ├── viz/                      # plotting code
│   ├── engine.py                 # flows in, verdicts and actions out
│   ├── explain.py                # feature importance and alert reasons
│   ├── config.py                 # configuration loading
│   └── cli.py                    # dpi6g command
├── tests/                        # data, model and system tests
├── LICENSE
├── pyproject.toml                # package metadata and dependencies
└── requirements.txt
```

## 6. Getting Started

### 6.1 Install from source

```bash
git clone https://github.com/rajibdash/AI-Based-DPI-6G-traffic.git
cd AI-Based-DPI-6G-traffic
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

### 6.2 Run with Docker

The published [image](https://github.com/rajibdash/AI-Based-DPI-6G-traffic/pkgs/container/dpi6g) is CPU only. Models are kept
in the `dpi-data` volume.

```bash
docker pull ghcr.io/rajibdash/dpi6g:latest
docker run --rm -v dpi-data:/data ghcr.io/rajibdash/dpi6g train
docker run --rm -v dpi-data:/data ghcr.io/rajibdash/dpi6g inspect --demo 200
```

### 6.3 Commands

| Command | What it does |
|---|---|
| `dpi6g train --config configs/default.yaml` | Trains a Transformer and saves `artifacts/model.pt`; choose another network with `--model` |
| `dpi6g inspect --demo 200` | Classifies 200 synthetic flows |
| `dpi6g inspect --pcap capture.pcap` | Classifies the flows in a capture file |
| `dpi6g benchmark --config configs/default.yaml --seeds 3` | Trains and compares every model |
| `dpi6g plot` | Redraws the charts |

Train a model before running `inspect`. It prints one JSON line per alert. This is the compromised sensor from
[section 3.3](#33-worked-example-a-normal-and-a-compromised-sensor), with numbers shortened:

```json
{"src": "10.35.108.243", "dst": "203.0.113.82", "sport": 62280, "dport": 5684, "proto": 6,
 "predicted": "iiot_anomaly", "score": 0.965, "action": "drop",
 "reasons": [["cadence_regularity", 1.314], ["log_packet_rate", 1.094], ["iat_cv", 0.997]]}
```

| Field | Meaning |
|---|---|
| `src`, `dst`, `sport`, `dport` | Who is talking to whom: addresses and ports |
| `proto` | 6 for TCP, 17 for UDP |
| `predicted` | The most likely traffic class |
| `score` | How malicious the flow looks, from 0 to 1 |
| `action` | `rate_limit` or `drop`; with `--all`, allowed flows are printed too |
| `reasons` | The statistics that raised the score most, with their weight |

> A model trained on synthetic flows will not be reliable on real captures. Retrain it on labelled traffic from your own
> network first; this needs your own data loading code.

### 6.4 Enforce through SDN

Rules are built but not sent unless you pass a controller address. Each rule expires after 60 seconds.

```bash
export ONOS_USER=... ONOS_PASSWORD=...
dpi6g inspect --pcap capture.pcap --onos-url https://onos.example:8443 --protect 10.0.0.0/24
```

- `--protect` lists networks that must never be blocked.
- Rate-limit rules use meter 1, which must already exist on the switch.

## 7. Simulation Results

**Setup:** 12,000 synthetic flows per run, split 60/20/20 into training, validation and test data, averaged over 3 seeds. About
12% of flows imitate the opposite type to make the task harder. Alert thresholds target a 2% false positive rate (FPR) on
validation data.

**How to read the numbers:**

| Metric | Meaning | Better |
|---|---|---|
| Accuracy | Share of all flows judged correctly | Higher |
| FPR (false positive rate) | Share of normal flows wrongly flagged: false alarms | Lower |
| FNR (false negative rate) | Share of attacks missed | Lower |
| ROC AUC | How well the scores separate attacks from normal traffic, at any threshold; 0.5 is guessing, 1.0 is perfect | Higher |
| Latency | Time to score one flow | Lower |
| Throughput | Flows scored per second in large batches | Higher |

### 7.1 Model comparison

| Model | Accuracy (%) | FPR (%) | FNR (%) | ROC AUC | Latency (ms/flow) | Throughput (flows/s) |
|---|---|---|---|---|---|---|
| Signature rules (baseline) | 76.5 ± 1.0 | 0.4 | 57.1 | 0.712 | 0.02 | 22,000,000 |
| Random forest (baseline) | 96.9 ± 0.4 | 2.0 | 4.8 | 0.995 | 4.18 | 64,000 |
| Autoencoder | 81.8 ± 1.2 | 2.1 | 41.5 | 0.962 | 0.10 | 2,600,000 |
| GAN | 81.1 ± 1.4 | 2.1 | 43.5 | 0.959 | 0.18 | 1,500,000 |
| RL policy | 95.7 ± 0.5 | 1.9 | 7.7 | 0.989 | 0.10 | 1,800,000 |
| DNN | 95.4 ± 0.6 | 1.9 | 8.4 | 0.992 | 0.16 | 1,200,000 |
| CNN | 95.1 ± 0.8 | 2.0 | 9.1 | 0.992 | 0.32 | 50,000 |
| LSTM | 95.6 ± 0.4 | 2.0 | 7.9 | 0.991 | 0.52 | 19,000 |
| CNN-LSTM | 95.6 ± 0.3 | 1.9 | 8.0 | 0.992 | 0.60 | 15,000 |
| Transformer | 95.5 ± 0.6 | 2.0 | 8.2 | 0.992 | 0.74 | 5,200 |

Latency is for one flow at a time and throughput for batches of 512, both for model scoring on one CPU thread. Feature
extraction adds about 0.28 ms per flow.

### 7.2 Detection quality

![Accuracy, false positive rate and false negative rate per model](docs/figures/measured/detection.png)

All models except the fixed signature rules are tuned for a similar false alarm rate (middle), so the main difference is how
many attacks they miss (right). The signature rules raise few false alarms but miss more than half of the attacks. The thin lines show variation between runs.

![ROC curves of four models](docs/figures/measured/roc.png)

Each curve shows the trade-off between catching attacks and raising false alarms. The closer it gets to the top-left corner,
the better. The random forest and the Transformer are nearly equal; the fixed rules cannot be tuned at all.

![Share of each attack class detected by each model](docs/figures/measured/recall_by_attack.png)

Darker means more of that attack was caught. Port scans are easy for every model. The signature rules catch nothing of
`c2_beacon`, `ai_agent` or `iiot_anomaly`, because no rule describes them.

![Transformer confusion matrix](docs/figures/measured/confusion.png)

Rows are the true class and columns are what the Transformer predicted, so the diagonal shows correct answers. The most common
mistake is taking `ddos` for `video` (6%): both send fast bursts of packets.

### 7.3 Speed

![Latency and throughput per model](docs/figures/measured/speed.png)

The random forest is the slowest for a single flow, but handles batches well. The Transformer has the lowest throughput. The
right-hand chart uses a logarithmic scale, so each step is ten times faster.

### 7.4 Unseen attacks

![Detection of an attack class that was held out of training](docs/figures/measured/zero_day.png)

This test removes `c2_beacon` from the training data, then checks who still catches it. Models that learn from labelled attacks
almost never do. Models that only learn what *normal* looks like do, because the beacon does not look normal.

### 7.5 Federated learning

![Federated training approaches centralised training over 8 rounds](docs/figures/measured/federated.png)

The line shows how the shared model improves each time the five networks exchange weights. It ends just below the dashed line,
which is a model trained with all traffic in one place. Privacy costs little accuracy here.

### 7.6 Explainability

![Flow features the Transformer relies on most](docs/figures/measured/importance.png)

Each bar shows how much worse the Transformer gets when one statistic is scrambled. Whether the flow uses an industrial port,
and how regular its timing is, matter most.

## 8. Evaluation

### 8.1 Key findings

- **The random forest beat the deep learning models.** It had the best accuracy (96.9%) and missed the fewest attacks (4.8%).
  The five neural classifiers were within 0.5 points of each other, no more than the variation between seeds.
- **Supervised models miss attacks they were not trained on.** With `c2_beacon` left out of training, the Transformer and the
  random forest caught under 1% of it. The autoencoder, trained only on benign traffic, caught 85%.
- **Anomaly detectors are weak on their own.** At about the same false positive rate, they miss over 40% of all attacks.
- **Federated training came close to centralised training:** ROC AUC 0.988 against 0.992, after 8 rounds with 5 clients.
- **The Transformer is the slowest neural network,** at 0.74 ms per flow, with no accuracy advantage in this test.

### 8.2 Limitations and next steps

- Evaluate on real, labelled traffic datasets.
- Combine supervised and anomaly detection in the inspection engine.
- Add live capture, and test at line rate with GPU or FPGA acceleration.
- Test robustness against adversarial evasion.
- Test against a live ONOS controller; the rules have only been checked against a local stub.

## 9. Continuous Integration

The [CI workflow](.github/workflows/ci.yml) runs on every push to `main`, on pull requests, and daily at 02:30 UTC:

1. **Test:** runs the test suite on Python 3.10 and 3.12.
2. **Build:** builds the package, installs it, and runs a small benchmark.
3. **Docker:** builds the image and tests it end to end. Pushes to `main` also publish it to `ghcr.io`.

## 10. Glossary

| Term | Meaning |
|---|---|
| DPI | Deep packet inspection: examining traffic in more detail than addresses and ports |
| Flow | All packets of one conversation between two endpoints |
| Payload | The content a packet carries, normally encrypted |
| pcap | File format for recorded network traffic |
| SDN | Software-Defined Networking: switches are controlled by central software |
| ONOS | An open-source SDN controller |
| OpenFlow | The protocol a controller uses to install rules on switches |
| NFV / VNF | Running network functions, such as DPI, as software instead of dedicated hardware |
| IIoT | Industrial Internet of Things: connected sensors and machines |
| C2 beacon | Regular contact between malware and its command-and-control server |
| Zero-day | An attack that has not been seen before |
| Dry run | Showing what would be done without doing it |

## 11. Disclaimer

This is research purpose code, not claiming as a security product, and it's results do not predict performance on a real network.
Inspecting network traffic can be restricted by law, even when only metadata is used: run it only on networks you own or are only
authorised to monitor. Start in dry-run mode, because a false positive with enforcement enabled interrupts legitimate traffic.

## 12. License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Rajib Kumar Dash.

Third-party figures in `docs/figures` have their own licence; see [ATTRIBUTION.md](docs/figures/ATTRIBUTION.md).
