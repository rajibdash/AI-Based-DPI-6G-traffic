<h1 align="center">AI based Deep Packet Inspection 6G-DPI</h1>

**Quick links**

| | |
|---|---|
| **Read** | [Overview](#1-overview) · [Technology stack](#2-technology-stack--tooling) · [Security challenges](#3-security-challenges-and-need-for-ai-based-dpi) · [Architecture](#3-architecture-and-layout) · [Repository layout](#4-source-code-repository) · [Results and plots](#5-simulation-result-and-plottings) · [Evaluations](#6-evaluations) · [Disclaimer](#7-disclaimer) · [License](#8-license-and-copyright) |
| **Get started** | [Install](#41-install) · [Use](#42-use) · [Enforce through SDN](#43-enforce-through-sdn) · [Default config](configs/default.yaml) · [Quick config](configs/quick.yaml) · [Requirements](requirements.txt) · [pyproject.toml](pyproject.toml) |
| **Source code** | [Package](src/dpi6g) · [Data](src/dpi6g/data) · [Features](src/dpi6g/features) · [Models](src/dpi6g/models) · [Training](src/dpi6g/training) · [SDN](src/dpi6g/sdn) · [Evaluation](src/dpi6g/evaluation) · [Plotting](src/dpi6g/viz) · [Engine](src/dpi6g/engine.py) · [Explainability](src/dpi6g/explain.py) · [Command line](src/dpi6g/cli.py) |
| **Results** | [Measured results](#51-measured-by-this-repository) · [Paper-reported results](#52-reported-by-the-paper) · [Benchmark data](results/benchmark.json) · [Measured charts](docs/figures/measured) · [Redrawn paper charts](docs/figures/reported) · [Original paper figures](docs/figures/paper) |
| **Tests, CI and deployment** | [Tests](tests) · [CI workflow](.github/workflows/ci.yml) · [CI runs](https://github.com/rajibdash/AI-Based-DPI-6G-traffic/actions/workflows/ci.yml) · [Dockerfile](deploy/Dockerfile) · [Mininet topology](deploy/mininet_topology.py) |
| **Project** | [GitHub repository](https://github.com/rajibdash/AI-Based-DPI-6G-traffic) · [Issues](https://github.com/rajibdash/AI-Based-DPI-6G-traffic/issues) · [Source paper](https://doi.org/10.30574/wjarr.2024.22.1.1030) · [MIT License](LICENSE) |

AI-Powered Deep Packet Inspection for secure and efficient network traffic analysis using ML and DL in 6G programmable networks. 
Also, detects suspicious packets in real time e.g., unauthorized AI-Agent traffic, IIoT devices operating over cellular links by 
detecting irregular transactional cadence and protocol anomalies etc.

> Built with Python, ML & DL.

> <mark>Coming soon...</mark>

## 1. Overview

`dpi6g` is a Python package that classifies network flows as benign or malicious **without reading payloads**. It uses
packet sizes, timing, direction, TCP flags and ports, so it also works on TLS 1.3 and QUIC traffic. Alerts come with the
features that caused them, and can be turned into rate-limit or drop rules for an SDN controller.

The design follows the framework in S. K. Nadendla, *AI-powered deep packet inspection for secure and efficient traffic
analysis in 6G programmable networks*, WJARR 22(01), 2024 ([doi:10.30574/wjarr.2024.22.1.1030](https://doi.org/10.30574/wjarr.2024.22.1.1030)),
called "the paper" below.

| Stage in the paper | What this repository provides |
|---|---|
| Data collection and preprocessing | Synthetic traffic generator, pcap reader, bounded flow table |
| Feature extraction and selection | Packet-level sequences, 25 flow-level features; PCA, RFE, information gain |
| AI models | DNN, CNN, LSTM, CNN-LSTM, Transformer, autoencoder, GAN, reinforcement learning |
| Privacy | No payloads or IP addresses in the features; simulated federated learning |
| Explainability | Permutation importance, integrated gradients per alert |
| SDN/NFV integration | ONOS flow rules (dry run by default), VNF scaling decision |
| Evaluation | Accuracy, FPR, FNR, latency, throughput, unseen-attack test |

> **Status:** research prototype. All results measured here come from **synthetic traffic**, not from a 6G network.

![DPI firewall filtering theft, malware, spam and noncompliance before the target system](docs/figures/paper/fig01_dpi_firewall.png)

*Paper Figure 1: Deep Packet Inspection firewall in network security.*

## 2. Technology Stack & Tooling

| Area | Tools |
|---|---|
| Language | Python 3.10+ |
| Deep learning | PyTorch |
| Classical ML and feature selection | scikit-learn, NumPy |
| Packet capture files | Scapy (optional) |
| Plotting | Matplotlib |
| SDN / emulation | ONOS REST API with OpenFlow rules, Mininet topology |
| Packaging and CI | setuptools, Docker, pytest, GitHub Actions |

CI ([ci.yml](.github/workflows/ci.yml)) runs on every push to `main`, on pull requests, and **every day at 02:30 UTC**. It
runs the tests on Python 3.10 and 3.12, builds the wheel, installs it, and runs a small benchmark with it.

## 3. Security challenges and need for AI-Based DPI

By 2030, 6G networks offer more “programmable” RAN features, made possible by technologies such as the Software-Defined Networking (SDN),
Network Function Virtualization (NFV) and AI-Native RAN the risks they present are also becoming more sophisticated. Today, traditional 
security shield approaches do not work as well in the face of 6G complexity, speed and dynamism. Cyber attackers are now using AI/agents 
as a weapon to carry out advanced attacks in different layers and domains, so network security solutions must be equally intelligent, scalable
and flexible. 

Current DPI feature, by analyzing packet headers and payloads deeply, plays an important role in encrypted traffic inspection, detection 
and enforcement of static security rules and optimizing network performance. 

But the adversaries increasingly weaponize AI to launch automated, polymorphic and zero-day attacks. Conventional DPI approach inspects 
packet headers and payloads using baseline static security rules, which fails in 6G and raises huge concern due to increase in n/w traffic: 
* (1) Excessive computational overhead at Tbps line rates, 
* (2) Slow manual rule updates in dynamic topologies, and 
* (3) Inability to inspect E2E encrypted payloads (e.g., TLS 1.3) under high load without compromising user privacy.

DPI with AI overcomes these limitations, using machine learning, deep learning methodologies and other techniques to improve accuracy, visibility, 
cut costs and increase adaptability.

Here, the **next gen DPI engines** would leverage ML (machine learning) and DL (deep learning) methodologies thus enabling visibility and 
accurate analysis of encrypted traffic i.e., deliver fine-grained traffic analysis not only into encrypted traffic but also into anonymized 
and obfuscated traffic. Next gen DPI featuring with **ETI (Encrypted Traffic Intelligence)** enables us to mitigate _the loss of traffic 
visibility_ that is common with traditional DPI methodologies.

So, a deep level understanding is required _how ML and DL techniques combined with the behavioral and statistical/heuristic analysis is needed 
with next gen DPI engines._ 

## 3. Architecture and Layout

### 3.1 6G network context

The paper places AI functions in four layers, from sensing at the devices up to smart applications, with SDN and edge
cloud providing control.

![SDN and edge cloud on top, data centre and edge servers in the middle, devices below](docs/figures/paper/fig02_sdn_edge_cloud_architecture.png)

*Paper Figure 2: AI-driven 6G network architecture with SDN and edge cloud.*

![Four layers: intelligent sensing, data mining and analytics, intelligent control, smart applications](docs/figures/paper/fig03_ai_enabled_6g_architecture.png)

*Paper Figure 3: AI-enabled 6G network architecture for intelligent control, data analytics and smart applications.*

### 3.2 Package architecture

```mermaid
flowchart LR
    subgraph Input
        P[pcap file] --> FT[Flow table]
        G[Synthetic generator]
    end
    FT --> X[Feature extraction<br/>packet sequence + 25 flow features]
    G --> X
    X --> M[Trained classifier]
    M --> E{Score vs threshold}
    E -->|low| A[Allow]
    E -->|high| R[Rate-limit]
    E -->|very high| D[Drop]
    E -->|alerts| W[Reasons<br/>integrated gradients]
    R --> O[ONOS controller<br/>expiring OpenFlow rules]
    D --> O
```

### 3.3 Methodology

![Flow from data collection through feature extraction, model training, SDN/NFV integration, testbed deployment, evaluation and a feedback loop](docs/figures/paper/fig04_methodology_flow.png)

*Paper Figure 4: Methodology flow diagram.* The 6G testbed deployment and the automatic feedback loop are not implemented here.

### 3.4 Deployment options

*Paper Table 3: Comparison of DPI deployment approaches.*

| Deployment approach | Scalability | Latency | Resource utilization | Threat detection efficiency |
|---|---|---|---|---|
| Traditional hardware-based DPI | Low | High | High | Limited |
| Virtualized DPI (NFV) | Moderate | Moderate | Optimized | Improved |
| Cloud-based DPI | High | Moderate | Distributed | High |
| Edge AI-powered DPI | Very high | Low | Efficient | Very high |

## 4. Source Code Repository

```text
AI-Based-DPI-6G-traffic/
├── .github/workflows/ci.yml      # tests and build: every push, every day
├── configs/
│   ├── default.yaml              # settings behind the results below
│   └── quick.yaml                # fast smoke test
├── deploy/
│   ├── Dockerfile
│   └── mininet_topology.py       # edge-core-cloud network with a remote ONOS
├── docs/figures/
│   ├── paper/                    # Figures 1-13 from the paper
│   ├── reported/                 # the paper's numbers, redrawn
│   └── measured/                 # charts of our own benchmark
├── results/benchmark.json        # measured results
├── src/dpi6g/
│   ├── data/                     # flow table, pcap reader, synthetic traffic
│   ├── features/                 # extraction and selection
│   ├── models/                   # networks, anomaly detectors, RL policy, baselines
│   ├── training/                 # trainer, checkpoints, federated averaging
│   ├── sdn/                      # ONOS rules, VNF scaling
│   ├── evaluation/               # metrics and benchmark
│   ├── viz/                      # plotting code
│   ├── engine.py                 # flows in, verdicts and actions out
│   ├── explain.py                # feature importance and per-alert reasons
│   ├── config.py
│   └── cli.py
├── tests/
├── pyproject.toml
└── requirements.txt
```

### 4.1 Install

```bash
git clone https://github.com/rajibdash/AI-Based-DPI-6G-traffic.git
cd AI-Based-DPI-6G-traffic
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

### 4.2 Use

```bash
dpi6g train --config configs/default.yaml                    # saves artifacts/model.pt
dpi6g inspect --demo 200                                     # classify synthetic flows
dpi6g inspect --pcap capture.pcap                            # classify a capture file
dpi6g benchmark --config configs/default.yaml --seeds 3      # compare all models
dpi6g plot                                                   # redraw every chart
```

`inspect` prints one JSON line per alert (numbers shortened here):

```json
{"src": "10.35.108.243", "dst": "203.0.113.82", "sport": 62280, "dport": 5684, "proto": 6,
 "predicted": "iiot_anomaly", "score": 0.965, "action": "drop",
 "reasons": [["cadence_regularity", 1.314], ["log_packet_rate", 1.094], ["iat_cv", 0.997]]}
```

A model trained on synthetic flows will not be reliable on a real capture. Retrain on labelled traffic from your own network first.

### 4.3 Enforce through SDN

Rules are only built, not sent, unless you pass a controller address. They expire after 60 seconds.

```bash
export ONOS_USER=... ONOS_PASSWORD=...
dpi6g inspect --pcap capture.pcap --onos-url https://onos.example:8443 --protect 10.0.0.0/24
```

`--protect` lists networks that must never be blocked. Rate-limit rules use meter 1, which must already exist on the switch.

## 5. Simulation Result and Plottings

Two sets of numbers appear below. **5.1 is what this code measured. 5.2 is what the paper reports.** They use different data
and definitions, so they should not be compared with each other.

### 5.1 Measured by this repository

Synthetic traffic: 12,000 flows per run, 60/20/20 split, 4 benign and 6 attack classes, mean of 3 seeds. About 12% of flows
imitate the other side. Alert thresholds are set on validation data for a 2% false positive rate.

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

Latency and throughput cover model scoring on one CPU thread; feature extraction adds about 0.28 ms per flow.

![Accuracy, false positive rate and false negative rate per model](docs/figures/measured/detection.png)

![ROC curves](docs/figures/measured/roc.png)

![Share of each attack class detected by each model](docs/figures/measured/recall_by_attack.png)

![Transformer confusion matrix](docs/figures/measured/confusion.png)

![Latency and throughput per model](docs/figures/measured/speed.png)

![Detection of an attack class that was held out of training](docs/figures/measured/zero_day.png)

![Federated training approaches centralised training over 8 rounds](docs/figures/measured/federated.png)

![Flow features the Transformer relies on most](docs/figures/measured/importance.png)

### 5.2 Reported by the paper

*Paper Table 1: Performance comparison of AI models for DPI.*

| AI model | Detection accuracy (%) | False positive rate (%) | Processing latency (ms) | Scalability in high traffic (%) |
|---|---|---|---|---|
| CNN | 92.5 | 4.5 | 5.2 | 91.2 |
| LSTM | 94.1 | 3.8 | 4.8 | 93.5 |
| Transformer | 97.3 | 2.1 | 3.8 | 98.7 |
| Autoencoder | 89.8 | 6.3 | 6.1 | 87.9 |
| Reinforcement learning | 95.6 | 3.2 | 4.2 | 95.1 |

![Paper Table 1 redrawn as bars, covering Figures 5 to 8](docs/figures/reported/ai_models.png)

*Paper Tables 2 and 4: Comparison of security models for DPI.*

| Aspect | Traditional DPI | AI-based IDS (baseline) | Hybrid AI-SDN framework | Proposed AI-powered DPI |
|---|---|---|---|---|
| Detection accuracy (%) | 88.5 | 91.2 | 94.5 | 97.3 |
| False positive rate (%) | 7.8 | 5.4 | 3.8 | 2.1 |
| Processing latency (ms) | 6.2 | 5.7 | 4.5 | 3.8 |
| Scalability in high traffic (%) | 72.3 | 84.1 | 92.0 | 98.7 |
| Threat detection efficiency | Moderate | High | Very high | Very high |
| Adaptability to encrypted traffic | Limited | Moderate | High | Very high |
| Integration with SDN/NFV | No | Partial | Yes | Yes |
| Computational overhead | High | Moderate | Optimized | Low |
| Real-time deployment feasibility | Challenging | Moderate | Feasible | Highly feasible |

![Paper Tables 2 and 4 redrawn as bars, covering Figures 9 to 13](docs/figures/reported/security_models.png)

<details>
<summary><b>Original charts from the paper (Figures 5 to 13)</b></summary>

![Detection accuracy of AI models](docs/figures/paper/fig05_model_accuracy.png)

*Paper Figure 5: Detection accuracy of AI models.*

![False positive rate of AI models](docs/figures/paper/fig06_model_fpr.png)

*Paper Figure 6: False positive rate of AI models.*

![Processing latency of AI models](docs/figures/paper/fig07_model_latency.png)

*Paper Figure 7: Processing latency of AI models.*

![Scalability of AI models in high traffic](docs/figures/paper/fig08_model_scalability.png)

*Paper Figure 8: Scalability of AI models in high traffic.*

![Detection accuracy of security models](docs/figures/paper/fig09_security_accuracy.png)

*Paper Figure 9: Detection accuracy of security models.*

![False positive rate of security models](docs/figures/paper/fig10_security_fpr.png)

*Paper Figure 10: False positive rate of security models.*

![Processing latency of security models](docs/figures/paper/fig11_security_latency.png)

*Paper Figure 11: Processing latency of security models.*

![Scalability of security models in high traffic](docs/figures/paper/fig12_security_scalability.png)

*Paper Figure 12: Scalability of security models in high traffic.*

![Comparative analysis of DPI models](docs/figures/paper/fig13_comparative_metrics.png)

*Paper Figure 13: Comparative analysis of DPI models.*

</details>

## 6. Evaluations

What our own benchmark shows, on synthetic traffic:

* **Deep learning did not win.** The random forest had the best accuracy (96.9%) and the fewest missed attacks (4.8%). The
  neural classifiers were within 0.5 points of each other, which is no more than the variation between seeds.
* **Supervised models miss attacks they were not trained on.** With `c2_beacon` left out of training, the Transformer and the
  random forest caught under 1% of it. The autoencoder, trained only on benign traffic, caught 85%.
* **Anomaly detectors are weak on their own.** At the same false positive rate they miss over 40% of all attacks. The two
  kinds of detector complement each other, but the engine does not combine them yet.
* **Federated training came close to centralised training**: ROC AUC 0.988 against 0.992 after 8 rounds with 5 clients.
* **The Transformer is the slowest network**, at 0.74 ms per flow. The random forest takes 4.18 ms for a single flow, but
  is faster than the CNN, LSTM and Transformer in batches.

Points to know when reading the paper's results:

* The paper does not name its dataset or link to code, so its numbers could not be reproduced here.
* "Scalability in high traffic (%)" is not defined. We measure throughput in flows per second instead.
* Figure 10 shows false positive rates of 8.8, 7 and 5.4% for the first three models, while Tables 2 and 4 give 7.8, 5.4
  and 3.8%. Our redrawn chart uses the table values.

Not covered yet: real traffic datasets, robustness against adversarial evasion, line-rate operation, GPU/FPGA acceleration,
and tests against a live ONOS controller (the rule format is tested against a local stub only).

## 7. Disclaimer

This is research and teaching code, not a security product. Its detection results come from synthetic traffic and do not
predict performance on a real network. Inspecting traffic can be restricted by law, even when only metadata is used: run it
only on networks you own or are authorised to monitor. Start in dry-run mode, because a false positive with enforcement
enabled interrupts legitimate traffic.

## 8. License and Copyright

Code: [MIT License](LICENSE), Copyright (c) 2026 Rajib Kumar Dash. Author: Rajib Dash.

Figures 1-13 in [docs/figures/paper](docs/figures/paper), and the tables marked "Paper", are from S. K. Nadendla, *World Journal of
Advanced Research and Reviews*, 2024, 22(01), 2054-2071, [doi:10.30574/wjarr.2024.22.1.1030](https://doi.org/10.30574/wjarr.2024.22.1.1030),
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figures were extracted unchanged; the charts in
[docs/figures/reported](docs/figures/reported) are redrawn from the paper's tables.
