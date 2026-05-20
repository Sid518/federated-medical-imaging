# Federated Learning for Medical Imaging

A starter PyTorch project that simulates **federated learning (FedAvg)** across multiple client nodes for privacy-preserving medical image classification.

## Project highlights
- Distributed training across simulated clients
- FedAvg aggregation on a central server
- CNN-based image classification
- Decentralized MRI-style dataset layout
- No centralized data sharing during local training
- Synthetic sample images included for quick testing

## Directory
```text
federated-medical-imaging/
├── data/raw/client_1/... client_4/...
├── src/
├── configs/
├── tests/
├── experiments/
├── requirements.txt
└── README.md
```

## Dataset format
Each client owns its own local data:
```text
data/raw/client_1/
├── normal/
└── abnormal/
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate     # Windows

pip install -r requirements.txt
```

## Run training
```bash
python -m src.main --config configs/default.yaml
```

## Run tests
```bash
pytest tests/
```

## Notes
- The included images are synthetic grayscale placeholders that mimic MRI-style textures for demo purposes.
- Replace them with your real decentralized MRI datasets when ready.
