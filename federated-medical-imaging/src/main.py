import argparse

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.data.dataset import get_all_client_loaders
from src.models.cnn import MedicalCNN
from src.server.server import FederatedServer
from src.utils.reporting import format_final_report

def parse_args():
    parser = argparse.ArgumentParser(description="Federated learning for medical imaging")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    return parser.parse_args()

def main():
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["seed"])

    client_loaders = get_all_client_loaders(
        data_root=config["data_root"],
        clients=config["clients"],
        image_size=config["image_size"],
        batch_size=config["batch_size"],
    )

    model = MedicalCNN(num_classes=config["num_classes"])
    server = FederatedServer(model=model, client_loaders=client_loaders, config=config)
    history = server.train()

    print()
    print(format_final_report(history))

if __name__ == "__main__":
    main()
