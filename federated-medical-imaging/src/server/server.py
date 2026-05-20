from pathlib import Path
import json
import torch

from src.client.local_train import train_one_client
from src.client.evaluate import evaluate_model
from src.server.fedavg import fedavg
from src.utils.logger import log_message
from src.utils.reporting import format_round_report, format_run_header, summarize_round

class FederatedServer:
    def __init__(self, model, client_loaders, config):
        self.model = model
        self.client_loaders = client_loaders
        self.config = config
        self.device = config["device"]

    def train(self):
        history = []
        print(format_run_header(self.config))

        for round_idx in range(1, self.config["rounds"] + 1):
            client_states = []
            round_metrics = {}

            for client_name, loader in self.client_loaders.items():
                state_dict, metrics = train_one_client(
                    model=self.model,
                    dataloader=loader,
                    device=self.device,
                    epochs=self.config["local_epochs"],
                    learning_rate=self.config["learning_rate"],
                )
                client_states.append(state_dict)
                round_metrics[client_name] = metrics

            global_state = fedavg(client_states)
            self.model.load_state_dict(global_state)

            eval_summary = {}
            for client_name, loader in self.client_loaders.items():
                eval_summary[client_name] = evaluate_model(self.model, loader, self.device)

            history.append({
                "round": round_idx,
                "train_metrics": round_metrics,
                "eval_metrics": eval_summary,
            })

            round_result = history[-1]
            round_summary = summarize_round(round_result)
            print()
            print(format_round_report(round_result, self.config["rounds"]))
            log_message(
                f"Completed round {round_idx} | "
                f"avg_train_loss={round_summary['train']['loss']:.4f} | "
                f"avg_train_accuracy={round_summary['train']['accuracy']:.4f} | "
                f"avg_eval_loss={round_summary['eval']['loss']:.4f} | "
                f"avg_eval_accuracy={round_summary['eval']['accuracy']:.4f}"
            )

        self._save_outputs(history)
        return history

    def _save_outputs(self, history):
        checkpoint_dir = Path(self.config["checkpoint_dir"])
        results_dir = Path(self.config["results_dir"])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)

        torch.save(self.model.state_dict(), checkpoint_dir / "global_model.pt")
        with (results_dir / "history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
