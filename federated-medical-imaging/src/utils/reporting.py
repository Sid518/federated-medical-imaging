from statistics import mean


def _safe_mean(values):
    return mean(values) if values else 0.0


def summarize_stage(metrics_by_client):
    losses = [metrics.get("loss", 0.0) for metrics in metrics_by_client.values()]
    accuracies = [metrics.get("accuracy", 0.0) for metrics in metrics_by_client.values()]
    return {
        "loss": _safe_mean(losses),
        "accuracy": _safe_mean(accuracies),
    }


def summarize_round(round_result):
    train_summary = summarize_stage(round_result.get("train_metrics", {}))
    eval_summary = summarize_stage(round_result.get("eval_metrics", {}))
    return {
        "train": train_summary,
        "eval": eval_summary,
    }


def _format_loss(value):
    return f"{value:.4f}"


def _format_accuracy(value):
    return f"{value * 100:6.2f}%"


def _build_rows(round_result):
    train_metrics = round_result.get("train_metrics", {})
    eval_metrics = round_result.get("eval_metrics", {})
    client_names = sorted(set(train_metrics) | set(eval_metrics))
    rows = []

    for client_name in client_names:
        train = train_metrics.get(client_name, {})
        evaluation = eval_metrics.get(client_name, {})
        rows.append(
            [
                client_name,
                _format_loss(train.get("loss", 0.0)),
                _format_accuracy(train.get("accuracy", 0.0)),
                _format_loss(evaluation.get("loss", 0.0)),
                _format_accuracy(evaluation.get("accuracy", 0.0)),
            ]
        )

    summary = summarize_round(round_result)
    rows.append(
        [
            "average",
            _format_loss(summary["train"]["loss"]),
            _format_accuracy(summary["train"]["accuracy"]),
            _format_loss(summary["eval"]["loss"]),
            _format_accuracy(summary["eval"]["accuracy"]),
        ]
    )
    return rows


def _format_table(headers, rows):
    widths = [len(header) for header in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def format_row(row):
        return "  ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(row))

    divider = "  ".join("-" * width for width in widths)
    return "\n".join([format_row(headers), divider, *(format_row(row) for row in rows)])


def format_run_header(config):
    clients = config.get("clients", [])
    return (
        "Federated Training Run\n"
        f"Rounds: {config.get('rounds', 0)} | Clients: {len(clients)} | "
        f"Local epochs: {config.get('local_epochs', 0)} | Device: {config.get('device', 'unknown')}"
    )


def format_round_report(round_result, total_rounds):
    round_number = round_result.get("round", "?")
    summary = summarize_round(round_result)
    headers = ["Client", "Train Loss", "Train Acc", "Eval Loss", "Eval Acc"]
    rows = _build_rows(round_result)

    return (
        f"Round {round_number}/{total_rounds}\n"
        f"Avg train loss: {_format_loss(summary['train']['loss'])} | "
        f"Avg train acc: {_format_accuracy(summary['train']['accuracy'])}\n"
        f"Avg eval loss:  {_format_loss(summary['eval']['loss'])} | "
        f"Avg eval acc:  {_format_accuracy(summary['eval']['accuracy'])}\n"
        f"{_format_table(headers, rows)}"
    )


def format_final_report(history):
    if not history:
        return "Training complete.\nNo training history generated."

    best_round = max(
        history,
        key=lambda round_result: summarize_round(round_result)["eval"]["accuracy"],
    )
    best_summary = summarize_round(best_round)
    final_round = history[-1]
    final_summary = summarize_round(final_round)

    return (
        "Training complete.\n"
        f"Best round: {best_round['round']} | "
        f"Avg eval accuracy: {_format_accuracy(best_summary['eval']['accuracy'])} | "
        f"Avg eval loss: {_format_loss(best_summary['eval']['loss'])}\n"
        f"Final round: {final_round['round']} | "
        f"Avg eval accuracy: {_format_accuracy(final_summary['eval']['accuracy'])} | "
        f"Avg eval loss: {_format_loss(final_summary['eval']['loss'])}"
    )
