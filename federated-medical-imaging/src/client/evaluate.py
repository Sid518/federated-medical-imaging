import torch
import torch.nn as nn
from src.utils.metrics import accuracy_from_logits

def evaluate_model(model, dataloader, device: str):
    model = model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_acc = 0.0
    batches = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            total_acc += accuracy_from_logits(outputs, labels)
            batches += 1

    return {
        "loss": total_loss / max(1, batches),
        "accuracy": total_acc / max(1, batches),
    }
