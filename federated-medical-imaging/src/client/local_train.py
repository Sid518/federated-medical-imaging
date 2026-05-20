from copy import deepcopy
import torch
import torch.nn as nn
import torch.optim as optim
from src.utils.metrics import accuracy_from_logits

def train_one_client(model, dataloader, device: str, epochs: int, learning_rate: float):
    local_model = deepcopy(model).to(device)
    local_model.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(local_model.parameters(), lr=learning_rate)

    last_loss = 0.0
    last_acc = 0.0

    for _ in range(epochs):
        total_loss = 0.0
        total_acc = 0.0
        batches = 0

        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = local_model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_acc += accuracy_from_logits(outputs, labels)
            batches += 1

        last_loss = total_loss / max(1, batches)
        last_acc = total_acc / max(1, batches)

    return local_model.state_dict(), {"loss": last_loss, "accuracy": last_acc}
