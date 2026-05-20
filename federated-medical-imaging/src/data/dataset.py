from pathlib import Path
from typing import Dict, List
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def build_transform(image_size: int):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

def get_client_dataloader(client_path: str, image_size: int, batch_size: int, shuffle: bool = True) -> DataLoader:
    transform = build_transform(image_size)
    dataset = datasets.ImageFolder(client_path, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def get_all_client_loaders(data_root: str, clients: List[str], image_size: int, batch_size: int) -> Dict[str, DataLoader]:
    loaders = {}
    for client in clients:
        client_path = Path(data_root) / client
        loaders[client] = get_client_dataloader(str(client_path), image_size, batch_size, shuffle=True)
    return loaders
