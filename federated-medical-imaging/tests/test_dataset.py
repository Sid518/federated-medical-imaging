from pathlib import Path
from src.data.dataset import get_client_dataloader

def test_client_folder_exists():
    client_path = Path("data/raw/client_1")
    assert client_path.exists()

def test_dataloader_loads():
    loader = get_client_dataloader("data/raw/client_1", image_size=64, batch_size=2)
    batch = next(iter(loader))
    images, labels = batch
    assert images.shape[1:] == (1, 64, 64)
    assert len(labels) > 0
