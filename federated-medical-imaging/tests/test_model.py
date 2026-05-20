import torch
from src.models.cnn import MedicalCNN

def test_model_output_shape():
    model = MedicalCNN(num_classes=2)
    x = torch.randn(4, 1, 64, 64)
    y = model(x)
    assert y.shape == (4, 2)
