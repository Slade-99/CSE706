
import os
import torchvision
from torchvision.datasets import CIFAR10

# Directory where the dataset will be stored
DATA_DIR = "./data"

os.makedirs(DATA_DIR, exist_ok=True)

print("Downloading CIFAR-10 dataset...")

# Download training dataset (50,000 images)
train_dataset = CIFAR10(
    root=DATA_DIR,
    train=True,
    download=True
)

# Download testing dataset (10,000 images)
test_dataset = CIFAR10(
    root=DATA_DIR,
    train=False,
    download=True
)

print("\nDownload completed successfully!")

print(f"Training images: {len(train_dataset)}")
print(f"Testing images: {len(test_dataset)}")
print(f"Total images: {len(train_dataset) + len(test_dataset)}")

print(f"\nDataset location: {os.path.abspath(DATA_DIR)}")

print("\nClasses:")
print(train_dataset.classes)
