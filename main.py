import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from src.config import DEVICE, MODEL_PATH, LEARNING_RATE, EPOCHS
from src.data_loader import get_data_loaders
from src.model import get_model
from src.utils import evaluate_model

def train():
    train_loader, val_loader, classes = get_data_loaders()
    model = get_model(len(classes)).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Starting Training on {DEVICE}...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{EPOCHS}], Loss: {running_loss / len(train_loader):.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

def test():
    _, val_loader, classes = get_data_loaders()
    model = get_model(len(classes)).to(DEVICE)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        evaluate_model(model, val_loader, DEVICE, classes)
    except FileNotFoundError:
        print(f"Error: Model file {MODEL_PATH} not found. Please run --mode train first.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Brain Tumor Classification Pipeline")
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'test'],
                        help='Choose mode: train or test')

    args = parser.parse_args()

    if args.mode == 'train':
        train()
    else:
        test()