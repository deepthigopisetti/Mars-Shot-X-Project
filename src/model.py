import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import timm

# Config (Fast CPU Hackathon Setup)
DATA_DIR = os.path.join("data", "Training")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 3
LR = 5e-4
IMG_SIZE = 128
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


def main():
    print(f"Using device: {DEVICE}", flush=True)
    train_tf, val_tf = get_transforms()

    base_ds = datasets.ImageFolder(DATA_DIR)
    classes = base_ds.classes
    targets = base_ds.targets
    print(f"Classes ({len(classes)}): {classes} | Total images: {len(base_ds)}", flush=True)

    # Stratified 80/20 split (unseen test set)
    indices = list(range(len(base_ds)))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, stratify=targets, random_state=SEED
    )

    train_ds = Subset(datasets.ImageFolder(DATA_DIR, transform=train_tf), train_idx)
    test_ds = Subset(datasets.ImageFolder(DATA_DIR, transform=val_tf), test_idx)

    with open(os.path.join(MODEL_DIR, "split_info.json"), "w") as f:
        json.dump({"classes": classes, "test_indices": test_idx}, f, indent=2)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Fast lightweight model for CPU
    model = timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=len(classes))
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if batch_idx % 20 == 0 or batch_idx == len(train_loader):
                print(
                    f"  Epoch {epoch+1}/{EPOCHS} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}",
                    flush=True,
                )

        print(
            f"Epoch {epoch+1}/{EPOCHS} DONE | Loss: {running_loss/total:.4f} | Train Acc: {correct/total:.4f}",
            flush=True,
        )

    # Evaluate on unseen test set
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            all_preds.extend(outputs.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.tolist())

    report = classification_report(all_labels, all_preds, target_names=classes, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds).tolist()

    print("\n=== Unseen Test Set Results ===")
    print(classification_report(all_labels, all_preds, target_names=classes))

    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "mri_mobilenetv3.pth"))
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(
            {"classification_report": report, "confusion_matrix": cm, "classes": classes},
            f,
            indent=2,
        )

    print(f"\nSaved model to {MODEL_DIR}/mri_mobilenetv3.pth")
    print(f"Saved metrics to {MODEL_DIR}/metrics.json")


if __name__ == "__main__":
    main()