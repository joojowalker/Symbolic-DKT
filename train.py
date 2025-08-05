import torch
import torch.nn as nn
import torch.optim as optim
import os
import pandas as pd

def train_symbolic_dkt_with_early_stopping(model, train_loader, val_loader, config, device):
    optimizer = optim.Adam(model.parameters(), lr=config["lr"])
    criterion = nn.BCELoss()
    patience = 5
    best_val_loss = float("inf")
    best_epoch = 0
    train_losses = []
    val_losses = []

    checkpoint_path = config["checkpoint_path"]
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    # Get model label from filename for logging
    model_name = os.path.basename(checkpoint_path).replace("symbolic_dkt_", "").replace(".pt", "")
    dataset_name = os.path.basename(os.path.dirname(checkpoint_path))
    log_path = os.path.join("results", dataset_name, f"training_{model_name}.csv")

    for epoch in range(config["epochs"]):
        model.train()
        total_loss = 0
        for skills, symbs, labels in train_loader:
            skills, symbs, labels = skills.to(device), symbs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(skills, symbs)
            mask = labels != -1
            loss = criterion(outputs[mask], labels[mask])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for skills, symbs, labels in val_loader:
                skills, symbs, labels = skills.to(device), symbs.to(device), labels.to(device)
                outputs = model(skills, symbs)
                mask = labels != -1
                loss = criterion(outputs[mask], labels[mask])
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}")

        # Early stopping check
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)
        elif epoch - best_epoch >= patience:
            print(f"Early stopping at triggered at epoch {epoch+1}")
            break

    # Save training curves to CSV
    log_df = pd.DataFrame({
        "Epoch": list(range(1, len(train_losses)+1)),
        "Train Loss": train_losses,
        "Val Loss": val_losses
    })
    log_df.to_csv(log_path, index=False)
    print(f"Training log saved to {log_path}")

    return train_losses, val_losses