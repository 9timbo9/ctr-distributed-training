import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import joblib
from torch.utils.data import DataLoader
from torch import nn, optim
from Model.ctr_model import WideAndDeep
from Scripts.preprocess import load_data

# load preprocessed datasets

(train_dataset, val_dataset, test_dataset,
 label_encoders, scaler, CAT_COLS, NUM_COLS) = load_data()
# build dataloaders
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64)
test_loader = DataLoader(test_dataset, batch_size=64)

# define embedding sizes from categorical columns
embedding_sizes = [
    (len(encoder.classes_), min(50, len(encoder.classes_) // 2 or 1))
    for encoder in label_encoders.values()
]

# model setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = WideAndDeep(embedding_sizes, num_numerical=train_dataset.X_num.shape[1]).to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

# training loop
epochs = 5
patience = 3  # for early stopping
early_stop_counter = 0
best_loss = float('inf')
for epoch in range(epochs):
    model.train()
    total_loss = 0

    for x_cat, x_num, y in train_loader:
        x_cat, x_num, y = x_cat.to(device), x_num.to(device), y.to(device)

        optimizer.zero_grad()
        outputs = model(x_cat, x_num).squeeze()
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1}, Train Loss: {total_loss / len(train_loader):.4f}")

    # validation
    model.eval()
    with torch.no_grad():
        val_loss = 0
        for x_cat, x_num, y in val_loader:
            x_cat, x_num, y = x_cat.to(device), x_num.to(device), y.to(device)
            outputs = model(x_cat, x_num).squeeze()
            loss = criterion(outputs, y)
            val_loss += loss.item()
        print(f"Validation Loss: {val_loss / len(val_loader):.4f}")
    val_loss_avg = val_loss / len(val_loader)
    print(f"Validation Loss: {val_loss_avg:.4f}")

    if val_loss_avg < best_loss:
        best_loss = val_loss_avg
        early_stop_counter = 0
        torch.save(model.state_dict(), "best_model.pt")
        print("best model saved")
    else:
        early_stop_counter += 1
        if early_stop_counter >= patience:
            print("stop before overfitting")
            break


# final test evaluation
model.load_state_dict(torch.load("best_model.pt"))
print("best saved model")
model.eval()
with torch.no_grad():
    test_loss = 0
    for x_cat, x_num, y in test_loader:
        x_cat, x_num, y = x_cat.to(device), x_num.to(device), y.to(device)
        outputs = model(x_cat, x_num).squeeze()
        loss = criterion(outputs, y)
        test_loss += loss.item()
    print(f"\nTest Loss: {test_loss / len(test_loader):.4f}")

joblib.dump((label_encoders, scaler, CAT_COLS, NUM_COLS), "artifacts.pkl")
print("Saved artifacts -> artifacts.pkl")