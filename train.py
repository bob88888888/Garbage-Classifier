
import torch
import torch.nn as nn

def train(model, num_epochs, loss_fn, optimizer, train_dataloader, val_dataloader, scheduler=None):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)

    epochs = num_epochs
        
    train_acc = []
    val_acc = []
    train_loss = []
    val_loss = []

    for epoch in range(epochs):

        # Training
        model.train()

        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                if all(not p.requires_grad for p in module.parameters()):
                    module.eval()

        train_correct = 0
        train_total = 0
        train_loss_total = 0

        for X, y in train_dataloader:

            X = X.to(device)
            y = y.to(device)

            y_preds = model(X)
            loss = loss_fn(y_preds, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Track loss
            train_loss_total += loss.item() * y.size(0)

            # Track accuracy
            predicted_classes = y_preds.argmax(dim=1)

            train_correct += (predicted_classes == y).sum().item()
            train_total += y.size(0)

        # Calculate epoch metrics
        epoch_train_acc = train_correct / train_total * 100
        epoch_train_loss = train_loss_total / train_total

        train_acc.append(epoch_train_acc)
        train_loss.append(epoch_train_loss)

        # Validation
        model.eval()

        val_correct = 0
        val_total = 0
        val_loss_total = 0

        with torch.inference_mode():

            for X, y in val_dataloader:

                X, y = X.to(device), y.to(device)

                y_preds = model(X)
                vloss = loss_fn(y_preds, y)

                # Track loss
                val_loss_total += vloss.item() * y.size(0)

                # Track accuracy
                predicted_classes = y_preds.argmax(dim=1)

                val_correct += (predicted_classes == y).sum().item()
                val_total += y.size(0)

        # Calculate validation metrics
        epoch_val_acc = val_correct / val_total * 100
        epoch_val_loss = val_loss_total / val_total

        if scheduler is not None:
            scheduler.step(epoch_val_loss)

        val_acc.append(epoch_val_acc)
        val_loss.append(epoch_val_loss)

        if scheduler is not None:
            scheduler.step(epoch_val_loss)

        print(
            f"Epoch: {epoch + 1}/{epochs} | "
            f"Train Accuracy: {epoch_train_acc:.2f}% | "
            f"Train Loss: {epoch_train_loss:.4f} | "
            f"Val Accuracy: {epoch_val_acc:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f}"
        )

    return train_loss, train_acc, val_loss, val_acc
