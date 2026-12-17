import torch
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from ignite.metrics import ConfusionMatrix
from pathlib import Path

def plot_loss_curve(train_loss:[], train_acc:[], val_loss:[], val_acc:[], epochs: int, folder):
    """
    This function plots the loss and accuracy of the model.

    Parameters:
    train_loss: train loss of the model(list)
    train_acc: train accuracy of the model(list)
    test_loss: test loss of aa model(list)
    test_accuracy: test accuracy of a model(list)
    epochs: number of epochs used to train the model(int)
    """

    # plot train loss
    X = range(1, epochs + 1)
    y = train_loss
    plt.subplot(2, 2, 1)
    plt.title("Train Loss")
    plt.plot(X, y)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.plot(X, y)

    #plot train_acc
    X = range(1, epochs+1)
    y = train_acc
    plt.subplot(2, 2, 2)
    plt.title("Train Accuracy")
    plt.plot(X, y)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")

    #plot test_loss
    X = range(1, epochs+1)
    y = val_loss
    plt.subplot(2, 2, 3)
    plt.title("Validation_loss")
    plt.plot(X, y)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    #plot test accuracy
    X = range(1, epochs+1)
    y = val_acc
    plt.subplot(2, 2, 4)
    plt.title("Validation Accuracy")
    plt.plot(X, y)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")

    plt.tight_layout()
    PATH = Path(folder) / "loss_curves.png"

    plt.savefig(PATH, dpi=300, bbox_inches="tight")
    plt.show()

def confusionMatrix(model, test_dataloader, class_names:[]): 
    """
    This function plots the confusion matrix based on the test result/dataset

    Parameters:
    model: The model the test data make prediction based on
    test_dataloader: Dataloader object created with the test data
    class_names: Name of the classes in the data
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model.eval()

    confusion_matrix = ConfusionMatrix(num_classes=6, device="cpu") #initialise confusion_matrix object before using it

    with torch.inference_mode():
        for X, y in test_dataloader:

            X, y = X.to(device), y.to(device)

            y_preds = model(X)

            confusion_matrix.update((y_preds, y))

    cm = confusion_matrix.compute()

    fig, ax = plt.subplots(figsize=(10, 8))

    ConfusionMatrixDisplay(
        confusion_matrix=cm.cpu().numpy(),
        display_labels=class_names
    ).plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    plt.title(f"Garbage Classification Confusion Matrix With {model.__class__.__name__}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def classificationReport(model, test_dataloader, class_names:[]):
    """
    This function outputs a classification report based on the test result/dataset

    Parameters:
    model: The model the test data make prediction based on
    test_dataloader: Dataloader object created with the test data
    class_names: Name of the classes in the data
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    y_true = []
    y_pred = []

    model.eval()

    with torch.inference_mode():

        for X, y in test_dataloader:

            X, y = X.to(device), y.to(device)

            y_preds = model(X)

            predicted_classes = y_preds.argmax(dim=1)

            y_true.extend(y.cpu().tolist())
            y_pred.extend(predicted_classes.cpu().tolist())

    print(classification_report(
        y_true,
        y_pred,
        labels=range(6),
        target_names=class_names,
        zero_division=0
    ))
