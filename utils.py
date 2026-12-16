import torch
from pathlib import Path
import pandas as pd

def save_model(folder, model, modelName):
    """
    This function saves the model to the experiment folder

    Parameters:
    folder: the folder that the model is saved into
    model: the model to save
    modelName: the name that the model will be safed as
    """
    
    folder = Path(folder)

    if folder.exists() and folder.is_dir():
        PATH = f"{folder}\{modelName}.pth"
        torch.save(model.state_dict(), PATH)
        print(f"Model saved to {PATH}")

    else:
        print("Folder does not exist")

def load_model(model_class, path):
    """
    This function loads the model from the dedicated path.

    Parameters:
    model_class: the class that the class was trained on
    path: the file path that the model is stored
    """
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model_class()
    model.load_state_dict(torch.load(path, weights_only=True))
    model.to(device)
    model.eval()

    return model
    print(f"loaded model from {path}")

def create_experiment(experiment_name):
    """
    This function creates a folder for each experiments

    Parameters:
    experiment_name: the name of the experiment
    """
    
    folder = Path("experiments") / experiment_name
    folder.mkdir(parents=True, exist_ok=True)
    
    return folder

def save_history(folder, train_loss, train_acc, val_loss, val_acc):
    """
    This function saves the data (train_loss, train_acc, val_loss, val_acc) into a .csv file and save it to the      dedicated experiment folder

    Parameters:
    folder: the folder to save the .csv file to
    train_loss: train_loss of the model
    train_acc: train accuracy of the model
    test_loss: test_loss of the model
    test_acc: test_acc of the model
    """

    history = pd.DataFrame({
        "epoch": range(1, len(train_loss) + 1),
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc
    })

    PATH = Path(folder) / "training_history.csv"

    history.to_csv(PATH, index=False)

    print(f"Training history saved to {PATH}")
