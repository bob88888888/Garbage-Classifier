import torch
from pathlib import Path

def save_model(folder, model, modelName):
    folder = Path(folder)

    if folder.exists() and folder.is_dir():
        PATH = f"{folder} / {modelName}.pth"
        torch.save(model.state_dict(), PATH)
        print(f"Model saved to {PATH}")

    else:
        print("Folder does not exist")

def load_model(model_class, path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model_class()
    model.load_state_dict(torch.load(path, weights_only=True))
    model.to(device)
    model.eval()

    return model
    print(f"loaded model from {path}")

def create_experiment(experiment_name):
    folder = Path("experiments") / experiment_name
    folder.mkdir(parents=True, exist_ok=True)
    
    return folder
