from torch.utils.data import Dataset
from PIL import Image
import pandas as pd 
from pandas
from pathlib import Path

class customDataset(Dataset):
    """
    This class sets up the dataset for training the models. It does not includes teh transforms 
    and dataloaders so batch_sixe and the types of transforms are free to adjust.

    Parameters:
    file: the file of the dataset(txt file),
    transform: the transform applied to the dataset
    """

    def __init__(self, file, transform=None):
        self.dataframe = pd.read_csv(file, sep=r"\s+", header=None, names=["filename", "class_id"])
        self.transform = transform
        self.dataframe["class_id"] = self.dataframe["class_id"] - 1

        self.image_dir = Path("Data/Garbage classification/Garbage classification")

        self.dataframe["filename"] = self.dataframe["filename"].apply(
            lambda x: str(self.image_dir / "".join(filter(str.isalpha, Path(x).stem)) / x)
        )

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):

        filename = self.dataframe["filename"].iloc[idx]
        label = int(self.dataframe["class_id"].iloc[idx])

        image = Image.open(filename).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label
