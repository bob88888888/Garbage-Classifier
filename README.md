# Garbage-Classifier

Garbage classifier is a classifier that detects and classifies 6 types of trash: glass, metal(cans), plastic, paper, cardboard and trash(general waste). A custom CNN model, MobileNetV2, EfficientNetB0, EfficientNetB7 and Vit\_B16 are compared and used for the classifier. After all the fine-tuning and comparison. Vit\_B16 is the most accurate model out of them all(reaching about 90% accuracy). It was uploaded and deployed onto Hugging Face Spaces: 

<img width="1681" height="942" alt="image" src="https://github.com/user-attachments/assets/e3cb00b5-b8bf-49bd-8b18-f3fdf8c5aa41" />
Link: https://bob88888888-recyclable-waste-classifier.hf.space/?__theme=system&deep_link=Ly444UP9jug 

It contains different python scripts which contains different functions/methods for setting up dataset(custom_dataset.py), selecting model(model.py), train model(train.py), plotting loss-curve/other metrics for evaluating the model and saving(evaluation.py)/load the model and experiments to keep track of the experients for the classifier(utils.py). This creates a data pipline and allows me to easily keep-track and do experiments with different models without having tore-run all the code/program above the model that need to be experimented with and recreating new models everytime a slight change/tweak on the model is required.

