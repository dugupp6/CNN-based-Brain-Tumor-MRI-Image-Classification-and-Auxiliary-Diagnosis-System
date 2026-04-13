1. Model Training:
To train the model from scratch (results will be saved in the models/ directory):
python main.py --mode train

2. Model Evaluation:
To load the saved .pth weights and generate performance metrics on the validation set:
python main.py --mode test

The model achieved an overall Accuracy of 96.0% on the validation dataset.

Discussion: 
The 1.00 Recall for Pituitary tumors demonstrates the model's high sensitivity, which is crucial for early-stage tumor detection in clinical workflows.