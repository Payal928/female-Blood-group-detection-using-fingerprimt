Female Blood Group Detection Using Fingerprint
This is our deep learning project in which we explored the classification of female fingerprint images into four blood group categories: A+, B+, O+ and AB+.

We collected our own fingerprint dataset from girls in colleges and hostels, prepared the images for training and used data augmentation in our later experiment to increase the number of available samples. We implemented a CNN-based classification model using transfer learning with ResNet50.

This project was developed for academic and experimental purposes. It is not a clinically validated method of blood typing.
Dataset
We manually collected fingerprint images and organized them according to their blood group labels.

The dataset used in our original training notebook contains:
Blood group	Number of images
A+	288
B+	288
O+	300
AB+	132
Total	1,008
We also experimented with data augmentation to expand the dataset. The table above shows the original notebook counts, not the augmented dataset. Augmentation creates additional image variations rather than new independent participants.
Methodology
1. Collect and organize fingerprint images by blood group.
2. Prepare the image paths and class labels using Pandas.
3. Split the dataset into training and validation sets (80:20).
4. Resize images to 256 × 256 and apply ResNet50 preprocessing.
5. Use the pretrained ResNet50 backbone for feature extraction.
6. Train the additional dense layers for four-class classification.
7. Evaluate the model using accuracy, loss and a classification report.
8. Save the trained model and integrate a prediction interface into our web application.
Model Architecture
We used ResNet50 pretrained on ImageNet. Instead of training the entire network again, we removed its original classification head and froze the pretrained backbone. We added two dense layers and a four-neuron Softmax output layer for our classification task.

This is transfer learning through feature extraction. We trained only the newly added layers and did not fine-tune the ResNet50 backbone.
```mermaid
flowchart TD
    A[Fingerprint Image] --> B[Resize and Preprocess]
    B --> C[Frozen ResNet50]
    C --> D[Global Average Pooling]
    D --> E[Dense 128 - ReLU]
    E --> F[Dense 128 - ReLU]
    F --> G[Softmax - 4 Classes]
    G --> H[Experimental Prediction]
```
Training Configuration
Parameter	Value
Base model	ResNet50
Pretrained weights	ImageNet
Input shape	256 × 256 × 3
Hidden layers	Dense 128, Dense 128
Activation	ReLU
Output layer	Dense 4, Softmax
Optimizer	Adam
Loss function	Categorical Crossentropy
Batch size	32
Epochs	20
Training / validation split	80% / 20%
Random state	42
Evaluation
These results are from our original four-class training notebook.
Metric	Value
Training images	806
Validation images	202
Final validation accuracy	41.09%
Best validation accuracy	48.02%
Final validation loss	1.64487
Weighted F1-score	0.38
The same validation set was used during training and final evaluation. We do not report these results as an independent test of the augmented model.

Technologies Used
- Python
- TensorFlow and Keras
- ResNet50
- CNN and Transfer Learning
- NumPy and Pandas
- Scikit-learn
- Matplotlib and Seaborn
- Jupyter Notebook / Google Colab

Project Structure
female-Blood-group-detection-using-fingerprint/
├── static/
├── templates/
├── app.py
├── requirements.txt
├── runtime.txt
├── .python-version
├── .gitignore
└── README.md

Our training notebook is girls_original_data (1).ipynb. Trained model files are generated separately from the code and should be kept locally when excluded by our Git ignore rules.

Running the Project

Clone the repository:
git clone https://github.com/Payal928/female-Blood-group-detection-using-fingerprint.git
cd female-Blood-group-detection-using-fingerprint

Create a virtual environment (Windows PowerShell):
python -m venv venv

.\venv\Scripts\Activate.ps1

pip install -r requirements.txt

To train the model, open the training notebook in Jupyter or Google Colab, configure the dataset path and run the training cells. To run the web application, make sure the compatible trained model is available at the path expected by app.py.

**Limitations
Our dataset is limited, and the model needs further evaluation on an independent dataset with participant-level separation. We keep collected fingerprint images private and do not publish identifiable biometric samples or health labels.

The model's predictions are experimental and must not be used for medical decisions. Blood groups should be determined using validated blood-sample testing (MedlinePlus).
Author
Payal Babar
B.Tech in Artificial Intelligence and Data Science

GitHub
