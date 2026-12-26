# Cattle & Buffalo Breed Prediction System

<p align="center">
  <b>Deep Learning-Based Animal Breed Classification Using ResNet50</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/Deep%20Learning-PyTorch-red?logo=pytorch" />
  <img src="https://img.shields.io/badge/Model-ResNet50-purple" />
  <img src="https://img.shields.io/badge/Framework-Flask-black?logo=flask" />
  <img src="https://img.shields.io/badge/Status-Development-orange" />
</p>

## Overview

The **Cattle & Buffalo Breed Prediction System** is a deep learning-based image classification project designed to predict animal breeds from uploaded images.

The project uses a **ResNet50 Convolutional Neural Network (CNN)** implemented with PyTorch. The model analyses an input image and predicts its corresponding class along with a confidence score.

A Flask-based web interface allows users to upload an image and view the prediction result through a browser.

The project also includes a model-training script for training the ResNet50 architecture on a custom animal image dataset.

## Key Features

- Image-based animal breed classification.
- ResNet50 deep learning architecture.
- Transfer learning using pretrained ResNet50 weights.
- Custom dataset training support.
- Image upload through a Flask web application.
- Prediction output with confidence score.
- Automatic CPU/GPU device selection.
- Prediction through a Python command-line script.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| Torchvision | ResNet50 architecture and image transformations |
| ResNet50 | Image classification model |
| Flask | Web application backend |
| Pillow | Image loading and processing |
| OpenCV | Computer vision support |
| Matplotlib | Prediction visualization |

## System Architecture

```mermaid
flowchart TD
    A["Input Animal Image"] --> B["Image Upload"]
    B --> C["Flask Application"]
    C --> D["Image Preprocessing"]
    D --> E["ResNet50 Model"]
    E --> F["Softmax Classification"]
    F --> G["Predicted Breed"]
    F --> H["Confidence Score"]
    G --> I["Prediction Result"]
    H --> I
```

## Model Architecture

The project uses **ResNet50**, a deep convolutional neural network commonly used for image classification.

The training implementation uses transfer learning:

1. Load pretrained ResNet50 weights.
2. Freeze the existing model parameters.
3. Replace the final fully connected layer according to the number of dataset classes.
4. Train the classification layer using the custom dataset.
5. Save the trained model weights.
6. Load the trained model for image prediction.

### Image Preprocessing

- Resize input images to 224 × 224 pixels.
- Convert images into RGB format.
- Convert images into PyTorch tensors.
- Apply ImageNet normalization.

### Prediction Process

The prediction script applies Softmax to the model outputs and selects the class with the highest probability.

The result includes:
- Predicted class name.
- Prediction confidence score.

## Project Structure

```text
cows-buffalo-prediction/
│
├── app.py
│
├── animal_identifier.py
│
├── predict_resnet50_safe_v3.py
│
├── train_animal_model.py
│
├── requirements.txt
│
└── README.md
```

| File | Description |
|---|---|
| `app.py` | Flask application for image upload and prediction |
| `animal_identifier.py` | Animal identification module |
| `predict_resnet50_safe_v3.py` | ResNet50 model loading and prediction |
| `train_animal_model.py` | Training script for the custom animal dataset |
| `requirements.txt` | Python project dependencies |

## Dataset Organization

The training script uses PyTorch's `ImageFolder` dataset format.

Organize the dataset into separate folders for each animal breed or classification category.

Example:

```text
dataset/
│
├── Class_1/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── image3.jpg
│
├── Class_2/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── image3.jpg
│
└── Class_3/
    ├── image1.jpg
    ├── image2.jpg
    └── image3.jpg
```

Each folder name is used as a classification label.

Replace the example class names with the actual breed categories in your dataset.

## Installation and Setup

### Prerequisites

- Python 3.10 or compatible version
- pip package manager
- Git
- CPU or CUDA-compatible GPU

### 1. Clone the Repository

```bash
git clone https://github.com/khandareabhi/cows-buffalo-prediction.git
```

```bash
cd cows-buffalo-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Model Training

Before training, prepare the dataset using the folder structure described above.

Run:

```bash
python train_animal_model.py
```

The script asks for the full dataset folder path.

Example:

```text
Enter the full path of your dataset folder:
```

After training, the model weights are saved as:

```text
cattle_breed_resnet50.pth
```

## Run Prediction Using Python

Ensure that:

- The dataset directory is available.
- The trained model file is present.
- The model configuration matches the dataset classes.

Run:

```bash
python predict_resnet50_safe_v3.py path/to/animal_image.jpg
```

The output displays the predicted class and confidence score.

## Run the Flask Web Application

Start the application:

```bash
python app.py
```

Open the following address in your browser:

```text
http://127.0.0.1:8080
```

Select an animal image and submit it for prediction.

The application displays the predicted breed and confidence score.

## Future Enhancements

- Expand the dataset with more cattle and buffalo breed images.
- Improve classification accuracy through model optimization.
- Add a more responsive user interface.
- Display prediction results with image visualization.
- Add model evaluation metrics and performance reports.
- Deploy the application to a cloud platform.

## Author

**Abhishek Omprakash Khandare**

GitHub: [@khandareabhi](https://github.com/khandareabhi)

## Project Information

| Field | Details |
|---|---|
| Project | Cattle & Buffalo Breed Prediction System |
| Domain | Artificial Intelligence & Machine Learning |
| Model | ResNet50 |
| Framework | PyTorch |
| Web Framework | Flask |
| Language | Python |

---

<p align="center">
  <b>Developed with Python, Deep Learning and Computer Vision.</b>
</p>
