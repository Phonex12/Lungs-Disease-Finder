This is a professional, detailed `README.md` file formatted specifically for GitHub. It explains your project structure, the CNN architecture, and how to run it.

You can create a file named `README.md` in your project folder and copy-paste the content below.

-----

# 🫁 Lungs Disease Detection using CNN

A Deep Learning project that detects lung diseases (**Covid-19**, **Viral Pneumonia**) or identifies **Normal** lungs from Chest X-ray images using a Convolutional Neural Network (CNN).

## 📌 Project Overview

This project processes grayscale X-ray images to classify them into three categories. It uses **TensorFlow/Keras** for model training and **OpenCV** for image processing. The model is trained on a dataset of chest X-rays and achieves high accuracy through data augmentation and a deep CNN architecture.

### Key Features

  * **Grayscale Processing:** Analyzes images in grayscale mode to focus on structural patterns (shadows/spots) rather than color.
  * **Data Augmentation:** artificially increases the dataset size by flipping, rotating, and zooming images to prevent overfitting.
  * **Efficient Pipeline:** Uses `tf.data.AUTOTUNE` for caching and prefetching data to speed up training.
  * **Custom CNN Architecture:** A 5-block sequential model with Convolutional, Max Pooling, and Dropout layers.

-----

## 📂 Dataset Structure

The project expects the dataset to be organized in the following directory structure:

```text
archive (3)/
├── train/
│   ├── Covid/
│   ├── Normal/
│   └── Viral Pneumonia/
└── test/
    ├── Covid/
    ├── Normal/
    └── Viral Pneumonia/
```

*Note: Dataset used over here is downloaded form kaggle high Quality dataset link for which : https://www.kaggle.com/datasets/pranavraikokte/covid19-image-dataset*
*Note : Donwload the Data set Before training the model into the above mentioned structure*
-----

## 🛠️ Tech Stack

  * **Language:** Python 3.x
  * **Deep Learning:** TensorFlow, Keras
  * **Computer Vision:** OpenCV (`cv2`)
  * **Visualization:** Matplotlib
  * **Web Interface:** Streamlit (for the frontend app)

-----

## ⚙️ Model Architecture

The model consists of a **Sequential** stack of layers designed to extract features from X-ray images:

1.  **Input Layer:** Accepts images of shape `(244, 244, 1)` (Grayscale).
2.  **Rescaling:** Normalizes pixel values from `0-255` to `0-1`.
3.  **Convolutional Blocks (x4):**
      * `Conv2D` (32, 64, 128, 256 filters) with `ReLU` activation.
      * `MaxPooling2D` to reduce spatial dimensions.
      * `Dropout (0.25)` to prevent overfitting.
4.  **Fully Connected Layers:**
      * `Flatten` to convert 2D feature maps to 1D vectors.
      * `Dense (1024 units)` with `ReLU`.
      * `Dense (3 units)` with `Softmax` for final classification.

-----

## 🚀 How to Run

### 1\. Install Dependencies

Run the following command to install the required libraries:

```bash
pip install tensorflow opencv-python matplotlib streamlit
```

### 2\. Train the Model

Run the training script (e.g., `train.py` or your Jupyter Notebook). This will:

1.  Load and resize images.
2.  Apply data augmentation.
3.  Train the CNN model for 8 epochs.
4.  Save the trained model as **`Covid.h5`**.

### 3\. Run the Web App (Streamlit)

Once the `Covid.h5` file is generated, you can launch the web interface:

```bash
streamlit run app.py
```

*(Make sure your Streamlit code is saved in a file named `app.py`)*

-----

## 📊 Performance & Evaluation

The model tracks **Accuracy** and **Loss** over epochs.

  * **Loss Function:** Categorical Crossentropy (since we have 3 classes).
  * **Optimizer:** Adam.
  * **Metrics:** Accuracy.

*Graphs generated during training:*
*(You can upload your plot screenshot here on GitHub)*

-----

## 🔮 Future Scope

  * **Confusion Matrix:** Implementing a confusion matrix to visualize exactly which classes are being misclassified.
  * **Grad-CAM:** Adding Heatmaps to show which part of the lung the AI is looking at.
  * **Mobile App:** Converting the model to TensorFlow Lite for Android deployment.

-----

## 👤 Author

**Pallav Kulkarni** Diploma in Computer Science  
*Government Polytechnic, Ambad*

-----
