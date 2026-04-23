# 🔍 Deepfake Detection System

## 📖 About the Project
This project is a deep learning-based system that detects whether an image is **real or fake (deepfake)**.

The approach is inspired by medical image detection systems, where combining multiple models improves performance. Here, an ensemble of modern architectures is used to achieve better accuracy and reliability.

---

## 🧠 Model Architecture
The system uses two powerful models:

- EfficientNetV2 – for extracting detailed visual features  
- Swin Transformer – for capturing global patterns and attention  

The features from both models are combined and passed through a fully connected layer to classify images as **Real** or **Fake**.

---

## 📂 Dataset Structure

```
Dataset/
│
├── Train/
│   ├── Real/
│   └── Fake/
│
├── Validation/
│   ├── Real/
│   └── Fake/
│
├── Test/
│   ├── Real/
│   └── Fake/
```

---

## ⚙️ Requirements

Install the required libraries:

```
pip install torch torchvision timm gradio pillow numpy
```

---

## 🏋️ Training

Run the training function:

```
train(epochs=10)
```

Training includes:
- Data augmentation (flip, rotation, etc.)
- AdamW optimizer
- Learning rate scheduler
- Mixed precision for faster training

---

## 📊 Evaluation

The model is evaluated using:

- Accuracy  
- Precision  
- Recall  
- F1 Score  
- ROC-AUC  

It also generates:
- Confusion Matrix  
- ROC Curve  

---

## 🔍 Prediction

To test a single image:

```
predict("image_path.jpg")
```

Output:
- Predicted class (Real/Fake)
- Confidence score

---

## 🎯 Explainability

The project includes a Grad-CAM style visualization to highlight the important regions in the image that influenced the prediction.

---

## 🌐 Web Interface

A simple web interface is built using Gradio.

Run:

```
interface.launch()
```

Features:
- Upload image  
- Get prediction instantly  
- View confidence score  
- See heatmap visualization  

---

## 💾 Model File

The trained model is saved as:

```
deepfake_model.pth
```

---

## 🚀 Future Improvements

- Video deepfake detection  
- Real-time webcam detection  
- Deployment as a web/mobile app  
- Improved explainability techniques  

---

## 👨‍💻 Author

Prashant Ahuja  
B.Tech CSE  

---

## 📜 License

This project is for academic and research purposes.
