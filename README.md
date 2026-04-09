# AI vs Real Image Classification 🤖📸

A deep learning project that uses Convolutional Neural Networks (CNN) to distinguish between AI-generated and real images with high accuracy.

## 🎯 Project Overview

This project implements a binary classification model to detect whether an image is AI-generated or real. The model achieved **98.75% accuracy** on the training data after 20 epochs, demonstrating strong performance in distinguishing between synthetic and authentic images.

## 📊 Dataset

- **AI Images**: 401 training samples (PNG format)
- **Real Images**: 400 training samples (JPG format)
- **Test Images**: 200 samples for evaluation
- **Total Images**: ~1,000 images

The dataset is organized as follows:
```
Data/
├── Train/
│   ├── AI/          # AI-generated images (.png)
│   └── Real/        # Real photographs (.jpg)
└── Test/            # Test images for prediction (.jpg)
```

## 🏗️ Model Architecture

The CNN model is built using Keras/TensorFlow with the following architecture:

```python
Input Shape: (236, 236, 3)
│
├── Conv2D(32, 3x3) + ReLU + MaxPooling2D(2x2)
├── Conv2D(256, 3x3) + ReLU + MaxPooling2D(2x2)  
├── Conv2D(512, 3x3) + ReLU + MaxPooling2D(2x2)
├── Conv2D(1024, 3x3) + ReLU + MaxPooling2D(2x2)
├── Flatten()
├── Dense(1024) + ReLU
├── Dropout(0.3)
├── Dense(2048) + ReLU
└── Dense(2) + Softmax
```

**Key Features:**
- Progressive filter increase (32 → 256 → 512 → 1024)
- Dropout regularization to prevent overfitting
- Adam optimizer with categorical crossentropy loss
- Image preprocessing: 236x236 resolution, normalized to [0,1]

## 📈 Training Results

The model was trained for 20 epochs with impressive results:

- **Final Training Accuracy**: 98.75%
- **Final Training Loss**: 0.0265
- **Peak Accuracy**: 99.63% (Epoch 18)
- **Training Time**: ~40 minutes per epoch
- **Batch Size**: 25

### Training Progress:
- Epoch 1: 67.17% accuracy
- Epoch 10: 99.13% accuracy  
- Epoch 20: 98.75% accuracy

## 🚀 Quick Start

### Prerequisites
```bash
pip install tensorflow keras numpy pandas scikit-learn tqdm pillow
```

### Running the Model

1. **Clone the repository**:
```bash
git clone https://github.com/yourusername/GradientHunt.git
cd GradientHunt
```

2. **Load and use the pre-trained model**:
```python
from keras.models import load_model
import numpy as np
from keras_preprocessing.image import load_img, img_to_array

# Load the trained model
model = load_model('cnn_model.h5')

# Predict on a single image
def predict_image(image_path):
    img = load_img(image_path, target_size=(236, 236))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    
    prediction = model.predict(img_array)
    result = "AI" if np.argmax(prediction) == 0 else "Real"
    confidence = np.max(prediction) * 100
    
    return result, confidence

# Example usage
result, confidence = predict_image('path/to/your/image.jpg')
print(f"Prediction: {result} ({confidence:.2f}% confidence)")
```

3. **Train from scratch** (optional):
```bash
jupyter notebook AivsReal.ipynb
```

## 📁 File Structure

```
GradientHunt/
├── AivsReal.ipynb              # Main training notebook
├── cnn_model.h5                # Trained model file
├── model_weights.weights.h5    # Model weights
├── final_prediction_sorted.csv # Test results (sorted)
├── final_prediction.csv        # Raw test predictions
├── Data/                       # Dataset directory
└── README.md                   # This file
```

## 🎛️ Model Performance

The model successfully classified 200 test images with the following distribution:
- Mixed predictions of AI and Real images
- Confident classifications with high accuracy
- Results saved in CSV format for analysis

## 🔧 Technical Details

- **Framework**: TensorFlow/Keras
- **Input Resolution**: 236×236 pixels
- **Color Channels**: RGB (3 channels)
- **Data Augmentation**: Basic normalization (pixel values ÷ 255)
- **Loss Function**: Categorical Crossentropy
- **Optimizer**: Adam
- **Regularization**: Dropout (30%)

## 🚀 Future Improvements

- [ ] Implement data augmentation techniques
- [ ] Add cross-validation for better evaluation
- [ ] Experiment with transfer learning (ResNet, EfficientNet)
- [ ] Create a web interface for easy testing
- [ ] Add model interpretability features (Grad-CAM)
- [ ] Optimize model for mobile deployment

## 📝 Usage Examples

### Batch Prediction
```python
# Predict multiple images
test_images = ['img1.jpg', 'img2.jpg', 'img3.jpg']
for img in test_images:
    result, confidence = predict_image(img)
    print(f"{img}: {result} ({confidence:.1f}%)")
```

### Model Information
```python
# Display model summary
model.summary()

# Check model metrics
print(f"Model parameters: {model.count_params():,}")
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/improvement`)
5. Create a Pull Request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- Dataset contributors for providing diverse AI and real images
- TensorFlow/Keras community for excellent documentation
- Open source community for inspiration and support

## 📧 Contact

For questions or collaborations, feel free to reach out!

---

**Note**: This model is designed for educational and research purposes. For production use, consider additional validation and testing with diverse datasets. 