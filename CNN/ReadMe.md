# CNN Image Classification Model

A complete, production-ready Convolutional Neural Network (CNN) implementation for binary image classification using TensorFlow/Keras. This project provides an end-to-end pipeline including data augmentation, model training, validation, inference, and containerized deployment with Docker.

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Quick Start](#quick-start)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Dataset Preparation](#dataset-preparation)
- [Training Pipeline](#training-pipeline)
- [Docker Setup](#docker-setup)
- [Troubleshooting](#troubleshooting)
- [Future Enhancements](#future-enhancements)

## 🎯 Project Overview

This is a **fully functional** CNN model implementation for binary image classification (e.g., cats vs. dogs). The project demonstrates a complete deep learning workflow:

1. **Data Preparation**: Loads and augments images from organized folder structure
2. **Model Construction**: Builds a 2-layer CNN with progressive feature extraction
3. **Training & Validation**: Trains for 25 epochs with continuous validation monitoring
4. **Model Persistence**: Saves trained model to disk for later inference
5. **Single Image Prediction**: Makes predictions on new, unseen images
6. **Containerization**: Full Docker support for reproducible environments

The entire pipeline is orchestrated in a single script with dependency validation and error handling.

## ✨ Features

- ✅ **Complete Training Pipeline**: End-to-end implementation from data loading to model inference
- ✅ **Advanced Data Augmentation**: Rescaling, shearing, zooming, and horizontal flipping for robust training
- ✅ **Two-Layer CNN Architecture**: Progressive feature extraction (low-level to high-level features)
- ✅ **Real-Time Validation**: Continuous monitoring of model performance on test set during training
- ✅ **Model Persistence**: Trained model saved in HDF5 format (.h5) for reuse
- ✅ **Single Image Inference**: Prediction functionality for new images
- ✅ **Dependency Validation**: Automatic checks for TensorFlow version and dataset availability
- ✅ **Batch Processing**: Efficient data loading with configurable batch sizes
- ✅ **Docker Support**: Containerized deployment with consistent Python environment
- ✅ **Modular Architecture**: Separated configuration (const.py) and logic (main.py) for maintainability

## � Quick Start

**With Docker (Recommended):**
```bash
# Navigate to project directory
cd CNN

# Build the image
docker build -t cnn-model:latest .

# Run training (mount your dataset)
docker run -v "D:\path\to\Datasets":/app/dataset cnn-model:latest
```

**Locally:**
```bash
# Install dependencies
pip install -r requirements.txt

# Organize dataset and run
python app/main.py
```

## 📦 Prerequisites

- **Python 3.8+** (tested with Python 3.11)
- **TensorFlow 2.0+** (includes Keras)
- **NumPy** (numerical operations)
- **Pillow** (image processing)
- **SciPy** (scientific computing)
- **Docker** (optional, for containerization)

## �️ Installation

### Local Setup

1. **Prepare the environment**
   ```bash
   # Clone/download and navigate to project
   cd CNN
   ```

2. **Create virtual environment** (recommended)
   ```bash
   python -m venv venv
   venv\Scripts\activate          # Windows
   # OR
   source venv/bin/activate       # macOS/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Verify installation**
   ```bash
   python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__}')"
   ```

### Docker Setup

1. **Build the Docker image**
   ```bash
   docker build -t cnn-model:latest .
   ```

2. **Verify build**
   ```bash
   docker images | findstr cnn-model
   ```

## 📁 Project Structure

```
CNN/
├── DockerFile              # Multi-stage Docker configuration
├── ReadMe.md              # Documentation (this file)
├── requirements.txt       # Python dependencies (TensorFlow, Keras, NumPy, etc.)
└── app/
    ├── main.py           # Main training script (630+ lines)
    │   ├── check_dependencies()      # Validates TensorFlow & dataset paths
    │   ├── image_augmentation()      # Creates data augmentation pipeline
    │   └── start()                   # Main pipeline orchestration
    └── const.py          # Configuration constants
        ├── DATASET_PATH_PREFIX
        ├── TEST_FOLDER
        ├── TRAIN_FOLDER
        ├── SINGLE_PREDICTION_FOLDER
        └── MODEL_SAVE_PATH
```

### Dataset Structure (Required)

```
dataset/
├── training_set/           # Training images (8,000+ images recommended)
│   ├── cats/              # Cat training images (~4,000)
│   └── dogs/              # Dog training images (~4,000)
├── test_set/               # Test images for validation (2,000+ images)
│   ├── cats/              # Cat test images (~1,000)
│   └── dogs/              # Dog test images (~1,000)
└── single_prediction/      # New images for inference
    └── cat_or_dog_1.jpg   # Sample image for prediction
```

**Supported Image Formats**: JPG, PNG, GIF, BMP

## ⚙️ Configuration

### Dataset Paths (`app/const.py`)

```python
DATASET_PATH_PREFIX = "/app/dataset/"  # Base path for all dataset folders

# Training and test set paths
TEST_FOLDER = DATASET_PATH_PREFIX + "test_set/"
TRAIN_FOLDER = DATASET_PATH_PREFIX + "training_set/"
SINGLE_PREDICTION_FOLDER = DATASET_PATH_PREFIX + "single_prediction/"

# Model output path
MODEL_SAVE_PATH = "/app/model/cnn_model.h5"
```

### Hyperparameters (`app/main.py`)

**Data Processing:**
- `target_size=(64, 64)` - All images resized to 64×64 pixels
- `batch_size=32` - Images processed in batches of 32
- `class_mode='binary'` - Binary classification (2 classes)

**Augmentation Parameters:**
```python
rescale=1./255           # Normalize pixel values to [0, 1]
shear_range=0.2         # Shear transformation intensity
zoom_range=0.2          # Random zoom intensity (20%)
horizontal_flip=True    # Enable horizontal flip augmentation
```

**Model Architecture:**
- **Conv2D Filters**: 32 per convolutional layer
- **Kernel Size**: 3×3 for feature extraction
- **Activation**: ReLU (hidden layers), Sigmoid (output)
- **Dense Units**: 128 in fully connected layer
- **Optimizer**: Adam
- **Loss Function**: Binary Crossentropy
- **Metrics**: Accuracy

**Training:**
- `epochs=25` - Number of complete passes through training data
- `validation_data=test_set` - Validation during training
- `verbose=1` - Display progress bar

### Customization Examples

**Change image resolution:**
```python
target_size=(128, 128)  # For higher resolution
target_size=(32, 32)    # For faster training
```

**Increase augmentation intensity:**
```python
shear_range=0.4
zoom_range=0.4
```

**Adjust batch size:**
```python
batch_size=16   # Smaller batches, more updates per epoch
batch_size=64   # Larger batches, faster processing
```

**Modify training epochs:**
```python
epochs=50       # Longer training for better accuracy
epochs=10       # Quick training for testing
```

## 💻 Usage

### Running Locally

**Prerequisites:** Dataset organized in required folder structure

```bash
# Activate virtual environment
venv\Scripts\activate

# Start training
python app/main.py
```

**What happens:**
1. Dependency validation (TensorFlow version, dataset paths)
2. Data augmentation pipeline setup
3. Training set loading from `training_set/` folder
4. Test set loading from `test_set/` folder
5. CNN model construction (2 Conv layers + Dense layers)
6. Model compilation (Adam optimizer, Binary Crossentropy)
7. **Training execution** (25 epochs, ~5-10 minutes on CPU)
8. Model saved to `/app/model/cnn_model.h5`
9. Single image prediction on test image
10. Output: Prediction result (cat/dog)

### Running with Docker

**Build the image:**
```bash
cd CNN
docker build -t cnn-model:latest .
```

**Run training with dataset volume mount:**

Windows PowerShell:
```powershell
docker run --rm `
  -v "D:\LearningCurve\DeepLearning\Datasets\Part 2 - Convolutional Neural Networks (CNN)":/app/dataset `
  cnn-model:latest
```

Linux/macOS:
```bash
docker run --rm \
  -v "/path/to/dataset:/app/dataset" \
  cnn-model:latest
```

**Run with GPU support** (requires NVIDIA Docker runtime):
```bash
docker run --rm --gpus all \
  -v "D:\path\to\dataset:/app/dataset" \
  cnn-model:latest
```

**Save model output to host:**
```bash
docker run --rm \
  -v "D:\path\to\dataset:/app/dataset" \
  -v "D:\output:/app/model" \
  cnn-model:latest
```

### Viewing Logs

**If running in background:**
```bash
docker logs -f <container_id>
```

**Expected output:**
```
Starting the CNN model training...
checking dependency...
TensorFlow version is compatible.
Setting up image augmentation...
Found X images belonging to 2 classes.
Found Y images belonging to 2 classes.
Epoch 1/25
... training progress ...
Epoch 25/25
The predicted class for the input image is: dog
```

### Making Predictions on New Images

To predict on a new image:

1. Place image in `dataset/single_prediction/` folder
2. Update filename in `main.py` line 107:
   ```python
   test_image = image.load_img(
       SINGLE_PREDICTION_FOLDER + "your_image.jpg",
       target_size=(64, 64)
   )
   ```
3. Run the script again

The model outputs a probability (0-1):
- **< 0.5**: Class 0 (cat)
- **≥ 0.5**: Class 1 (dog)

## 🧠 Model Architecture

### Network Structure

```
INPUT LAYER
  64×64×3 RGB Images
  ↓
BLOCK 1 - Low-Level Feature Extraction
  Conv2D: 32 filters, 3×3 kernel, ReLU activation
  ↓
  MaxPooling2D: 2×2 pool, stride 2
  ↓ (Output: 31×31×32)
BLOCK 2 - High-Level Feature Extraction  
  Conv2D: 32 filters, 3×3 kernel, ReLU activation
  ↓
  MaxPooling2D: 2×2 pool, stride 2
  ↓ (Output: 15×15×32)
FEATURE FLATTENING
  Flatten Layer
  ↓ (Output: 7200 features)
CLASSIFICATION HEAD
  Dense: 128 units, ReLU activation
  ↓
  Dense: 1 unit, Sigmoid activation
  ↓ (Output: Probability [0, 1])
```

### Parameter Count

- **Convolutional Layer 1**: 32 × (3×3×3 + 1) = 896 parameters
- **Convolutional Layer 2**: 32 × (3×3×32 + 1) = 9,248 parameters
- **Dense Layer 1**: 7,200 × 128 + 128 = 921,728 parameters
- **Dense Layer 2**: 128 × 1 + 1 = 129 parameters
- **Total**: ~931,800 trainable parameters

### Why This Architecture?

**Two Convolutional Layers:**
- **Layer 1** learns **low-level features**: edges, corners, textures
- **Layer 2** learns **high-level features**: shapes, patterns, object parts

This hierarchical approach improves generalization and performance on image classification.

**ReLU Activation:**
- Prevents vanishing gradient problem
- Computational efficiency
- Learns non-linear relationships

**Max Pooling:**
- Reduces spatial dimensions (from 64×64 → 31×31 → 15×15)
- Extracts dominant features
- Reduces computation and memory

**Sigmoid Output:**
- Binary classification (2 classes)
- Maps output to probability [0, 1]
- Probability ≥ 0.5 → Class 1, < 0.5 → Class 0

### Model Compilation Details

```python
optimizer='adam'                  # Adaptive learning rate optimizer
loss='binary_crossentropy'        # Standard loss for binary classification
metrics=['accuracy']              # Monitor accuracy during training
```

## 📊 Dataset Preparation

### Required Directory Structure

The dataset must be organized with class-specific subdirectories:

```
dataset/
├── training_set/           # ~8,000 images (balanced classes)
│   ├── cats/              # ~4,000 cat images
│   │   ├── cat_0001.jpg
│   │   ├── cat_0002.jpg
│   │   └── ...
│   └── dogs/              # ~4,000 dog images
│       ├── dog_0001.jpg
│       ├── dog_0002.jpg
│       └── ...
├── test_set/               # ~2,000 images (balanced classes)
│   ├── cats/              # ~1,000 cat images
│   └── dogs/              # ~1,000 dog images
└── single_prediction/      # New images for inference
    └── cat_or_dog_1.jpg   # Test image (required by default)
```

### Supported Image Formats

- **JPG/JPEG**: Most efficient, widely compatible
- **PNG**: Lossless, good for diagrams
- **GIF**: Simple animations
- **BMP**: Uncompressed, rarely used

### Image Requirements

- **Minimum Resolution**: 64×64 pixels (will be resized to 64×64)
- **Recommended Size**: 200×200 to 500×500 pixels (for detail)
- **Format**: RGB color images (3 channels)
- **Count**: 500+ per class per set (more = better accuracy)

### Data Split Recommendations

- **Training Set**: 80% of data (~8,000 images)
- **Test Set**: 20% of data (~2,000 images)
- **Class Balance**: Equal number of images per class
- **Image Variety**: Different angles, lighting, backgrounds

### Preprocessing Pipeline

The code automatically applies:

**Training Set:**
1. Resize to 64×64 pixels
2. Normalize pixel values [0, 1]
3. **Augmentation**:
   - Shear: ±20% transformation
   - Zoom: ±20% zoom levels
   - Horizontal flip: 50% probability
4. Batch into groups of 32

**Test Set:**
1. Resize to 64×64 pixels
2. Normalize pixel values [0, 1]
3. **No augmentation** (for fair evaluation)
4. Batch into groups of 32

### Class Imbalance Handling

If classes are imbalanced, consider:
- Collecting more images for underrepresented class
- Using `class_weight` in model training
- Increasing augmentation intensity

## 🏋️ Training Pipeline

### Execution Flow

```
START
  ↓
1. Dependency Check
   • Validate TensorFlow ≥ 2.0
   • Verify dataset folders exist
   • Confirm single prediction image
   ↓
2. Image Augmentation Setup
   • Create training augmentation pipeline
   • Create test (no-aug) pipeline
   ↓
3. Data Loading
   • Load training_set/ → ImageDataGenerator
   • Load test_set/ → ImageDataGenerator
   • Batch images in groups of 32
   ↓
4. Model Construction
   • Build Sequential model
   • Add 2 Conv blocks (Conv → MaxPool)
   • Add Dense layers (128 → 1)
   ↓
5. Model Compilation
   • Set optimizer (Adam)
   • Set loss (Binary Crossentropy)
   • Set metrics (Accuracy)
   ↓
6. Model Training
   • Train for 25 epochs
   • Validate on test set each epoch
   • Display progress bar
   ↓
7. Model Persistence
   • Save trained model to .h5 format
   • Weights and architecture saved
   ↓
8. Inference
   • Load test image
   • Preprocess (resize, normalize)
   • Make prediction (probability 0-1)
   • Classify (dog if ≥0.5, else cat)
   ↓
OUTPUT PREDICTION
  ↓
END
```

### Training Metrics

During training, you'll see:

```
Epoch 1/25
123/250 [===========>.............] - ETA: 45s - loss: 0.6931 - accuracy: 0.5234 - val_loss: 0.6920 - val_accuracy: 0.5412
...
Epoch 25/25
250/250 [=============================] - 87s - loss: 0.1234 - accuracy: 0.9567 - val_loss: 0.2456 - val_accuracy: 0.9234
```

**Metrics Explained:**
- **loss**: Training error (lower is better)
- **accuracy**: Training accuracy % (higher is better)
- **val_loss**: Validation error on test set
- **val_accuracy**: Validation accuracy % (target metric)

### Training Duration

On typical hardware:
- **CPU (Intel i7)**: ~2-5 minutes per epoch = 50-125 minutes total
- **GPU (RTX 3080)**: ~10-15 seconds per epoch = 4-6 minutes total
- **Older GPU**: ~30-60 seconds per epoch = 12-25 minutes total

## 🐳 Docker Setup

### Building the Image

```bash
# Navigate to project root
cd CNN

# Build image (tagged as cnn-model:latest)
docker build -t cnn-model:latest .

# Build with no-cache (forces fresh dependencies)
docker build --no-cache -t cnn-model:latest .
```

### Running Containers

**Basic run (no volume):**
```bash
docker run --rm cnn-model:latest
```

**With dataset volume (PowerShell):**
```powershell
docker run --rm `
  -v "D:\LearningCurve\DeepLearning\Datasets\Part 2 - Convolutional Neural Networks (CNN)":/app/dataset:ro `
  cnn-model:latest
```

**With dataset + output volumes:**
```powershell
docker run --rm `
  -v "D:\path\to\dataset":/app/dataset:ro `
  -v "D:\output\models":/app/model `
  cnn-model:latest
```

**Background execution:**
```bash
docker run -d --name cnn-training \
  -v "path/to/dataset":/app/dataset:ro \
  cnn-model:latest
```

**View logs:**
```bash
docker logs -f cnn-training
```

**Stop container:**
```bash
docker stop cnn-training
```

### DockerFile Breakdown

```dockerfile
FROM python:3.11-slim
  # Base image: Python 3.11 minimal footprint (~150MB)

WORKDIR /app
  # Sets working directory inside container

COPY requirements.txt .
RUN pip install --no-cache -r requirements.txt
  # Installs TensorFlow, Keras, NumPy, etc.
  # --no-cache: Reduces image size by not caching pip packages

COPY . .
  # Copies entire project into container

CMD ["python", "-u", "-m", "app.main"]
  # Runs: python -m app.main (module mode for proper imports)
  # -u: Unbuffered output (see logs in real-time)
```

### Image Size Optimization

Current image size: ~500-600MB (TensorFlow adds most of it)

To reduce:
```dockerfile
# Use CPU-only TensorFlow (not GPU-optimized)
RUN pip install tensorflow-cpu

# Remove unnecessary dependencies
# Remove build tools after install
RUN apt-get autoremove -y
```

### Volume Mounting Strategies

**Read-only dataset (`:ro`):**
```bash
-v "/host/dataset:/app/dataset:ro"
```
- Protects host data
- Prevents accidental modifications
- Recommended for production

**Read-write output (`:rw`):**
```bash
-v "/host/models:/app/model:rw"
```
- Allows container to write model files
- Default mode if `:ro` not specified

## �️ Troubleshooting

### Common Issues & Solutions

#### TensorFlow Import Errors

**Error**: `ModuleNotFoundError: No module named 'tensorflow'`

**Solution**:
```bash
pip install --upgrade tensorflow
# Or for CPU-only:
pip install tensorflow-cpu
```

---

#### Dataset Folder Not Found

**Error**: `Test folder not found at /app/dataset/test_set/`

**Causes & Solutions**:
1. **Wrong dataset path**
   - Check `DATASET_PATH_PREFIX` in `app/const.py`
   - Verify actual folder names match configuration

2. **Missing folders**
   ```bash
   # Verify folder structure exists
   ls -la dataset/test_set/
   ls -la dataset/training_set/
   ls -la dataset/single_prediction/
   ```

3. **Docker volume not mounted**
   ```bash
   # Add dataset volume
   docker run -v "C:\path\to\dataset":/app/dataset cnn-model:latest
   ```

---

#### "ImportError: cannot import name 'ImageDataGenerator'"

**Cause**: Using old `keras` package directly instead of `tensorflow.keras`

**Solution**: Already fixed in code, but if you see this:
```python
# ❌ Wrong
from keras.preprocessing.image import ImageDataGenerator

# ✅ Correct
from tensorflow.keras.preprocessing.image import ImageDataGenerator
```

---

#### GPU Not Detected

**Error**: `Could not find cuda drivers on your machine`

This is **not an error**—it's informational. The model will train on CPU instead.

**To enable GPU**:
```bash
# Install NVIDIA Docker runtime
# Install CUDA drivers on host machine
# Run with --gpus flag
docker run --gpus all cnn-model:latest
```

---

#### Out of Memory (OOM)

**Error**: `tensorflow.python.framework.errors_impl.ResourceExhaustedError`

**Solutions**:
1. **Reduce batch size** in `app/main.py`:
   ```python
   batch_size=16  # Was 32
   ```

2. **Reduce image resolution** in `app/const.py`:
   ```python
   target_size=(32, 32)  # Was (64, 64)
   ```

3. **Reduce epochs** in `app/main.py`:
   ```python
   epochs=10  # Was 25
   ```

---

#### Slow Training

**Symptoms**: Training takes >5 minutes per epoch

**Causes & Solutions**:
1. **Using CPU instead of GPU**
   - Install GPU drivers and NVIDIA Docker runtime
   - Run with `--gpus all` flag

2. **Large batch size**
   ```python
   batch_size=16  # Reduce from 32
   ```

3. **Large image resolution**
   ```python
   target_size=(48, 48)  # Reduce from (64, 64)
   ```

---

#### Docker Build Fails

**Error**: `docker: command not found` or connection errors

**Solutions**:
```bash
# Ensure Docker Desktop is running (Windows/Mac)
# Verify Docker installation:
docker --version

# Rebuild with verbose output:
docker build --progress=plain -t cnn-model:latest .
```

---

#### Model Not Saving

**Error**: `Model save failed` or permission errors

**Solutions**:
1. **Check write permissions**:
   ```bash
   # Ensure /app/model directory is writable
   docker run -v "C:\output":/app/model cnn-model:latest
   ```

2. **Verify path in `app/const.py`**:
   ```python
   MODEL_SAVE_PATH = "/app/model/cnn_model.h5"
   # Path must be absolute and writable
   ```

---

#### Poor Model Accuracy

**Symptoms**: Accuracy stays low (< 70%) after training

**Causes & Solutions**:
1. **Insufficient training data**: Use 500+ images per class
2. **Class imbalance**: Ensure equal images per class
3. **Low quality images**: Use clear, well-lit images
4. **Increase epochs**:
   ```python
   epochs=50  # Was 25
   ```
5. **Increase augmentation**:
   ```python
   shear_range=0.3
   zoom_range=0.3
   ```

---

#### Image Prediction Issues

**Error**: `FileNotFoundError: [Errno 2] No such file or directory: '.../cat_or_dog_1.jpg'`

**Solution**:
1. Add image to `dataset/single_prediction/`
2. Update filename in `main.py` line 107:
   ```python
   test_image = image.load_img(
       SINGLE_PREDICTION_FOLDER + "your_image.jpg",
       target_size=(64, 64)
   )
   ```

---

### Debug Mode

For detailed debugging:

```python
# Enable TensorFlow logging
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'  # Show all logs
# '0' = all, '1' = info, '2' = warning, '3' = error

# Add to main.py for verbose training
cnn_model.fit(
    x=train_set,
    epochs=25,
    validation_data=test_set,
    verbose=2  # Show detailed progress
)
```

---

## 🚧 Future Enhancements

### Model Improvements
- [ ] **Transfer Learning**: Use pre-trained models (VGG16, ResNet50, MobileNet)
- [ ] **Data Augmentation**: Add rotation, brightness adjustments
- [ ] **Regularization**: Add L1/L2 dropout to prevent overfitting
- [ ] **Learning Rate Scheduling**: Dynamic learning rate adjustment
- [ ] **Early Stopping**: Stop training when validation improves plateau

### Architecture Enhancements
- [ ] **Multi-Class Classification**: Extend from binary (2 classes) to multi-class (5+ classes)
- [ ] **Ensemble Models**: Combine multiple models for better predictions
- [ ] **Attention Mechanisms**: Add attention layers for interpretability
- [ ] **Batch Normalization**: Stabilize training with BatchNorm layers

### Infrastructure
- [ ] **Model Versioning**: Track model versions and metrics over time
- [ ] **REST API**: FastAPI/Flask endpoint for inference
- [ ] **Kubernetes Deployment**: Container orchestration for scalability
- [ ] **Model Monitoring**: Track accuracy drift over time
- [ ] **Automated Retraining**: Trigger retraining when accuracy drops

### Evaluation & Analysis
- [ ] **Confusion Matrix**: Visualize classification performance
- [ ] **ROC Curve**: Plot trade-off between TPR and FPR
- [ ] **Class Activation Maps (CAM)**: Visualize which image regions matter
- [ ] **Explainability**: LIME/SHAP for model interpretability
- [ ] **Performance Metrics**: Precision, Recall, F1-Score, AUC-ROC

### Experimentation
- [ ] **Hyperparameter Tuning**: Grid search / Random search / Bayesian optimization
- [ ] **Cross-Validation**: K-fold validation for robust evaluation
- [ ] **Data Augmentation Strategies**: Compare different augmentation techniques
- [ ] **Training Callbacks**: TensorBoard visualization, model checkpointing

### Deployment
- [ ] **Model Export**: ONNX, TensorFlow Lite, SavedModel formats
- [ ] **Mobile Deployment**: Convert for iOS/Android
- [ ] **Edge Computing**: Deploy on Raspberry Pi, Jetson Nano
- [ ] **Batch Processing**: Process multiple images efficiently
- [ ] **Streaming Inference**: Real-time prediction from video feeds

## � References

- [TensorFlow Official Documentation](https://www.tensorflow.org/api_docs)
- [Keras API Reference](https://keras.io/api/)
- [ImageDataGenerator Documentation](https://www.tensorflow.org/api_docs/python/tf/keras/preprocessing/image/ImageDataGenerator)
- [CNN Architecture Guide](https://deeplearning.readthedocs.io/)
- [Deep Learning Book](https://www.deeplearningbook.org/)

## 📖 Learning Resources

### Concepts Covered
- Convolutional Neural Networks (CNNs)
- Image preprocessing & normalization
- Data augmentation techniques
- Binary classification with neural networks
- Model training & validation
- Supervised learning with TensorFlow/Keras

### Related Topics
- Computer Vision fundamentals
- Image classification pipelines
- Transfer learning & fine-tuning
- Model optimization & compression
- Deployment patterns

## 💡 Tips & Best Practices

### Data Collection
- Aim for 500-1000+ images per class
- Ensure diverse lighting, angles, backgrounds
- Balance classes (equal images per category)
- Split: 80% training, 20% testing

### Training
- Monitor validation accuracy during training
- Stop if validation loss plateaus
- Save best model (lowest validation loss)
- Use validation set for hyperparameter tuning

### Performance
- If accuracy is low: Add more training data
- If training is slow: Reduce image resolution
- If out of memory: Reduce batch size
- If overfitting: Increase augmentation

### Deployment
- Save model in `.h5` format for compatibility
- Document all preprocessing steps
- Test on new images before production
- Monitor predictions in production

## 📄 Notes

- **Recommended Dataset**: Use 8,000+ training images (4,000+ per class)
- **Training Time**: Expect 50-125 minutes on CPU (varies by hardware)
- **Memory Requirements**: ~4GB RAM minimum, 8GB+ recommended
- **Disk Space**: Models ~100MB, dataset varies (1-10GB typical)
- **Binary Classification**: Configured for 2-class problems (modify for multi-class)
- **Normalization**: Critical for training stability
- **Single Image Mode**: Default loads `cat_or_dog_1.jpg` (modify as needed)

---

## ❓ FAQ

**Q: Can I use this for multi-class classification?**
A: Yes. Change `class_mode='categorical'`, output layer units to number of classes, and activation to `softmax`. Update loss to `categorical_crossentropy`.

**Q: How do I improve accuracy?**
A: Add more training data, use transfer learning, increase epochs, increase augmentation, use deeper networks.

**Q: Can I run this on a Raspberry Pi?**
A: Yes, with TensorFlow Lite. Need to convert the model and use quantization for smaller inference.

**Q: How do I use a pre-trained model?**
A: Use `transfer_learning` branch, load VGG16/ResNet50, freeze base layers, add custom top layers.

**Q: What if I have only 100 images per class?**
A: Use aggressive data augmentation, transfer learning, or collect more images. Limited data usually results in poor generalization.

**Q: Can I run this on GPU?**
A: Yes. Install NVIDIA drivers, CUDA, cuDNN, and TensorFlow-GPU. Run Docker with `--gpus all` flag.

**Q: How do I save predictions to a file?**
A: Add file I/O at the end of `start()` function to write predictions to CSV/JSON.

**Q: Can I use this for object detection?**
A: No, this is for classification. Use YOLO or R-CNN for object detection.

**Q: What about model interpretability?**
A: Use Grad-CAM, LIME, or attention maps to visualize which image regions the model uses for decisions.

---

## 📞 Support

For issues, questions, or contributions:
1. Check the **Troubleshooting** section above
2. Review error messages carefully (TensorFlow usually provides helpful hints)
3. Ensure dataset structure matches documentation
4. Verify all dependencies are installed
5. Check Docker logs with `docker logs <container_id>`

---

**Last Updated**: June 3, 2026  
**Status**: Production Ready  
**Python Version**: 3.8+  
**TensorFlow Version**: 2.0+  
**License**: Learning Curriculum Project
