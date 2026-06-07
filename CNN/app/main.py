import os
import time
import tensorflow as tf #CNN model building and training
#For Documentation refer https://keras.io/api/
from tensorflow.keras.preprocessing.image import ImageDataGenerator # for image augmentation
from app.const import MODEL_SAVE_PATH, SINGLE_PREDICTION_FOLDER, TEST_FOLDER, TRAIN_FOLDER

import numpy as np # for numerical operations
from tensorflow.keras.preprocessing import image # for image processing

def check_dependencies():
    print("checking dependency...")

    if tf.__version__ < "2.0":
        print("TensorFlow version is too old. Please upgrade to TensorFlow 2.0 or higher.")
        return
    print("TensorFlow version is compatible.")

    #check files are present in the dataset folder
    if not os.path.exists(TEST_FOLDER):
        print(f"Test folder not found at {TEST_FOLDER}. Please check the dataset path.")
        return

    if not os.path.exists(TRAIN_FOLDER):
        print(f"Train folder not found at {TRAIN_FOLDER}. Please check the dataset path.")
        return
    
    if not os.path.exists(SINGLE_PREDICTION_FOLDER):
        print(f"Single prediction folder not found at {SINGLE_PREDICTION_FOLDER}. Please check the dataset path.")
        return
    
        print("All required folders are present. Proceeding with model training...")

def image_augmentation():
    print("Setting up image augmentation...")
    datagen = ImageDataGenerator(
        rescale=1./255, # Rescale pixel values to [0, 1] i.e., normalize the images
        shear_range=0.2, # Agumentation by shearing the images
        zoom_range=0.2, # Augmentation by zooming the images
        horizontal_flip=True # Augmentation by flipping the images horizontally
    )
    return datagen

def build_cnn_model():
    time.sleep(5) # Sleep for 5 seconds to allow the user to read the message about starting model training
    #step1: Image Augmentation and Data Preparation for training and test sets
    #step1.1: Image Augmentation for training set
    train_datagen =image_augmentation()
    train_set = train_datagen.flow_from_directory(
        TRAIN_FOLDER ,
        target_size=(64, 64), # Resize images to 64x64 pixels 
        batch_size=32, # Number of images to be processed in a batch
        class_mode='binary' # Binary classification (e.g., cat vs dog)
    )

    #step1.2: Data Preparation for test set (No augmentation, only rescaling)
    test_datagen = ImageDataGenerator(rescale=1./255) # Only rescaling for test set, no augmentation
    test_set = test_datagen.flow_from_directory(
        TEST_FOLDER, 
        target_size=(64, 64), 
        batch_size=32,
        class_mode='binary'
    )

    #Step2: Building the CNN model  
    cnn_model = tf.keras.models.Sequential() # Initialize a sequential model

    #Convulutional layer 1
    #step2.1: Adding Convolutional Layer
    cnn_model.add(tf.keras.layers.Conv2D(filters=32, kernel_size=3,strides=1, activation='relu', input_shape=(64, 64, 3))) # Convolutional layer with 32 filters, kernel size of 3x3, ReLU activation function, and input shape of 64x64 pixels with 3 color channels (RGB)
    #step2.2: Adding Max Pooling Layer
    cnn_model.add(tf.keras.layers.MaxPooling2D(pool_size=2, strides=2)) # Max pooling layer with pool size of 2x2 and stride of 2

    #Convulutional layer 2. 
    #Why 2 convolutional layers? Because the first convolutional layer will learn low-level features (like edges and textures), while the second convolutional layer can learn more complex features (like shapes and patterns) by building on top of the features learned by the first layer.
    cnn_model.add(tf.keras.layers.Conv2D(filters=32, kernel_size=3,strides=1, activation='relu')) # Convolutional layer with 32 filters, kernel size of 3x3, ReLU activation function
    cnn_model.add(tf.keras.layers.MaxPooling2D(pool_size=2, strides=2)) # Max pooling layer with pool size of 2x2 and stride of 2  
    
    #step2.3: Adding Flattening Layer
    cnn_model.add(tf.keras.layers.Flatten()) # Flattening layer to convert the 2D feature maps into a 1D feature vector for input to the fully connected layers

    #step2.4: Adding Fully Connected Layer
    cnn_model.add(tf.keras.layers.Dense(units=128, activation='relu')) # Fully connected layer with 128 units and ReLU activation function to learn complex patterns in the data and make predictions based on the features extracted by the convolutional layers

    #step2.5: Adding Output Layer
    cnn_model.add(tf.keras.layers.Dense(units=1, activation='sigmoid')) # Output layer with 1 unit and sigmoid activation function for binary classification

    #Step3: Compiling the CNN model
    cnn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy']) # Compile the model with Adam optimizer, binary cross-entropy loss function, and accuracy metric  

    #Step4: Training and Evaluating the CNN model
    #Why validation is nedded? Validation is needed to monitor the model's performance on unseen data during training. It helps to detect overfitting (when the model performs well on training data but poorly on test data) and allows us to tune hyperparameters for better generalization.
    #start time for training the model
    start_time = time.time()
    cnn_model.fit(x=train_set, epochs=25, validation_data=test_set)  # Train the model for 25 epochs using the training set and validate it using the test set
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds.") # Print the time taken for training the model
    
    #Step5: Saving the trained model
    cnn_model.save(MODEL_SAVE_PATH)

    training_set_class_indices = train_set.class_indices # Get the class indices from the training set
    print(f"Class indices: {training_set_class_indices}") # Print the class indices to understand the mapping of class labels to indices (e.g., {'cats': 0, 'dogs': 1}) 
    return cnn_model

#Step6: Making a single prediction using the trained model
def predict_single_image(cnn_model, image_path):
    #Step6: Making a single prediction using the trained model
    if image_path:
        test_image = image.load_img(image_path, target_size=(64, 64))
    else:
        return None
    test_image = image.img_to_array(test_image)
    test_image = np.expand_dims(test_image, axis=0)
    result = cnn_model.predict(test_image)
    return result


def start():
    #sleep(120) # Sleep for 5 seconds to allow the user to read the starting message
    print("Starting the CNN model training...")
    check_dependencies()
    #check if the model is already trained and saved, if yes then skip the training and directly go to prediction
    if os.path.exists(MODEL_SAVE_PATH):
        print("Model already exists. Skipping training and going to prediction...")
        # Load the pre-trained model
        cnn_model = tf.keras.models.load_model(MODEL_SAVE_PATH)
    else:
        cnn_model = build_cnn_model()

    #Read the singleprediction foolder and get list of images in the folder and make prediction for each image'
    for filename in os.listdir(SINGLE_PREDICTION_FOLDER):
        if filename.endswith(".jpg") or filename.endswith(".png"):
            print(f"Making prediction for image: {filename}")
            result = predict_single_image(cnn_model = cnn_model, image_path=os.path.join(SINGLE_PREDICTION_FOLDER, filename))
            if result is not None and result[0][0] == 1:                
                print(f"The predicted class for the input image is: dog")    
            else:
                print(f"The predicted class for the input image is: cat")   
        else:
            print(f"Skipping file: {filename} as it is not an image.")
            continue
 


#start the application or Entry point of the application
if __name__ == "__main__":
    start()