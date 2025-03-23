import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras import datasets, layers, models
from tensorflow.keras import Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import regularizers
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
import yaml
import numpy as np


def read_yaml(filename):
    with open(filename) as f:
        config =yaml.safe_load(f)
    return config

def create_model(n_layers = 3, filter_size = 32):
    num_classes = 10
    #Create the model
    model = Sequential()
    # Add an Input layer
    model.add(Input(shape=(32, 32, 3)))

    for i in range(n_layers):

    #Adding the First Convolutional Layer
        model.add(layers.Conv2D(filter_size, (3,3), padding='same', activation='relu'))
        # Adding Batch Normalization
        # BatchNormalization: This layer normalizes the input to each layer. It helps the model train faster and prevents overfitting.
        model.add(layers.BatchNormalization())
        # Adding a Second Convolutional Layer
        model.add(layers.Conv2D(filter_size, (3,3), padding='same', activation='relu'))
        model.add(layers.BatchNormalization())
        # MaxPooling2D: This layer reduces the size of the image. It looks at small groups of pixels (2x2 here) and keeps the largest value in each group. 
        model.add(layers.MaxPooling2D(pool_size=(2,2)))
        #Dropout: This is a regularization technique that helps prevent overfitting.
        #30% of the neurons will be turned off during training.
        model.add(layers.Dropout(0.3))

    #Flatten: This layer converts the 2D feature maps into a 1D vector. 
    model.add(layers.Flatten())
    #Adding a Fully Connected Layer (Dense Layer)
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.5))

    # Output Layer
    #Dense(num_classes): This is the output layer. num_classes is set to 10 
    #activation='softmax': Softmax is used in the output layer for multi-class classification.
    model.add(layers.Dense(num_classes, activation='softmax'))

    model.summary()

    return model

if __name__ == '__main__':

    config = read_yaml('params.yaml')
    n_layers = config["model_train_tune"]["n_layers"]
    filters = config["model_train_tune"]["filters"]

    X_train  = np.load('cifar_train_images.npy')
    y_train  = np.load('cifar_train_labels.npy')
    X_val  = np.load('cifar_val_images.npy')
    y_val  = np.load('cifar_val_labels.npy')

    best_model = None
    best_nl = None
    best_f = None
    best_val_performance = 0

    for nl in n_layers:
        for f in filters:
            model = create_model(nl,f)
            model.compile(optimizer='adam', 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])
            history = model.fit(
                X_train,              # Training images
                y_train,              # Training labels
                batch_size=64,        # Batch size for training
                epochs=20,           # Number of epochs
                validation_data=(X_val, y_val)  # Validation images and labels
            )

            val_perf = history.history['val_accuracy'][-1]

            if val_perf > best_val_performance:
                best_model = model
                best_nl = nl
                best_f = f
                best_val_performance = val_perf
    
    print(f"The best set: num_layers:{best_nl}, filter_size:{best_f}, best validation performance:{best_val_performance:.2f}")

    best_model.save('best_model.h5')


            

