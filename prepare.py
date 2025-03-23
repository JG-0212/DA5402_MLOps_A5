#importing third party libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
import numpy as np

#importing custom libraries
from data_setup import read_yaml

#function to import a dataframe
def import_df(filepath):
    return pd.read_csv(filepath)

#function to normalize the image data
def pre_process(data):
    data = data.astype('float32') / 255
    data = data.reshape(-1, 32, 32, 3)
    return data  # Normalize to range [0, 1]

#function to one-hot encode the labels
def to_cat(data):
    return to_categorical(data, num_classes=10)


if __name__ == '__main__':
    
    #get the configuration from the .yaml file
    config = read_yaml('params.yaml')
    seed = config["base"]["random_seed"]
    val_size = config["prepare"]["val_size"]
    test_size = config["prepare"]["test_size"]

    df = import_df('cifar_data.csv')

    #split data to valid and test partition
    X, y = np.array(df.iloc[:, :-1]), np.array(df.iloc[:, -1])
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size+test_size, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_val, y_val, test_size=test_size/(val_size+test_size), stratify=y_val, random_state=seed)

    #preprocess the data
    X_train = pre_process(X_train)
    X_test = pre_process(X_test)
    X_val = pre_process(X_val)

    y_train = y_train.flatten()
    y_val = y_val.flatten()
    y_test = y_test.flatten()

    y_train = to_cat(y_train)
    y_test = to_cat(y_test)
    y_val = to_cat(y_val)

    #logging to check if the processes are executed as expected
    print(f"train images :{X_train.shape}, train labels: {y_train.shape}")
    print(f"val images :{X_val.shape}, val labels: {y_val.shape}")
    print(f"test images :{X_test.shape}, train labels: {y_test.shape}")

    #saving the partitions for the pipeline
    np.save('cifar_train_images.npy', X_train)
    np.save('cifar_val_images.npy', X_val)
    np.save('cifar_test_images.npy', X_test)
    np.save('cifar_train_labels.npy', y_train)
    np.save('cifar_val_labels.npy', y_val)
    np.save('cifar_test_labels.npy', y_test)
