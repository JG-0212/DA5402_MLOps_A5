from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix
import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns



class_labels = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

def model_loader():
    model = load_model("best_model.h5")
    return model

def give_report(model, X_test, y_test):
    # Predict the test set using your trained model
    y_pred = model.predict(X_test)  # Returns probabilities
    y_pred_classes = np.argmax(y_pred, axis=1)  # Convert to class labels
    y_true_classes = np.argmax(y_test, axis=1)  # True class labels

    # Compute metrics
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    
    # Calculate class-wise accuracy
    class_accuracies = {}
    for i in range(cm.shape[0]):
        class_accuracies[i] = cm[i, i] / np.sum(cm[i, :])  # Diagonal (correct predictions) / Row sum (total samples in that class)

    # Save class-wise accuracies to a JSON file
    with open('classwise_accuracy.json', 'w') as json_file:
        json.dump(class_accuracies, json_file, indent=4)

    # Print class-wise accuracy (can be viewed as a table in DVC)
    print("Class-wise accuracy:")
    for class_id, accuracy in class_accuracies.items():
        print(f"Class {class_labels[class_id]}:{accuracy:.4f}")

    # Generate and save confusion matrix plot
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=np.arange(10), yticklabels=np.arange(10))
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')  # Save the confusion matrix plot as an image
    plt.close()

if __name__ == '__main__':
    model = model_loader()
    X_test = np.load('cifar_test_images.npy')
    y_test = np.load('cifar_test_labels.npy')
    give_report(model, X_test, y_test)


