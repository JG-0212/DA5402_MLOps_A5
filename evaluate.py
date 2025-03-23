#importing third party libraries
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix
import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

#class labels of CIFAR-10 dataset
class_labels = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                'dog', 'frog', 'horse', 'ship', 'truck']

#function to load the best model for evaluation
def model_loader():
    model = load_model("best_model.h5")
    return model

#function to evaluate the model performance on unseen data
def give_report(model, X_test, y_test):
    #predict the test set using your trained model
    y_pred = model.predict(X_test)  
    y_pred_classes = np.argmax(y_pred, axis=1)  
    y_true_classes = np.argmax(y_test, axis=1)  

    #compute metrics
    cm = confusion_matrix(y_true_classes, y_pred_classes)

    #calculate class-wise accuracy
    class_accuracies = {}
    for i in range(cm.shape[0]):
        class_accuracies[class_labels[i]] = cm[i, i] / np.sum(cm[i, :])

    #save class-wise accuracies to a JSON file
    with open('classwise_accuracy.json', 'w') as json_file:
        json.dump(class_accuracies, json_file, indent=4)
        
    #logging to check performance
    print("Class-wise accuracy:")
    for class_id, accuracy in class_accuracies.items():
        print(f"Class {class_labels[class_id]}:{accuracy:.4f}")

    #generate and save confusion matrix plot
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_labels, yticklabels=class_labels)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    #save the confusion matrix plot as an image
    plt.savefig('confusion_matrix.png')
    plt.close()


if __name__ == '__main__':
    model = model_loader()
    X_test = np.load('cifar_test_images.npy')
    y_test = np.load('cifar_test_labels.npy')
    give_report(model, X_test, y_test)
