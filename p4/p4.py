import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

LABEL_MAP = {}
REVERSE_LABEL_MAP = {}

def load_images_from_folder(folder, image_size=(64, 64)):
    global LABEL_MAP, REVERSE_LABEL_MAP
    X = []
    y =[]
    labels = [d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d)) and not d.startswith('.')]
    labels.sort()  # keep deterministic ordering
    print("Labels found: ", labels)
    
    LABEL_MAP = {label: idx for idx, label in enumerate(labels)}
    REVERSE_LABEL_MAP = {idx: label for label, idx in LABEL_MAP.items()}

    for label in labels:
        label_folder = os.path.join(folder, label)
        for filename in os.listdir(label_folder):
            img_path = os.path.join(label_folder, filename)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, image_size)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # converts to gray scale
                X.append(gray)
                y.append(LABEL_MAP[label])
    X = np.array(X) # shape (n_samples, height, width)
    y = np.array(y)

    return X, y


def plot_confusion(y_true, y_pred, label_names, normalize=False, figsize=(6,6), cmap=None, save_path=None):

    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        # row-wise normalize so each true-class sums to 1
        with np.errstate(all='ignore'):
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            cm_to_plot = np.nan_to_num(cm_norm)  # replace nan with 0 (occurs if a class has 0 samples)
    else:
        cm_to_plot = cm

    disp = ConfusionMatrixDisplay(confusion_matrix=cm_to_plot, display_labels=label_names)
    fig, ax = plt.subplots(figsize=figsize)
    disp.plot(ax=ax, cmap=cmap, values_format='.2f' if normalize else 'd', colorbar=True)
    plt.title("Confusion matrix (normalized)" if normalize else "Confusion matrix (counts)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def main():
    folder_path = "rad_vs_okay"  # adjust if necessary
    X, y = load_images_from_folder(folder_path)
    if len(X) == 0:
        raise RuntimeError("No images found in folder. Check path and that images are readable.")

    print(f"Loaded {len(X)} images with shape {X[0].shape}.")
    print(f"y has length: {len(y)}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42, stratify=y)

    # Normalize datasets by converting image arrays to float32 and scaling pixel values to [0, 1]
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0

    # Adds channel dimension expected by neural network
    X_train = np.expand_dims(X_train, axis=-1) # shape (n_samples, height, width, 1)
    X_test = np.expand_dims(X_test, axis=-1)

    # one-hot encode the labels
    y_train_cat = to_categorical(y_train)
    y_test_cat = to_categorical(y_test)

    print(f"final X shape: {X_train[0].shape}")

    num_classifications = y_test_cat.shape[1]
    print(f"num_classification {num_classifications}")

    # Build model
    model = Sequential([
        Conv2D(8, kernel_size=(3, 3), activation='relu', input_shape=(64,64,1)),
        MaxPooling2D(pool_size=(2, 2)),
        # Conv2D(16, kernel_size=(3, 3), activation='relu'),
        # MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(16, activation='relu'),
        Dense(num_classifications, activation = 'softmax') # softmax is used for probablistic distribution across two or more classes with one-hot encoding
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Train — add epochs/batch_size as needed
    model.fit(X_train, y_train_cat, validation_data=(X_test, y_test_cat), epochs=2, batch_size=32)

    test_loss, test_accuracy = model.evaluate(X_test, y_test_cat)
    print(f"Test Accuracy: {test_accuracy:.4f}  Test Loss: {test_loss:.4f}")

    predictions_prob = model.predict(X_test)        # shape (n_samples, n_classes)
    predictions = np.argmax(predictions_prob, axis=1)
    y_true = y_test  # integer labels

    # Prepare label names in correct order
    label_names = [REVERSE_LABEL_MAP[i] for i in range(len(REVERSE_LABEL_MAP))]

    # Print classification report (precision, recall, f1)
    print("Classification report:")
    print(classification_report(y_true, predictions, target_names=label_names, digits=4))

    # Plot confusion matrix (counts)
    plot_confusion(y_true, predictions, label_names, normalize=False, figsize=(6,6), cmap='Blues', save_path='confusion_counts.png')


    # Show a quick grid of predictions (first 25)
    plt.figure(figsize=(8,8))
    for i in range(min(25, X_test.shape[0])):
        plt.subplot(5,5,i+1)
        plt.imshow(X_test[i].reshape(64,64), cmap='gray')
        pred_label = REVERSE_LABEL_MAP[int(predictions[i])]
        true_label = REVERSE_LABEL_MAP[int(y_true[i])]
        title = f"P:{pred_label}\nT:{true_label}"
        plt.title(title, fontsize=8)
        plt.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()