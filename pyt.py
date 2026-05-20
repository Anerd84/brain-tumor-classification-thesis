import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize

import tensorflow as tf
from tensorflow.keras.applications import ResNet50, VGG16, InceptionV3, EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model

# =========================
# 🔧 CONFIGURATION
# =========================

DATASET_PATH = "C:/Users/anerd/Downloads/archive/Training"  # <-- CHANGE THIS
IMG_SIZE = 224
BATCH_SIZE = 32
OUTPUT_DIR = "results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# 📂 DATA LOADING
# =========================

datagen = ImageDataGenerator(
    rescale=1. / 255,
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="training",
    class_mode="categorical",
    shuffle=False
)

val_gen = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="validation",
    class_mode="categorical",
    shuffle=False
)

class_names = list(train_gen.class_indices.keys())
num_classes = len(class_names)


# =========================
# 🧠 FEATURE EXTRACTOR
# =========================

def build_feature_model(base_model):
    x = GlobalAveragePooling2D()(base_model.output)
    return Model(inputs=base_model.input, outputs=x)


models_dict = {
    "ResNet50": build_feature_model(ResNet50(weights='imagenet', include_top=False)),
    "VGG16": build_feature_model(VGG16(weights='imagenet', include_top=False)),
    "InceptionV3": build_feature_model(InceptionV3(weights='imagenet', include_top=False)),
    "EfficientNetB0": build_feature_model(EfficientNetB0(weights='imagenet', include_top=False))
}


# =========================
# 🔍 FEATURE EXTRACTION
# =========================

def extract_features(model, generator):
    features = model.predict(generator, verbose=1)
    labels = generator.classes
    return features, labels


results = {}

# =========================
# 🚀 TRAIN + EVALUATE
# =========================

for model_name, model in models_dict.items():

    print(f"\n🔹 Processing {model_name}...\n")

    X_train, y_train = extract_features(model, train_gen)
    X_val, y_val = extract_features(model, val_gen)

    # PCA
    pca = PCA(n_components=0.99)
    X_train_pca = pca.fit_transform(X_train)
    X_val_pca = pca.transform(X_val)

    # Save PCA variance plot
    plt.figure()
    plt.plot(np.cumsum(pca.explained_variance_ratio_))
    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title(f"{model_name} PCA Variance")
    plt.savefig(f"{OUTPUT_DIR}/{model_name}_PCA_variance.png")
    plt.close()

    # SVM
    svm = SVC(kernel='rbf', probability=True)
    svm.fit(X_train_pca, y_train)

    accuracy = svm.score(X_val_pca, y_val)
    results[model_name] = accuracy

    print(f"{model_name} Accuracy: {accuracy:.4f}")

    # Confusion Matrix
    y_pred = svm.predict(X_val_pca)
    cm = confusion_matrix(y_val, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig(f"{OUTPUT_DIR}/{model_name}_confusion_matrix.png")
    plt.close()

    # ROC Curve
    y_val_bin = label_binarize(y_val, classes=range(num_classes))
    y_score = svm.predict_proba(X_val_pca)

    plt.figure()
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_val_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC={roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], 'k--')
    plt.title(f"{model_name} ROC Curve")
    plt.legend()
    plt.savefig(f"{OUTPUT_DIR}/{model_name}_ROC_curve.png")
    plt.close()

# =========================
# 📊 MODEL COMPARISON
# =========================

plt.figure(figsize=(8, 5))
plt.bar(results.keys(), results.values())
plt.xticks(rotation=45)
plt.ylabel("Accuracy")
plt.title("Model Comparison (PCA + SVM)")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/Model_Comparison.png")
plt.close()

# Save results to CSV
df = pd.DataFrame(list(results.items()), columns=["Model", "Accuracy"])
df.to_csv(f"{OUTPUT_DIR}/model_accuracy_results.csv", index=False)

print("\n✅ All models processed successfully.")
print("📁 Results saved in:", OUTPUT_DIR)
