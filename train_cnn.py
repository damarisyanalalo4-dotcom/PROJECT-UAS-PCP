import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
from PIL import Image
import random

# ==================================================
# PATH DATASET
# ==================================================
dataset_path = r"C:\Users\User\Downloads\archive\data"
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

# ==================================================
# CEK JUMLAH GAMBAR PER KELAS
# ==================================================
print("\n=== JUMLAH GAMBAR PER KELAS ===")
class_counts = []

for folder in sorted(os.listdir(dataset_path)):
    folder_path = os.path.join(dataset_path, folder)
    if os.path.isdir(folder_path):
        jumlah = len([f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))])
        print(f"{folder} : {jumlah} gambar")
        class_counts.append((folder, jumlah))

df_counts = pd.DataFrame(class_counts, columns=["kelas", "jumlah"])
df_counts.to_csv(os.path.join(output_dir, "jumlah_gambar_per_kelas.csv"), index=False)

# ==================================================
# GRAFIK DISTRIBUSI KELAS
# ==================================================
plt.figure(figsize=(10, 6))
sns.barplot(data=df_counts, x="kelas", y="jumlah", palette="viridis")
plt.xticks(rotation=45, ha="right")
plt.title("Distribusi Kelas Dataset")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "distribusi_kelas.png"), dpi=300)
plt.close()

# ==================================================
# CONTOH CITRA TIAP KELAS  ← BAGIAN BARU
# ==================================================
print("\n=== CONTOH CITRA TIAP KELAS ===")
fig, axes = plt.subplots(1, len(df_counts), figsize=(20, 4))
fig.suptitle("Contoh Citra Tiap Kelas", fontsize=16, fontweight='bold')

for i, row in df_counts.iterrows():
    class_folder = os.path.join(dataset_path, row["kelas"])
    all_images = [f for f in os.listdir(class_folder)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
    random.seed(42)  # seed agar hasil konsisten setiap run
    sample_img = random.choice(all_images)
    img = Image.open(os.path.join(class_folder, sample_img))

    label = row["kelas"].replace("Cassava___", "").replace("_", " ").title()
    axes[i].imshow(img)
    axes[i].set_title(label, fontsize=10, fontweight='bold')
    axes[i].axis("off")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "contoh_citra_tiap_kelas.png"), dpi=300, bbox_inches='tight')
plt.close()
print("Contoh citra tiap kelas berhasil disimpan.")

# ==================================================
# DATA AUGMENTATION
# ==================================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.20,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.20
)

# ==================================================
# TRAINING DATA
# ==================================================
train_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training',
    shuffle=True,
    seed=42
)

# ==================================================
# VALIDATION DATA
# ==================================================
test_generator = test_datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# ==================================================
# TAMPILKAN LABEL
# ==================================================
print("\n=== LABEL KELAS ===")
print(train_generator.class_indices)

with open(os.path.join(output_dir, "label_kelas.txt"), "w", encoding="utf-8") as f:
    for k, v in train_generator.class_indices.items():
        f.write(f"{k} : {v}\n")

# ==================================================
# MODEL CNN
# ==================================================
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    MaxPooling2D(pool_size=(2,2)),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(pool_size=(2,2)),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(pool_size=(2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(5, activation='softmax')
])

# ==================================================
# COMPILE MODEL
# ==================================================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ==================================================
# ARSITEKTUR MODEL
# ==================================================
print("\n=== ARSITEKTUR CNN ===")
model.summary()

with open(os.path.join(output_dir, "arsitektur_cnn.txt"), "w", encoding="utf-8") as f:
    model.summary(print_fn=lambda x: f.write(x + "\n"))

# ==================================================
# TRAINING MODEL
# ==================================================
history = model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=10
)

# ==================================================
# GRAFIK ACCURACY
# ==================================================
plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "accuracy.png"), dpi=300)
plt.close()

# ==================================================
# GRAFIK LOSS
# ==================================================
plt.figure(figsize=(8,5))
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "loss.png"), dpi=300)
plt.close()

# ==================================================
# EVALUASI MODEL
# ==================================================
loss, accuracy = model.evaluate(test_generator, verbose=1)

print("\n=== HASIL EVALUASI ===")
print("Accuracy :", accuracy)
print("Loss :", loss)

# ==================================================
# PREDIKSI
# ==================================================
predictions = model.predict(test_generator)
y_pred = np.argmax(predictions, axis=1)
y_true = test_generator.classes

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

hasil = pd.DataFrame([{
    "accuracy": acc,
    "precision_macro": prec,
    "recall_macro": rec,
    "f1_macro": f1
}])
hasil.to_csv(os.path.join(output_dir, "hasil_evaluasi.csv"), index=False)

with open(os.path.join(output_dir, "ringkasan_metrik.txt"), "w", encoding="utf-8") as f:
    f.write(f"Accuracy: {acc:.4f}\n")
    f.write(f"Precision: {prec:.4f}\n")
    f.write(f"Recall: {rec:.4f}\n")
    f.write(f"F1-score: {f1:.4f}\n")

# ==================================================
# CONFUSION MATRIX
# ==================================================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=list(train_generator.class_indices.keys()),
            yticklabels=list(train_generator.class_indices.keys()))
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=300)
plt.close()

# ==================================================
# CLASSIFICATION REPORT
# ==================================================
report = classification_report(
    y_true,
    y_pred,
    target_names=list(train_generator.class_indices.keys()),
    zero_division=0
)

print("\n=== CLASSIFICATION REPORT ===")
print(report)

with open(os.path.join(output_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
    f.write(report)

# ==================================================
# SIMPAN MODEL
# ==================================================
model.save(os.path.join(output_dir, "cnn_daun_singkong.h5"))

print("\nModel berhasil disimpan di folder output.")
print("\n=== SEMUA OUTPUT TERSIMPAN DI FOLDER output/ ===")
print("  - jumlah_gambar_per_kelas.csv")
print("  - distribusi_kelas.png")
print("  - contoh_citra_tiap_kelas.png   ← BARU")
print("  - label_kelas.txt")
print("  - arsitektur_cnn.txt")
print("  - accuracy.png")
print("  - loss.png")
print("  - hasil_evaluasi.csv")
print("  - ringkasan_metrik.txt")
print("  - confusion_matrix.png")
print("  - classification_report.txt")
print("  - cnn_daun_singkong.h5")
