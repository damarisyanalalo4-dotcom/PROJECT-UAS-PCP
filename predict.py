import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

# ==========================
# LOAD MODEL
# ==========================

print("Loading model...")

model = load_model(r"cnn_daun_singkong.h5")

# ==========================
# LABEL KELAS
# ==========================

classes = [
    "Bacterial Blight",
    "Brown Streak Disease",
    "Green Mottle",
    "Healthy",
    "Mosaic Disease"
]

# ==========================
# GAMBAR YANG AKAN DIPREDIKSI
# ==========================

img_path = "new.png"

# tampilkan gambar asli
img_display = plt.imread(img_path)

plt.imshow(img_display)
plt.axis("off")
plt.title("Gambar Daun Singkong")
plt.show()

# ==========================
# PREPROCESSING
# ==========================

img = image.load_img(
    img_path,
    target_size=(224,224)
)

img_array = image.img_to_array(img)

# normalisasi
img_array = img_array / 255.0

# ubah bentuk menjadi batch
img_array = np.expand_dims(
    img_array,
    axis=0
)

# ==========================
# PREDIKSI
# ==========================

prediction = model.predict(img_array)

predicted_class = np.argmax(prediction)

confidence = np.max(prediction)

# ==========================
# HASIL
# ==========================

print("\n==========================")
print("HASIL DETEKSI DAUN")
print("==========================")

print(
    "Kelas Prediksi :",
    classes[predicted_class]
)

print(
    "Confidence :",
    round(confidence*100,2),
    "%"
)

print("\nProbabilitas Tiap Kelas:")

for i, cls in enumerate(classes):
    print(
        f"{cls:25s} : {prediction[0][i]*100:.2f}%"
    )
