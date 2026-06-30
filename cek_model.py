from tensorflow.keras.models import load_model

try:
    model = load_model(
        "cnn_daun_singkong.h5",
        compile=False
    )

    print("MODEL BERHASIL DIBUKA")
    model.summary()

except Exception as e:
    print("ERROR:")
    print(e)
