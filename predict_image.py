import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load your trained model
model = tf.keras.models.load_model("garbage_detection_mobilenet.h5")

# Path to the image you want to test
img_path = "sample1.jpg"   # 👈 change this to your image file path
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Make prediction
prediction = model.predict(img_array)[0][0]

if prediction > 0.5:
    print("🗑️ Garbage Detected")
else:
    print("✅ Clean Area Detected")

print(f"Confidence: {prediction:.4f}")
