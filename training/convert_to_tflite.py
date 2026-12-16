
import tensorflow as tf
import os

MODEL_PATH = "models/multicrop_model.keras"
OUTPUT_PATH = "models/multicrop_model.tflite"

print("Loading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Converting model to TensorFlow Lite...")

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Reduce model size using dynamic-range quantization
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

os.makedirs("models", exist_ok=True)

with open(OUTPUT_PATH, "wb") as file:
    file.write(tflite_model)

print("Conversion completed!")
print("Saved to:", OUTPUT_PATH)
print("Model size:", round(len(tflite_model) / (1024 * 1024), 2), "MB")
