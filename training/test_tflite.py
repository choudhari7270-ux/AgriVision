
import tensorflow as tf
import numpy as np

MODEL_PATH = "models/multicrop_model.tflite"

print("Loading TensorFlow Lite model...")

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Input shape:", input_details[0]["shape"])
print("Output shape:", output_details[0]["shape"])

# Test with a sample input
sample_image = np.zeros((1, 128, 128, 3), dtype=np.float32)

interpreter.set_tensor(input_details[0]["index"], sample_image)
interpreter.invoke()

prediction = interpreter.get_tensor(output_details[0]["index"])

print("Prediction output shape:", prediction.shape)
print("TFLite model test successful!")
