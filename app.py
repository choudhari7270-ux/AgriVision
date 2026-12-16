
import os

# Limit resource usage
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "1"

from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import tempfile

app = Flask(__name__)

IMAGE_SIZE = (128, 128)

# TensorFlow Lite model
interpreter = None
input_details = None
output_details = None


def get_model():
    global interpreter, input_details, output_details

    if interpreter is None:
        interpreter = tf.lite.Interpreter(
            model_path="models/multicrop_model.tflite",
            num_threads=1
        )

        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

    return interpreter


# Classes must remain in the exact training order
CLASS_INFO = {
    "Pepper__bell___Bacterial_spot": ("Pepper", "Bacterial Spot"),
    "Pepper__bell___healthy": ("Pepper", "Healthy"),
    "Potato___Early_blight": ("Potato", "Early Blight"),
    "Potato___Late_blight": ("Potato", "Late Blight"),
    "Potato___healthy": ("Potato", "Healthy"),
    "Tomato_Bacterial_spot": ("Tomato", "Bacterial Spot"),
    "Tomato_Early_blight": ("Tomato", "Early Blight"),
    "Tomato_Late_blight": ("Tomato", "Late Blight"),
    "Tomato_Leaf_Mold": ("Tomato", "Leaf Mold"),
    "Tomato_Septoria_leaf_spot": ("Tomato", "Septoria Leaf Spot"),
    "Tomato_Spider_mites_Two_spotted_spider_mite": ("Tomato", "Spider Mites"),
    "Tomato__Target_Spot": ("Tomato", "Target Spot"),
    "Tomato__Tomato_YellowLeaf__Curl_Virus": ("Tomato", "Tomato Yellow Leaf Curl Virus"),
    "Tomato__Tomato_mosaic_virus": ("Tomato", "Tomato Mosaic Virus"),
    "Tomato_healthy": ("Tomato", "Healthy")
}


# Information about all 15 predicted categories
DISEASE_DETAILS = {

    "Pepper__bell___Bacterial_spot": {
        "about": "Bacterial Spot is a bacterial disease that affects pepper leaves and fruits. It can reduce plant health and crop quality.",
        "symptoms": "Small dark, water-soaked spots on leaves, sometimes surrounded by yellow areas.",
        "prevention": "Use healthy seeds, avoid overhead watering, maintain good plant spacing and remove infected plant debris."
    },

    "Pepper__bell___healthy": {
        "about": "The uploaded image is classified as a healthy pepper leaf. Healthy leaves generally show normal green colour and development.",
        "symptoms": "No obvious disease spots or unusual leaf discoloration are indicated by this category.",
        "prevention": "Continue suitable watering, provide adequate sunlight and inspect leaves regularly."
    },

    "Potato___Early_blight": {
        "about": "Potato Early Blight is a fungal disease commonly associated with Alternaria species. It often affects older leaves first.",
        "symptoms": "Brown leaf spots that may develop concentric, ring-like patterns and yellowing around affected areas.",
        "prevention": "Maintain good airflow, avoid prolonged leaf wetness and remove infected plant debris."
    },

    "Potato___Late_blight": {
        "about": "Potato Late Blight is a serious plant disease caused by Phytophthora infestans. It can spread rapidly in cool and wet conditions.",
        "symptoms": "Irregular dark patches on leaves, sometimes with pale growth around affected areas in humid conditions.",
        "prevention": "Use healthy planting material, monitor crops regularly and follow local agricultural guidance."
    },

    "Potato___healthy": {
        "about": "The uploaded image is classified as a healthy potato leaf, indicating normal leaf development in the model's prediction.",
        "symptoms": "No obvious disease spots or unusual discoloration are indicated by this category.",
        "prevention": "Maintain suitable irrigation, soil nutrition and regular crop inspection."
    },

    "Tomato_Bacterial_spot": {
        "about": "Tomato Bacterial Spot is a bacterial disease that affects tomato leaves, stems and fruits.",
        "symptoms": "Small dark spots on leaves, sometimes surrounded by yellow areas.",
        "prevention": "Use disease-free seeds, avoid handling wet plants and maintain garden hygiene."
    },

    "Tomato_Early_blight": {
        "about": "Tomato Early Blight is a fungal disease commonly caused by Alternaria species. It often begins on older leaves.",
        "symptoms": "Brown spots with concentric rings, sometimes accompanied by yellowing around the affected areas.",
        "prevention": "Maintain good airflow, avoid wetting leaves during watering and remove infected plant debris."
    },

    "Tomato_Late_blight": {
        "about": "Tomato Late Blight is a serious disease caused by Phytophthora infestans. It can spread quickly during cool, wet weather.",
        "symptoms": "Irregular dark patches on leaves that may expand under humid conditions.",
        "prevention": "Monitor plants regularly, avoid prolonged leaf wetness and seek local agricultural guidance."
    },

    "Tomato_Leaf_Mold": {
        "about": "Tomato Leaf Mold is a fungal disease associated with Passalora fulva. It commonly develops under humid growing conditions.",
        "symptoms": "Pale yellow patches on upper leaf surfaces and olive-green or brown growth underneath.",
        "prevention": "Improve ventilation, reduce excess humidity and avoid overcrowding plants."
    },

    "Tomato_Septoria_leaf_spot": {
        "about": "Septoria Leaf Spot is a fungal disease caused by Septoria lycopersici. It commonly affects tomato foliage.",
        "symptoms": "Small circular spots with light centres and darker edges, often appearing on older leaves.",
        "prevention": "Remove infected plant debris, avoid overhead watering and maintain suitable plant spacing."
    },

    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "about": "Spider Mites are tiny pests that feed on plant cells and can affect tomato leaf health.",
        "symptoms": "Fine pale speckling, yellowing and sometimes delicate webbing on leaves.",
        "prevention": "Inspect the undersides of leaves regularly and use locally recommended pest-management methods."
    },

    "Tomato__Target_Spot": {
        "about": "Tomato Target Spot is a fungal disease caused by Corynespora cassiicola.",
        "symptoms": "Brown circular lesions that may show concentric rings on leaves.",
        "prevention": "Improve airflow, avoid prolonged leaf wetness and remove infected plant material."
    },

    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "about": "Tomato Yellow Leaf Curl Virus is a viral disease commonly spread by whiteflies. It can affect plant growth and fruit production.",
        "symptoms": "Yellowing, upward curling of leaves and reduced plant growth.",
        "prevention": "Monitor whiteflies, use healthy seedlings and follow locally recommended pest-management practices."
    },

    "Tomato__Tomato_mosaic_virus": {
        "about": "Tomato Mosaic Virus is a viral disease that can affect tomato growth and leaf development.",
        "symptoms": "Mottled light and dark green leaf patterns, sometimes with distorted leaves.",
        "prevention": "Use healthy seeds and seedlings, clean gardening tools and follow local agricultural guidance."
    },

    "Tomato_healthy": {
        "about": "The uploaded image is classified as a healthy tomato leaf. The model has identified it as belonging to the healthy category.",
        "symptoms": "No obvious disease spots or unusual discoloration are indicated by this category.",
        "prevention": "Continue suitable watering, provide adequate sunlight and inspect plants regularly."
    }
}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/disease-info")
def disease_info():
    return render_template("disease_info.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "leaf_image" not in request.files:
        return render_template(
            "index.html",
            error="Please select a leaf image."
        )

    uploaded_file = request.files["leaf_image"]

    if uploaded_file.filename == "":
        return render_template(
            "index.html",
            error="Please select an image."
        )

    temp_path = None

    try:
        # Save uploaded image temporarily
        with tempfile.NamedTemporaryFile(
            suffix=".jpg",
            delete=False
        ) as temp_file:
            temp_path = temp_file.name
            uploaded_file.save(temp_path)

        # Prepare image
        image = Image.open(temp_path).convert("RGB")
        image = image.resize(IMAGE_SIZE)

        image_array = np.array(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        # Get TensorFlow Lite interpreter
        current_model = get_model()

        # Run prediction
        current_model.set_tensor(
            input_details[0]["index"],
            image_array
        )

        current_model.invoke()

        predictions = current_model.get_tensor(
            output_details[0]["index"]
        )

        predicted_index = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_index]) * 100

        # Get predicted class
        predicted_class = list(CLASS_INFO.keys())[predicted_index]

        crop_name, disease_name = CLASS_INFO[predicted_class]

        # Get matching disease information
        details = DISEASE_DETAILS[predicted_class]

        return render_template(
            "result.html",
            crop_name=crop_name,
            disease_name=disease_name,
            confidence=round(confidence, 2),
            details=details
        )

    except Exception:
        app.logger.exception("Image prediction failed")

        return render_template(
            "index.html",
            error="Unable to analyse this image. Please try another clear leaf image."
        )

    finally:
        # Delete temporary uploaded image
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    app.run(debug=True, port=5002)
