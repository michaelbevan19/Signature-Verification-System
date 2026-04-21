from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2

app = Flask(__name__)

# Load the trained model
model = tf.keras.models.load_model("largesignature_model.h5")

def preprocess_image(image):
    try:
        image_bytes = image.read()
        img_array = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise ValueError("Could not decode image. Make sure it's a valid image file.")

        img = cv2.resize(img, (128, 128))
        _, img = cv2.threshold(img, 130, 255, cv2.THRESH_BINARY)

        img = img / 255.0
        img = img.reshape(1, 128, 128, 1)
        return img
    except Exception as e:
        raise RuntimeError(f"Error during image preprocessing: {str(e)}")

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    error = None

    if request.method == "POST":
        try:
            if "file" not in request.files:
                raise ValueError("No file uploaded.")

            file = request.files["file"]
            if file.filename == "":
                raise ValueError("No file selected.")

            print("File received:", file.filename)

            img = preprocess_image(file)
            print("Image shape after preprocessing:", img.shape)

            prediction = model.predict(img)[0][0]
            print("Raw prediction value:", prediction)

            result = "Forgery" if prediction > 0.5 else "Original"
            confidence = round((prediction if prediction > 0.5 else 1 - prediction) * 100, 2)

        except Exception as e:
            error = str(e)
            print("Error:", error)

    return render_template("index.html", result=result, confidence=confidence, error=error)

if __name__ == "__main__":
    app.run(debug=True)
