from flask import Flask, request, render_template_string
from predict_resnet50_safe_v3 import predict_image
import os

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/")
def home():
    return "🐄 Cattle Breed Prediction API is running! Use /upload to test."

@app.route("/upload", methods=["GET"])
def upload_page():
    html = """
    <h2>Upload an image to predict cattle breed</h2>
    <form action="/predict" method="post" enctype="multipart/form-data">
      <input type="file" name="image" accept="image/*" required>
      <br><br>
      <input type="submit" value="Predict">
    </form>
    """
    return render_template_string(html)

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get('image')
    if not file or file.filename == "":
        return "No image provided", 400

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    breed, confidence = predict_image(path)
    os.remove(path)

    return f"<h3>Breed: {breed}</h3><h4>Confidence: {confidence:.2f}</h4>"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
