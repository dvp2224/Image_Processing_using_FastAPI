import uvicorn
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input, decode_predictions
from PIL import Image
import numpy as np
import io

# Initialize FastAPI app
app = FastAPI(title="Image Classifier API",
              description="A simple API to classify images using a pre-trained ResNet50 model.")

# Load the pre-trained ResNet50 model
# This model is pre-trained on the ImageNet dataset
model = ResNet50(weights='imagenet')
model.compile(optimizer='adam', loss='categorical_crossentropy')

@app.get("/")
def read_root():
    """
    Root endpoint to verify the API is running.
    """
    return {"message": "Welcome to the Image Classifier API!"}

@app.post("/predict/")
async def predict_image(file: UploadFile = File(...)):
    """
    Endpoint to predict the class of an uploaded image.
    The image is expected to be a JPEG or PNG file.
    """
    # Check for valid file type
    if not file.content_type.startswith("image/"):
        return JSONResponse(status_code=400, content={"error": "File must be an image"})

    # Read the image file as a stream of bytes
    image_stream = await file.read()
    image = Image.open(io.BytesIO(image_stream))

    # Preprocess the image for the model
    # ResNet50 expects a 224x224 pixel image
    image = image.resize((224, 224))
    image = np.array(image)
    image = preprocess_input(image)
    image = np.expand_dims(image, axis=0)  # Add batch dimension

    # Make a prediction
    predictions = model.predict(image)

    # Decode the predictions to get human-readable labels
    decoded_predictions = decode_predictions(predictions, top=3)[0]

    # Format the response
    results = []
    for (imagenet_id, label, score) in decoded_predictions:
        results.append({
            "label": label,
            "confidence": float(score)
        })

    return JSONResponse(content={"predictions": results})

if __name__ == "__main__":
    # The server will reload automatically on code changes
    uvicorn.run(app, host="127.0.0.1", port=8000)