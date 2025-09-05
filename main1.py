import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
import tensorflow as tf
from tensorflow.keras.applications import ResNet50, MobileNetV2
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.imagenet_utils import decode_predictions
from PIL import Image
import numpy as np
import io
from ultralytics import YOLO

# Initialize FastAPI app
app = FastAPI(title="Image API: Classifier & Detector",
              description="An API with multiple models for image classification and object detection.")

# Load the pre-trained classification models into a dictionary
classification_models = {
    "resnet50": (ResNet50(weights='imagenet'), resnet_preprocess),
    "mobilenet": (MobileNetV2(weights='imagenet'), mobilenet_preprocess)
}

# Load the YOLOv8 object detection model
detection_model = YOLO("yolov8n.pt") # 'n' stands for nano, a small, fast model

@app.get("/")
def read_root():
    """
    Root endpoint to verify the API is running.
    """
    return {"message": "Welcome to the Image API! Use /classify or /detect."}

@app.post("/classify/")
async def classify_image(
    file: UploadFile = File(...),
    model_name: str = Query("resnet50", description="Select a classification model (e.g., 'resnet50', 'mobilenet')")
):
    """
    Endpoint to classify an uploaded image using a selected pre-trained model.
    The image is expected to be a JPEG or PNG file.
    """
    # Check if the requested model exists
    if model_name not in classification_models:
        raise HTTPException(status_code=400, detail=f"Model '{model_name}' not supported.")

    # Get the model and its specific pre-processing function
    model, preprocess_func = classification_models[model_name]
    
    # Check for valid file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        # Read the image file and convert to PIL Image object
        image_stream = await file.read()
        image = Image.open(io.BytesIO(image_stream)).convert('RGB')
        
        # Preprocess the image for the model
        image = image.resize((224, 224))
        image = np.array(image)
        image = preprocess_func(image)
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

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during classification: {e}")

@app.post("/detect/")
async def detect_objects(file: UploadFile = File(...)):
    """
    Endpoint for object detection using YOLOv8.
    """
    # Check for valid file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        # Read the image file and convert to PIL Image object
        image_stream = await file.read()
        image = Image.open(io.BytesIO(image_stream))

        # Run detection on the image
        results = detection_model(image)

        # Process the detection results
        processed_results = []
        for r in results:
            for box in r.boxes:
                # Extract box coordinates, class, and confidence
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                label = r.names[int(box.cls)]
                confidence = float(box.conf)
                
                processed_results.append({
                    "object": label,
                    "confidence": confidence,
                    "box": {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2
                    }
                })
        
        return JSONResponse(content={"detections": processed_results})

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during detection: {e}")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)