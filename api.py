from fastapi import FastAPI, File, UploadFile
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np
import io

# Initialisation de l'application
app = FastAPI(title="API Chat vs Chien")

# ================= CONFIGURATION =================
MODEL_PATH = "modele_chat_chien.h5"
IMG_HEIGHT = 150
IMG_WIDTH = 150
# =================================================


print("Chargement du modèle...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Modèle chargé !")


CLASSES = {0: "Chat", 1: "Chien"}

def prepare_image(image_data):
    """Transforme l'image reçue pour qu'elle soit lisible par le modèle"""
   
    image = Image.open(io.BytesIO(image_data))
    
   
    image = image.resize((IMG_WIDTH, IMG_HEIGHT))
    
   
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    img_array = img_to_array(image)
    
    # Normaliser 
    img_array = img_array / 255.0
    
    
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Lecture du fichier envoyé par l'utilisateur
    image_data = await file.read()
    
    # Prétraitement
    processed_image = prepare_image(image_data)
    
    # Prédiction
    prediction = model.predict(processed_image)
    score = prediction[0][0] # Récupère la valeur unique (entre 0 et 1)
    
  
    if score < 0.5:
        label = CLASSES[0]
        confiance = 1 - score # ex: 0.1 devient 90% (0.9) de confiance chat
    else:
        label = CLASSES[1]
        confiance = score
        
    return {
        "prediction": label,
        "confiance": float(confiance),
        "score_brut": float(score)
    }

# Endpoint de test simple
@app.get("/")
def home():
    return {"message": "Bienvenue sur l'API de classification Chat/Chien !"}
