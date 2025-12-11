import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os


DOSSIER_DATASET = "./dataset" 

# Paramètres de l'image
IMG_HEIGHT = 150
IMG_WIDTH = 150
BATCH_SIZE = 32
EPOCHS = 10 
# =================================================

def entrainer_modele():
    # 1. PRÉPARATION DES DONNÉES 
    # On normalise les pixels (valeurs entre 0 et 1 au lieu de 0 à 255)
    train_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)

    print("Chargement des images...")
    
    # Chargement des données d'entraînement
    train_generator = train_datagen.flow_from_directory(
        os.path.join(DOSSIER_DATASET, 'train'),
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='binary'
    )

    # Chargement des données de test (validation)
    validation_generator = test_datagen.flow_from_directory(
        os.path.join(DOSSIER_DATASET, 'test'),
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='binary'
    )

    # 2. CONSTRUCTION DU MODÈLE (CNN)
    model = Sequential([
        # Première couche de convolution (détecte les contours simples)
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        MaxPooling2D(2, 2), # Réduit la taille de l'image

        # Deuxième couche (détecte des formes plus complexes)
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),

        # Troisième couche
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),

        # Aplatissement des données pour passer aux neurones classiques
        Flatten(),
        
        # Couche de neurones dense
        Dense(512, activation='relu'),
        
        # Dropout pour éviter le sur-apprentissage (oublie 50% des neurones au hasard)
        Dropout(0.5), 
        
        Dense(1, activation='sigmoid') 
    ])

    # 3. COMPILATION
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    model.summary() 

    # 4. ENTRAÎNEMENT
    print("\nDébut de l'entraînement...")
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE
    )

    # 5. SAUVEGARDE
    nom_modele = "modele_chat_chien.h5"
    model.save(nom_modele)
    print(f"\nModèle entraîné et sauvegardé sous : {nom_modele}")
    
    # Affichage des indices de classe
    print(f"Indices des classes : {train_generator.class_indices}")

if __name__ == "__main__":
    if os.path.exists(DOSSIER_DATASET):
        entrainer_modele()
    else:
        print(f"Erreur : Le dossier '{DOSSIER_DATASET}' n'existe pas. Vérifiez le chemin.")
