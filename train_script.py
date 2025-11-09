import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Configuration
DATASET_PATH = 'fer2013/train'  # Update this path
TEST_PATH = 'fer2013/test'      # Update this path
IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 60
LEARNING_RATE = 0.0001

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

def build_improved_model():
    """
    Build an improved CNN model specifically designed to minimize emotion overlap
    """
    model = models.Sequential([
        # Input
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
        
        # Block 1 - Extract basic features
        layers.Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        
        # Block 2 - Learn emotion patterns
        layers.Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        
        # Block 3 - Complex feature extraction
        layers.Conv2D(256, (3, 3), padding='same', kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(256, (3, 3), padding='same', kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(256, (3, 3), padding='same', kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.3),
        
        # Block 4 - High-level features
        layers.Conv2D(512, (3, 3), padding='same', kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(512, (3, 3), padding='same', kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.3),
        
        # Global Average Pooling instead of Flatten to reduce parameters
        layers.GlobalAveragePooling2D(),
        
        # Dense layers with strong regularization
        layers.Dense(512, kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        layers.Dense(256, kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        # Output layer - 7 emotions
        # Using softmax for mutually exclusive predictions
        layers.Dense(7, activation='softmax', kernel_initializer='glorot_uniform')
    ])
    
    return model

def create_data_generators(train_path, validation_split=0.2):
    """
    Create data generators with augmentation to improve generalization
    """
    # Training data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=validation_split
    )
    
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        train_path,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode='grayscale',
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    # Validation generator
    validation_generator = train_datagen.flow_from_directory(
        train_path,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode='grayscale',
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    return train_generator, validation_generator

def create_test_generator(test_path):
    """Create test data generator"""
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    test_generator = test_datagen.flow_from_directory(
        test_path,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode='grayscale',
        class_mode='categorical',
        shuffle=False
    )
    
    return test_generator

def plot_training_history(history):
    """Plot training and validation metrics"""
    plt.figure(figsize=(15, 5))
    
    # Accuracy
    plt.subplot(1, 3, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    plt.title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Loss
    plt.subplot(1, 3, 2)
    plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    plt.title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Learning Rate (if available)
    plt.subplot(1, 3, 3)
    if 'lr' in history.history:
        plt.plot(history.history['lr'], linewidth=2, color='green')
        plt.title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Learning Rate', fontsize=12)
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    print("Training history saved to 'training_history.png'")

def evaluate_model(model, test_generator):
    """Evaluate model and create confusion matrix"""
    print("\nEvaluating model on test set...")
    
    # Get predictions
    test_generator.reset()
    predictions = model.predict(test_generator, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes
    
    # Classification report
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=EMOTIONS))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=EMOTIONS, yticklabels=EMOTIONS,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - Emotion Recognition', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("\nConfusion matrix saved to 'confusion_matrix.png'")
    
    # Calculate per-class accuracy
    print("\n" + "="*60)
    print("PER-CLASS ACCURACY")
    print("="*60)
    for i, emotion in enumerate(EMOTIONS):
        class_accuracy = cm[i, i] / cm[i].sum() * 100
        print(f"{emotion.capitalize():12s}: {class_accuracy:.2f}%")

def main():
    """Main training function"""
    print("="*70)
    print(" FACIAL EMOTION RECOGNITION MODEL TRAINING")
    print("="*70)
    
    # Check if dataset exists
    if not os.path.exists(DATASET_PATH):
        print(f"\n❌ ERROR: Dataset path not found: {DATASET_PATH}")
        print("\nPlease:")
        print("1. Download FER2013 dataset from Kaggle")
        print("2. Extract it to a folder")
        print("3. Update DATASET_PATH in this script")
        return
    
    print(f"\n✓ Dataset found: {DATASET_PATH}")
    
    # Build model
    print("\n📦 Building model architecture...")
    model = build_improved_model()
    
    # Compile model with label smoothing to prevent overconfidence
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy']
    )
    
    print("\n📊 Model Summary:")
    model.summary()
    
    # Create data generators
    print("\n📂 Loading and augmenting training data...")
    train_gen, val_gen = create_data_generators(DATASET_PATH, validation_split=0.2)
    
    print(f"\n✓ Training samples: {train_gen.samples}")
    print(f"✓ Validation samples: {val_gen.samples}")
    print(f"✓ Classes: {train_gen.class_indices}")
    
    # Callbacks
    checkpoint = callbacks.ModelCheckpoint(
        'best_emotion_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stop = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=7,
        min_lr=1e-7,
        verbose=1
    )
    
    # Train model
    print("\n" + "="*70)
    print("🚀 STARTING TRAINING")
    print("="*70 + "\n")
    
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=[checkpoint, early_stop, reduce_lr],
        verbose=1
    )
    
    print("\n" + "="*70)
    print("✅ TRAINING COMPLETED")
    print("="*70)
    
    # Save final model
    model.save('emotion_model.h5')
    print("\n✓ Model saved to 'emotion_model.h5'")
    
    # Plot training history
    plot_training_history(history)
    
    # Evaluate on test set if available
    if os.path.exists(TEST_PATH):
        print("\n📊 Evaluating on test set...")
        test_gen = create_test_generator(TEST_PATH)
        evaluate_model(model, test_gen)
    else:
        print(f"\n⚠ Test path not found: {TEST_PATH}")
        print("Skipping test evaluation.")
    
    print("\n" + "="*70)
    print("🎉 ALL DONE!")
    print("="*70)
    print("\nNext steps:")
    print("1. Check 'training_history.png' for training curves")
    print("2. Check 'confusion_matrix.png' for model performance")
    print("3. Use 'emotion_model.h5' in the web application")
    print("\nTo run the web app:")
    print("  python app.py")
    print("="*70)

if __name__ == '__main__':
    # Set random seeds
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Run training
    main()
