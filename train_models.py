# ==============================================================
# train_models.py  —  Root of traffic-proj/
# Trains both models and saves them to backend/
#
# Run:  python train_models.py
#
# Requirements:
#   pip install scikit-learn pandas numpy pillow tensorflow joblib
# ==============================================================

import os
import sys
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

# ── Paths (all relative to this script's location) ──────────
ROOT       = os.path.dirname(os.path.abspath(__file__))
DATA_CSV   = os.path.join(ROOT, 'dataset', 'accident_data.csv')
IMG_DIR    = os.path.join(ROOT, 'dataset', 'images')
BACKEND    = os.path.join(ROOT, 'backend')
RF_OUT     = os.path.join(BACKEND, 'rf_model.pkl')
CNN_OUT    = os.path.join(BACKEND, 'cnn_model.h5')

os.makedirs(BACKEND, exist_ok=True)

# ════════════════════════════════════════════════════════════
# PART 1 — RANDOM FOREST
# ════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("  PART 1 — Training Random Forest Classifier")
print("="*55)

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# ── Load data ────────────────────────────────────────────────
if not os.path.exists(DATA_CSV):
    print(f"\n❌ Dataset not found at: {DATA_CSV}")
    print("   Run  python dataset/generate_dataset.py  first.")
    sys.exit(1)

df = pd.read_csv(DATA_CSV)
df.columns = df.columns.str.strip().str.lower()
print(f"\n📂 Loaded {len(df)} rows from accident_data.csv")
print(f"   Columns: {list(df.columns)}")

# ── Encode categoricals ──────────────────────────────────────
vehicle_map  = {'car': 0, 'bike': 1, 'truck': 2}
weather_map  = {'clear': 0, 'rainy': 1, 'foggy': 2}
time_map     = {'day': 0, 'night': 1}
severity_map = {'low': 0, 'medium': 1, 'high': 2}

df['vehicle']  = df['vehicle'].str.strip().str.lower().map(vehicle_map)
df['weather']  = df['weather'].str.strip().str.lower().map(weather_map)
df['time']     = df['time'].str.strip().str.lower().map(time_map)
df['severity'] = df['severity'].str.strip().str.lower().map(severity_map)

df = df.dropna(subset=['vehicle','weather','time','severity','speed','temp'])
df = df.astype({'vehicle': int, 'weather': int, 'time': int, 'severity': int})

print(f"   Clean rows after encoding: {len(df)}")
print(f"\nSeverity distribution:\n{df['severity'].value_counts().sort_index()}")

# ── Features / Target ────────────────────────────────────────
FEATURES = ['speed', 'temp', 'vehicle', 'weather', 'time']
X = df[FEATURES].values
y = df['severity'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ── Train ────────────────────────────────────────────────────
rf = RandomForestClassifier(
    n_estimators=200,       # 200 trees for stability
    max_depth=None,         # let trees grow fully
    min_samples_split=4,
    class_weight='balanced',# handles imbalanced classes
    random_state=42,
    n_jobs=-1               # use all CPU cores
)
rf.fit(X_train, y_train)

# ── Evaluate ─────────────────────────────────────────────────
train_acc = rf.score(X_train, y_train)
test_acc  = rf.score(X_test,  y_test)
cv_scores = cross_val_score(rf, X, y, cv=5, scoring='accuracy')

print(f"\n📊 Random Forest Results:")
print(f"   Train Accuracy   : {train_acc:.4f}")
print(f"   Test  Accuracy   : {test_acc:.4f}")
print(f"   5-Fold CV Mean   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

y_pred = rf.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred,
      target_names=['Low', 'Medium', 'High']))

print("Confusion Matrix (rows=actual, cols=predicted):")
print(confusion_matrix(y_test, y_pred))

# Feature importance
print("\nFeature Importances:")
for feat, imp in sorted(zip(FEATURES, rf.feature_importances_),
                         key=lambda x: -x[1]):
    bar = '█' * int(imp * 40)
    print(f"  {feat:<10} {imp:.4f}  {bar}")

# ── Save RF model + metadata ─────────────────────────────────
joblib.dump({
    'model':        rf,
    'features':     FEATURES,
    'vehicle_map':  vehicle_map,
    'weather_map':  weather_map,
    'time_map':     time_map,
    'severity_map': severity_map,
    'inv_severity': {0: 'Low', 1: 'Medium', 2: 'High'},
    'test_acc':     test_acc,
    'cv_mean':      cv_scores.mean()
}, RF_OUT)

print(f"\n✅ RF model saved → {RF_OUT}")


# ════════════════════════════════════════════════════════════
# PART 2 — CNN (only if images folder has content)
# ════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("  PART 2 — Training CNN on Accident Images")
print("="*55)

CLASS_DIRS = {
    'low':    os.path.join(IMG_DIR, 'low'),
    'medium': os.path.join(IMG_DIR, 'medium'),
    'high':   os.path.join(IMG_DIR, 'high'),
}

def count_images(d):
    if not os.path.isdir(d):
        return 0
    return sum(1 for f in os.listdir(d)
               if f.lower().endswith(('.jpg', '.jpeg', '.png')))

img_counts = {k: count_images(v) for k, v in CLASS_DIRS.items()}
total_imgs  = sum(img_counts.values())
print(f"\n📁 Images found: {img_counts}  (total: {total_imgs})")

MIN_IMAGES_PER_CLASS = 10

if total_imgs == 0 or any(c < MIN_IMAGES_PER_CLASS for c in img_counts.values()):
    print(f"\n⚠️  Not enough images to train CNN.")
    print(f"   Need at least {MIN_IMAGES_PER_CLASS} images per class.")
    print("   Place images in:")
    for k, v in CLASS_DIRS.items():
        print(f"     {v}/")
    print("\n   CNN training SKIPPED. Backend will use RF only.")
else:
    # ── Only import tensorflow if we're actually training ────
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Flatten,
                                              Dense, Dropout, BatchNormalization)
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        print(f"\n🔧 TensorFlow version: {tf.__version__}")
    except ImportError:
        print("\n❌ TensorFlow not installed. Run:  pip install tensorflow")
        print("   CNN training SKIPPED.")
        sys.exit(0)

    IMG_SIZE    = (64, 64)
    BATCH_SIZE  = 32
    EPOCHS      = 30
    NUM_CLASSES = 3

    # ── Data generators with augmentation ───────────────────
    train_datagen = ImageDataGenerator(
        rescale=1.0/255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.15,
        validation_split=0.20    # 80/20 train-val split
    )

    train_gen = train_datagen.flow_from_directory(
        IMG_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        seed=42
    )
    val_gen = train_datagen.flow_from_directory(
        IMG_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        seed=42
    )

    # Class order from the generator (alphabetical: high=0, low=1, medium=2)
    print(f"\nClass indices: {train_gen.class_indices}")

    # ── CNN Architecture ─────────────────────────────────────
    # A small but effective CNN for 64×64 images.
    # 3 conv blocks → global average pool → dense head
    cnn = Sequential([
        # Block 1
        Conv2D(32, (3,3), activation='relu', padding='same',
               input_shape=(64, 64, 3)),
        BatchNormalization(),
        Conv2D(32, (3,3), activation='relu', padding='same'),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # Block 2
        Conv2D(64, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3,3), activation='relu', padding='same'),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # Block 3
        Conv2D(128, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.30),

        # Head
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.40),
        Dense(NUM_CLASSES, activation='softmax')   # [high, low, medium] probabilities
    ], name='AccidentCNN')

    cnn.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    cnn.summary()

    # ── Callbacks ────────────────────────────────────────────
    callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=7,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=3, min_lr=1e-6, verbose=1)
    ]

    # ── Train ────────────────────────────────────────────────
    print(f"\n🚀 Training CNN for up to {EPOCHS} epochs...")
    history = cnn.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    best_val_acc = max(history.history['val_accuracy'])
    print(f"\n📊 CNN Best Validation Accuracy: {best_val_acc:.4f}")

    # Save class index mapping alongside model
    # (needed by app.py to map output index → severity label)
    class_idx = train_gen.class_indices          # e.g. {'high':0,'low':1,'medium':2}
    idx_to_label = {v: k for k, v in class_idx.items()}
    # Normalise to Low/Medium/High capitalisation
    idx_to_severity = {
        v: k.capitalize() for k, v in class_idx.items()
    }

    # Save model weights + class mapping
    cnn.save(CNN_OUT)
    joblib.dump({'class_indices': class_idx,
                 'idx_to_severity': idx_to_severity},
                os.path.join(BACKEND, 'cnn_meta.pkl'))

    print(f"✅ CNN model saved → {CNN_OUT}")
    print(f"   Class mapping  → {idx_to_severity}")


# ════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("  TRAINING COMPLETE")
print("="*55)
print(f"\nFiles in backend/:")
for f in sorted(os.listdir(BACKEND)):
    size = os.path.getsize(os.path.join(BACKEND, f)) / 1024
    print(f"  {f:<25}  {size:>8.1f} KB")
print("\nNext step: cd backend && python app.py\n")
