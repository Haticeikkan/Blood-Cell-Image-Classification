# ============================================================
# MİKROSKOBİK KAN HÜCRESİ SINIFLANDIRMA PROJESİ
# MobileNetV2 Transfer Learning
# ============================================================


# ============================================================
# 1. KÜTÜPHANELER
# ============================================================

import os
import random
import time
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from sklearn.metrics import confusion_matrix, classification_report


# ============================================================
# 2. PROJE VE VERİ SETİ KLASÖRLERİ
# ============================================================

# Ana proje klasörü
base_dir = r"D:\OKUL\YL\2. DÖNEM\VERİ BİLİMİ VE PYTHON(BG UYGULAMALARI)\Final-Proje"

# Kaggle veri setindeki images klasörü
images_dir = os.path.join(
    base_dir,
    "dataset2-master",
    "dataset2-master",
    "images"
)

# TRAIN ve TEST klasör yolları
train_dir = os.path.join(images_dir, "TRAIN")
test_dir = os.path.join(images_dir, "TEST")

# Çıktıların kaydedileceği klasör
output_dir = os.path.join(base_dir, "sonuclar")
os.makedirs(output_dir, exist_ok=True)


# ============================================================
# 3. KLASÖR KONTROLÜ
# ============================================================

print("Ana klasör var mı?:", os.path.exists(base_dir))
print("Images klasörü var mı?:", os.path.exists(images_dir))
print("TRAIN klasörü var mı?:", os.path.exists(train_dir))
print("TEST klasörü var mı?:", os.path.exists(test_dir))

print("\nImages klasörü içeriği:")
print(os.listdir(images_dir))

print("\nTRAIN sınıfları:")
print(os.listdir(train_dir))

print("\nTEST sınıfları:")
print(os.listdir(test_dir))


# ============================================================
# 4. SINIFLARA GÖRE GÖRÜNTÜ SAYILARI
# ============================================================

print("\nTRAIN görüntü sayıları:")
for class_name in os.listdir(train_dir):
    class_path = os.path.join(train_dir, class_name)
    if os.path.isdir(class_path):
        image_count = len(os.listdir(class_path))
        print(class_name, ":", image_count)

print("\nTEST görüntü sayıları:")
for class_name in os.listdir(test_dir):
    class_path = os.path.join(test_dir, class_name)
    if os.path.isdir(class_path):
        image_count = len(os.listdir(class_path))
        print(class_name, ":", image_count)


# ============================================================
# 5. ÖRNEK GÖRÜNTÜLERİ GÖSTERME VE KAYDETME
# ============================================================

class_names_folder = os.listdir(train_dir)

plt.figure(figsize=(10, 8))

for i, class_name in enumerate(class_names_folder):
    class_path = os.path.join(train_dir, class_name)
    image_files = os.listdir(class_path)

    random_image = random.choice(image_files)
    image_path = os.path.join(class_path, random_image)

    img = plt.imread(image_path)

    plt.subplot(2, 2, i + 1)
    plt.imshow(img)
    plt.title(class_name)
    plt.axis("off")

plt.suptitle("Veri Setinden Örnek Kan Hücresi Görüntüleri", fontsize=14)
plt.tight_layout()

sample_fig_path = os.path.join(output_dir, "ornek_goruntuler.png")
plt.savefig(sample_fig_path, dpi=300)
plt.show()

print("\nÖrnek görüntüler kaydedildi:", sample_fig_path)


# ============================================================
# 6. GÖRÜNTÜ BOYUTLARINI KONTROL ETME
# ============================================================

image_sizes = []

for class_name in os.listdir(train_dir):
    class_path = os.path.join(train_dir, class_name)

    if os.path.isdir(class_path):
        for image_name in os.listdir(class_path):
            image_path = os.path.join(class_path, image_name)

            try:
                img = Image.open(image_path)
                image_sizes.append(img.size)
            except:
                print("Okunamayan görüntü:", image_path)

size_counts = Counter(image_sizes)

print("\nTRAIN görüntü boyutları:")
for size, count in size_counts.items():
    print(size, ":", count)


# ============================================================
# 7. TENSORFLOW KONTROLÜ
# ============================================================

print("\nTensorFlow sürümü:", tf.__version__)


# ============================================================
# 8. VERİYİ TENSORFLOW İLE YÜKLEME
# ============================================================

img_size = (224, 224)
batch_size = 32

# TRAIN klasöründen eğitim verisi ayırma
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=img_size,
    batch_size=batch_size,
    shuffle=True
)

# TRAIN klasöründen doğrulama verisi ayırma
val_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=img_size,
    batch_size=batch_size,
    shuffle=True
)

# TEST verisini yükleme
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=img_size,
    batch_size=batch_size,
    shuffle=False
)

# Sınıf isimleri
class_names = train_ds.class_names

print("\nModel için sınıf isimleri:")
print(class_names)

print("\nTRAIN batch sayısı:", len(train_ds))
print("VALIDATION batch sayısı:", len(val_ds))
print("TEST batch sayısı:", len(test_ds))


# ============================================================
# 9. VERİ PERFORMANS OPTİMİZASYONU
# ============================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)


# ============================================================
# 10. MOBILENETV2 TRANSFER LEARNING MODELİ
# ============================================================

num_classes = len(class_names)

# Veri artırma katmanı
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1)
])

# ImageNet üzerinde önceden eğitilmiş MobileNetV2 modeli
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# İlk aşamada hazır modeli donduruyoruz
base_model.trainable = False

# MobileNetV2 transfer learning modeli
model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),

    data_augmentation,

    # MobileNetV2 için uygun ön işleme
    layers.Lambda(preprocess_input),

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dense(256, activation="relu"),
    layers.Dropout(0.4),

    layers.Dense(num_classes, activation="softmax")
])

# Modeli derleme
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ============================================================
# 11. MODEL EĞİTİMİ
# ============================================================

epochs = 25

start_time = time.time()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)

end_time = time.time()

training_time = end_time - start_time

print("\nMobileNetV2 eğitimi tamamlandı.")
print("Toplam eğitim süresi:", round(training_time / 60, 2), "dakika")


# ============================================================
# 12. ACCURACY VE LOSS GRAFİKLERİ
# ============================================================

acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]

loss = history.history["loss"]
val_loss = history.history["val_loss"]

epochs_range = range(1, len(acc) + 1)


# Accuracy grafiği
plt.figure(figsize=(8, 5))
plt.plot(epochs_range, acc, label="Eğitim Doğruluğu")
plt.plot(epochs_range, val_acc, label="Doğrulama Doğruluğu")
plt.title("MobileNetV2 Transfer Learning Modeli - Accuracy Grafiği")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()

accuracy_path = os.path.join(output_dir, "mobilenetv2_accuracy_grafigi.png")
plt.savefig(accuracy_path, dpi=300)
plt.show()

print("Accuracy grafiği kaydedildi:", accuracy_path)


# Loss grafiği
plt.figure(figsize=(8, 5))
plt.plot(epochs_range, loss, label="Eğitim Kaybı")
plt.plot(epochs_range, val_loss, label="Doğrulama Kaybı")
plt.title("MobileNetV2 Transfer Learning Modeli - Loss Grafiği")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

loss_path = os.path.join(output_dir, "mobilenetv2_loss_grafigi.png")
plt.savefig(loss_path, dpi=300)
plt.show()

print("Loss grafiği kaydedildi:", loss_path)


# ============================================================
# 13. TEST VERİSİ ÜZERİNDE MODEL DEĞERLENDİRME
# ============================================================

test_loss, test_accuracy = model.evaluate(test_ds)

print("\nMOBILENETV2 TEST SONUÇLARI")
print("Test doğruluğu:", round(test_accuracy, 4))
print("Test kaybı:", round(test_loss, 4))
print("Test doğruluğu (%):", round(test_accuracy * 100, 2))


# ============================================================
# 14. CONFUSION MATRIX VE CLASSIFICATION REPORT
# ============================================================

y_true = []
y_pred = []

for images, labels in test_ds:
    predictions = model.predict(images, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_labels)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("MobileNetV2 Test Verisi Confusion Matrix")
plt.xlabel("Tahmin Edilen Sınıf")
plt.ylabel("Gerçek Sınıf")
plt.tight_layout()

cm_path = os.path.join(output_dir, "mobilenetv2_confusion_matrix.png")
plt.savefig(cm_path, dpi=300)
plt.show()

print("Confusion matrix kaydedildi:", cm_path)


# Classification report
report = classification_report(y_true, y_pred, target_names=class_names)

print("\nCLASSIFICATION REPORT")
print(report)

report_path = os.path.join(output_dir, "mobilenetv2_classification_report.txt")

with open(report_path, "w", encoding="utf-8") as f:
    f.write("MOBILENETV2 TEST SONUÇLARI\n")
    f.write("==========================\n\n")
    f.write(f"Test doğruluğu: {round(test_accuracy, 4)}\n")
    f.write(f"Test kaybı: {round(test_loss, 4)}\n")
    f.write(f"Test doğruluğu (%): {round(test_accuracy * 100, 2)}\n")
    f.write(f"Eğitim süresi (dk): {round(training_time / 60, 2)}\n\n")
    f.write("CLASSIFICATION REPORT\n")
    f.write("=====================\n\n")
    f.write(report)

print("Classification report kaydedildi:", report_path)


# ============================================================
# 15. MODELİ KAYDETME
# ============================================================

model_path = os.path.join(output_dir, "mobilenetv2_kan_hucresi_modeli.keras")
model.save(model_path)

print("\nModel kaydedildi:", model_path)

print("\nTÜM İŞLEMLER TAMAMLANDI.")