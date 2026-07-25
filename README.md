<p align="center">
  <img src="blood_cell_classification.png"
       alt="Mikroskobik Kan Hücresi Sınıflandırması"
       width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/TensorFlow-Transfer%20Learning-FF6F00?style=flat-square&logo=tensorflow&logoColor=white">
  <img src="https://img.shields.io/badge/Keras-Derin%20%C3%96%C4%9Frenme-D00000?style=flat-square&logo=keras&logoColor=white">
  <img src="https://img.shields.io/badge/Problem-G%C3%B6r%C3%BCnt%C3%BC%20S%C4%B1n%C4%B1fland%C4%B1rma-6A5ACD?style=flat-square">
  <img src="https://img.shields.io/badge/Durum-Tamamland%C4%B1-success?style=flat-square">
</p>

## Kullanılan Teknolojiler

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Seaborn
- Pillow
- scikit-learn

## Gereksinimler

Temel Python kütüphaneleri:

```text
tensorflow
numpy
matplotlib
seaborn
pillow
scikit-learn
```

# Mikroskobik Kan Görüntülerinde Kan Hücrelerinin Sınıflandırılması

Bu projede, mikroskobik periferik kan görüntülerindeki dört farklı beyaz kan hücresi türünün derin öğrenme tabanlı transfer öğrenme modelleriyle otomatik olarak sınıflandırılması amaçlanmıştır.

Aynı deneysel protokol altında üç farklı evrişimli sinir ağı mimarisi karşılaştırılmıştır:

- MobileNetV2
- EfficientNetB0
- ResNet50

Modeller; test doğruluğu, test kaybı, precision, recall, F1-skoru, karmaşıklık matrisi ve eğitim süresi bakımından değerlendirilmiştir.

> **Uyarı:** Bu proje eğitim ve araştırma amacıyla hazırlanmıştır. Klinik tanı veya tıbbi karar verme amacıyla kullanılamaz.

## Projenin Amacı

Periferik kan yaymalarının mikroskobik değerlendirilmesi, hematolojik hastalıkların ve enfeksiyonların incelenmesinde önemli bir laboratuvar işlemidir. Ancak manuel değerlendirme zaman alabilir ve gözlemciye bağlı farklılıklar içerebilir.

Bu çalışmanın temel amacı, aşağıdaki beyaz kan hücresi sınıflarını otomatik olarak ayırt edebilen derin öğrenme modellerini karşılaştırmaktır:

- **EOSINOPHIL**
- **LYMPHOCYTE**
- **MONOCYTE**
- **NEUTROPHIL**

## Veri Seti

Projede Kaggle platformunda yayımlanan **Blood Cell Images** veri seti kullanılmıştır.

Veri seti bağlantısı:

[Blood Cell Images Dataset - Kaggle](https://www.kaggle.com/datasets/paultimothymooney/blood-cells)

### Sınıf Dağılımı

| Veri Bölümü | Eosinophil | Lymphocyte | Monocyte | Neutrophil | Toplam |
|---|---:|---:|---:|---:|---:|
| Eğitim | 2.497 | 2.483 | 2.478 | 2.499 | 9.957 |
| Test | 623 | 620 | 620 | 624 | 2.487 |

Eğitim klasöründeki görüntülerin:

- `%80`i eğitim,
- `%20`si doğrulama

amacıyla kullanılmıştır.

Orijinal görüntüler `320 × 240` piksel boyutundadır. Modellerin ImageNet tabanlı mimarilerle uyumlu çalışması için bütün görüntüler `224 × 224` piksele yeniden boyutlandırılmıştır.

> Veri seti boyutu ve kullanım koşulları nedeniyle görüntü dosyaları bu repoya eklenmemiştir. Veri seti Kaggle üzerinden indirilmelidir.


## Kullanılan Yöntem

Bu çalışmada **transfer öğrenme** yaklaşımı kullanılmıştır. ImageNet veri seti üzerinde önceden eğitilmiş CNN tabanları kullanılarak, sınırlı bir biyomedikal görüntü veri setinde daha hızlı ve verimli eğitim amaçlanmıştır.

### Ortak Deneysel Ayarlar

| Parametre | Değer |
|---|---|
| Girdi boyutu | 224 × 224 × 3 |
| Batch size | 32 |
| Epoch sayısı | 25 |
| Doğrulama oranı | %20 |
| Optimizasyon | Adam |
| Öğrenme oranı | 0.0001 |
| Kayıp fonksiyonu | Sparse Categorical Crossentropy |
| Çıkış aktivasyonu | Softmax |
| Başlangıç ağırlıkları | ImageNet |

### Veri Artırma

Eğitim sırasında aşağıdaki veri artırma yöntemleri uygulanmıştır:

- Yatay çevirme
- Rastgele döndürme
- Rastgele yakınlaştırma

---

## Karşılaştırılan Modeller

### MobileNetV2

Düşük parametre sayısına ve düşük hesaplama maliyetine sahip hafif bir CNN mimarisidir. Mobil cihazlar ve sınırlı donanım kaynakları için uygun bir yapı sunar.

### EfficientNetB0

Model derinliği, genişliği ve giriş çözünürlüğünü dengeli biçimde ölçekleyen bir CNN mimarisidir. Doğruluk ve hesaplama maliyeti arasında verimli bir denge kurmayı amaçlar.

### ResNet50

Residual bağlantılar kullanan derin bir CNN mimarisidir. Bu bağlantılar, derin ağlarda ortaya çıkabilen gradyan kaybı sorununu azaltmaya yardımcı olur.

## Model Sonuçları

| Model | Doğrulama Doğruluğu | Test Doğruluğu | Test Kaybı | Macro F1 | Eğitim Süresi |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 | %85,64 | %52,83 | 1,3984 | 0,53 | 79,74 dk |
| **EfficientNetB0** | %87,74 | **%65,90** | **0,8568** | **0,66** | 104,68 dk |
| ResNet50 | **%89,20** | %63,97 | 0,9869 | 0,64 | 205,00 dk |

EfficientNetB0 modeli; test doğruluğu, test kaybı ve macro F1-skoru birlikte değerlendirildiğinde en dengeli ve başarılı model olarak belirlenmiştir.

ResNet50 doğrulama verisinde en yüksek doğruluğu üretmesine rağmen bağımsız test verisinde EfficientNetB0'ın gerisinde kalmış ve yaklaşık iki kat daha uzun eğitim süresine ihtiyaç duymuştur.

MobileNetV2 en kısa eğitim süresine sahip model olmasına rağmen test performansı bakımından diğer iki modelin altında kalmıştır.

## EfficientNetB0 Sınıf Bazlı Sonuçları

| Sınıf | Precision | Recall | F1-skoru | Destek |
|---|---:|---:|---:|---:|
| Eosinophil | 0,44 | 0,62 | 0,52 | 623 |
| Lymphocyte | 0,75 | **0,91** | **0,82** | 620 |
| Monocyte | **0,83** | 0,56 | 0,67 | 620 |
| Neutrophil | 0,77 | 0,54 | 0,64 | 624 |

EfficientNetB0 modeli özellikle **Lymphocyte** sınıfında yüksek başarı göstermiştir. Bu sınıfta recall değeri `0,91`, F1-skoru ise `0,82` olarak elde edilmiştir.

Monocyte sınıfında precision yüksek olmasına rağmen recall daha düşük kalmıştır. Karmaşıklık matrisi, bazı monosit ve nötrofil görüntülerinin eozinofil sınıfına kayabildiğini göstermektedir.

---
### Veri Setinden Örnek Görüntüler

<p align="center">
  <img src="sonuclar/sample_images.png"
       alt="Dört kan hücresi sınıfından örnek görüntüler"
       width="750">
</p>

### EfficientNetB0 Eğitim Doğruluğu

<p align="center">
  <img src="sonuclar/efficientnetb0_accuracy.png"
       alt="EfficientNetB0 eğitim ve doğrulama doğruluğu"
       width="750">
</p>

### EfficientNetB0 Eğitim Kaybı

<p align="center">
  <img src="sonuclar/efficientnetb0_loss.png"
       alt="EfficientNetB0 eğitim ve doğrulama kaybı"
       width="750">
</p>

### EfficientNetB0 Karmaşıklık Matrisi

<p align="center">
  <img src="sonuclar/efficientnetb0_confusion_matrix.png"
       alt="EfficientNetB0 karmaşıklık matrisi"
       width="700">
</p>

## Proje Raporu

Ayrıntılı proje raporuna aşağıdaki bağlantıdan ulaşılabilir:

[Proje raporunu görüntüle](blood_cell_classification_report.pdf)


## Yazar

**Hatice İkkan**

Bilgisayar Mühendisliği Yüksek Lisans Öğrencisi

- GitHub: [Haticeikkan](https://github.com/Haticeikkan)
