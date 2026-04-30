# 📚 Canlı Kitap Tanımlama Sistemi (ORB Feature Matching)

Bu proje, **OpenCV** ve **ORB (Oriented FAST and Rotated BRIEF)** algoritmasını kullanarak, kameradan gösterilen kitapları gerçek zamanlı olarak tanıyan bir bilgisayarlı görü uygulamasıdır.

## 🚀 Özellikler
- **Gerçek Zamanlı Tespit:** Saniyede ortalama 30 kare hızında tarama.
- **Stabilizasyon:** Histerezis mantığı ile yazı titremesi (flickering) engellenmiştir.
- **Işık ve Açı Dayanıklılığı:** ORB algoritması sayesinde farklı açılardan tanımlama yapabilir.

## 🛠️ Kurulum
1. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install opencv-python numpy
2. Tanıtmak istediğiniz kitap görsellerini imagesQuery klasörüne ekleyin.
3. Uygulamayı çalıştırın:
   ```bash
   python ImageClassifier.py
