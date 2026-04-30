import cv2
import numpy as np
import os

# ===============================
# 1. AYARLAR VE VERİ SETİ HAZIRLIĞI
# ===============================
path = 'imagesQuery'
orb = cv2.ORB_create(nfeatures=1000) # ORB nesnesi oluştur
images = []
classNames = []

# Klasör kontrolü ve görselleri okuma[cite: 1]
if not os.path.exists(path):
    print(f"Hata: '{path}' klasörü bulunamadı! Lütfen klasör adını kontrol edin.")
    exit()

myList = os.listdir(path)
print(f'📚 Veri setinde {len(myList)} kitap bulundu. Hazırlanıyor...')

for cl in myList:
    imgCur = cv2.imread(f'{path}/{cl}', 0) # Gri tonlamalı oku[cite: 1]
    if imgCur is not None:
        images.append(imgCur)
        classNames.append(os.path.splitext(cl)[0])

def findDes(images):
    """Görsellerden özellik listesi (descriptors) çıkarır[cite: 1]"""
    desList = []
    for img in images:
        kp, des = orb.detectAndCompute(img, None)
        desList.append(des)
    return desList

desList = findDes(images)
print("✅ Tüm kitapların özellikleri çıkarıldı. Kamera açılıyor...")

# ===============================
# 2. STABİLİZASYON DEĞİŞKENLERİ
# ===============================
counter = 0          # Yazının ekranda kalma süresini tutar
currentBook = ""     # O an tespit edilen kitabın ismi
threshold = 15       # Minimum eşleşme sayısı[cite: 1]
display_frames = 20  # Kitap kaybolsa bile ismin kaç kare daha görüneceği

# ===============================
# 3. CANLI KAMERA DÖNGÜSÜ
# ===============================
cap = cv2.VideoCapture(0) # Kamerayı başlat

while True:
    success, img2 = cap.read()
    if not success: break
    
    img2Gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) # İşlem için griye çevir[cite: 1]
    kp2, des2 = orb.detectAndCompute(img2Gray, None) # Kameradan özellik çıkar[cite: 1]
    
    bf = cv2.BFMatcher() # Eşleştirici[cite: 1]
    finalVal = -1
    maxMatches = 0
    
    if des2 is not None:
        for i, des in enumerate(desList):
            if des is not None:
                # k=2 ile en yakın iki komşuyu bul[cite: 1]
                matches = bf.knnMatch(des, des2, k=2) 
                good = []
                for m, n in matches:
                    # Lowe's Ratio Test: Yanlış eşleşmeleri eler[cite: 1]
                    if m.distance < 0.75 * n.distance:
                        good.append([m])
                
                if len(good) > maxMatches:
                    maxMatches = len(good)
                    finalVal = i

    # ===============================
    # 4. KARAR VE GÖRSELLEŞTİRME
    # ===============================
    if maxMatches > threshold:
        currentBook = f"{classNames[finalVal]} ({maxMatches})"
        counter = display_frames # Sayacı tazele
        color = (0, 255, 0) # Yeşil (Bulundu)
    else:
        if counter > 0:
            counter -= 1 # Eşleşme kopsa da sayacı azalt, ismi tut
            color = (0, 255, 255) # Sarı (Hala ekranda tutuluyor)
        else:
            currentBook = "Kitap Araniyor..."
            color = (0, 0, 255) # Kırmızı (Yok)

    # Bilgileri ekrana yazdır
    cv2.putText(img2, currentBook, (30, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    
    cv2.imshow('Kitap Tanimlama Sistemi v2.0', img2)
    
    # 'q' tuşuna basınca çık[cite: 1]
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()