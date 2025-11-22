from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import image_utils
import os

# outputs klasörünü oluştur
os.makedirs('outputs', exist_ok=True)

print("🎯 GÖRÜNTÜ İŞLEME ÖDEVİ - RESMİ TEST GÖRSELLERİ")
print("================================================")

# 1. NORMAL TEST GÖRSELİ (Soru 1-2 için) - BİBERLER
image_path = "images/4.2.07.tiff"
original_image = Image.open(image_path).convert('L')  # Gri tonlamaya çevir
original_array = np.array(original_image)

print(f"✅ Normal test görseli yüklendi: {original_array.shape}")

# Nokta işlemlerini test et
bright_image = image_utils.adjust_brightness(original_array, 50)
contrast_image = image_utils.adjust_contrast(original_array, 1.5)
negative_image = image_utils.image_negative(original_array)
thresholded_image = image_utils.threshold_image(original_array, 128)

# Görselleştir
plt.figure(figsize=(12, 8))

images = [original_array, bright_image, contrast_image, negative_image, thresholded_image]
titles = ['Orijinal Biberler', 'Parlak Biberler', 'Kontrastlı Biberler', 'Negatif Biberler', 'Eşiklenmiş Biberler']

for i in range(5):
    plt.subplot(2, 3, i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.savefig('outputs/nokta_islemleri.png')
plt.show()

print("✅ Soru 1 - Nokta işlemleri başarılı! 🎉")

print("\n" + "="*50)
print("SORU 2: HISTOGRAM ANALİZİ")
print("="*50)

# Histogram ve istatistikleri test etme
histogram = image_utils.calculate_histogram(original_array)
stats = image_utils.calculate_statistics(original_array)

print("📊 BİBERLER İSTATİSTİKLERİ:")
print(f"   Ortalama: {stats['mean']:.2f}")
print(f"   Standart Sapma: {stats['std']:.2f}")
print(f"   Entropi: {stats['entropy']:.2f}")
print(f"   Min Piksel: {stats['min']}")
print(f"   Max Piksel: {stats['max']}")

# Histogramı göster
plt = image_utils.plot_histogram(original_array, "Biberler Histogramı")
plt.savefig('outputs/biberler_histogram.png')
plt.show()

print("✅ Soru 2 - Histogram analizi başarılı! 🎉")

print("\n" + "="*50)
print("SORU 3: KONTRAST GERME")
print("="*50)

# Düşük kontrastlı görseli yükle ve test et - BOT
low_contrast_path = "images/boat.512.tiff"
low_contrast_image = Image.open(low_contrast_path).convert('L')
low_contrast_array = np.array(low_contrast_image)

print(f"✅ Düşük kontrastlı görsel yüklendi: {low_contrast_array.shape}")

# Kontrast germe uygulaması
stretched_image = image_utils.contrast_stretching(low_contrast_array)

# İstatistikleri karşılaştır
original_stats = image_utils.calculate_statistics(low_contrast_array)
stretched_stats = image_utils.calculate_statistics(stretched_image)

print("📊 KONTRAST GERME ÖNCESİ:")
print(f"   Min: {original_stats['min']}, Max: {original_stats['max']}")
print(f"   Ortalama: {original_stats['mean']:.2f}")

print("📊 KONTRAST GERME SONRASI:")
print(f"   Min: {stretched_stats['min']}, Max: {stretched_stats['max']}")
print(f"   Ortalama: {stretched_stats['mean']:.2f}")

# Görselleştir
plt = image_utils.plot_comparison(
    low_contrast_array,
    stretched_image,
    "Orijinal Bot (Düşük Kontrast)",
    "Kontrast Gerilmiş Bot"
)
plt.savefig('outputs/kontrast_germe.png')
plt.show()

print("✅ Soru 3 - Kontrast germe başarılı! 🎉")

print("\n" + "="*50)
print("SORU 4: HISTOGRAM EŞİTLEME")
print("="*50)

# Karanlık görseli yükle ve test et - UÇAK
dark_path = "images/7.1.02.tiff"
dark_image = Image.open(dark_path).convert('L')
dark_array = np.array(dark_image)

print(f"✅ Karanlık görsel yüklendi: {dark_array.shape}")

# Histogram eşitleme uygula
equalized_image = image_utils.histogram_equalization(dark_array)

# İstatistikleri karşılaştır
original_stats = image_utils.calculate_statistics(dark_array)
equalized_stats = image_utils.calculate_statistics(equalized_image)

print("📊 HISTOGRAM EŞİTLEME ÖNCESİ:")
print(f"   Ortalama: {original_stats['mean']:.2f}")
print(f"   Standart Sapma: {original_stats['std']:.2f}")
print(f"   Entropi: {original_stats['entropy']:.2f}")

print("📊 HISTOGRAM EŞİTLEME SONRASI:")
print(f"   Ortalama: {equalized_stats['mean']:.2f}")
print(f"   Standart Sapma: {equalized_stats['std']:.2f}")
print(f"   Entropi: {equalized_stats['entropy']:.2f}")

# Görselleştir
plt = image_utils.plot_comparison(
    dark_array,
    equalized_image,
    "Orijinal Uçak (Karanlık)",
    "Histogram Eşitlenmiş Uçak"
)
plt.savefig('outputs/histogram_esitleme.png')
plt.show()

print("✅ Soru 4 - Histogram eşitleme başarılı! 🎉")

print("\n" + "=" * 50)
print("SORU 5: GAMMA DÜZELTMESİ")
print("=" * 50)

# Gamma testi için BOT görselini kullan
gamma_path = "images/boat.512.tiff"
gamma_image = Image.open(gamma_path).convert('L')
gamma_array = np.array(gamma_image)

print(f"✅ Gamma testi için görsel yüklendi: {gamma_array.shape}")

# Farklı gamma değerleri
gamma_values = [0.5, 1.0, 1.5, 2.0, 2.5]

print("🔄 Gamma düzeltmesi uygulanıyor...")

gamma_images = []
for gamma in gamma_values:
    gamma_corrected = image_utils.gamma_correction(gamma_array, gamma)
    gamma_images.append(gamma_corrected)

    stats = image_utils.calculate_statistics(gamma_corrected)
    print(f"   Gamma {gamma}: Ortalama = {stats['mean']:.2f}")

# Görselleştir
plt = image_utils.plot_gamma_comparison(gamma_array, gamma_values)
plt.savefig('outputs/gamma_duzeltme.png', dpi=150, bbox_inches='tight')
plt.show()

# Detaylı analiz
print("\n📊 GAMMA DEĞERLERİ ETKİ ANALİZİ:")
print("• Gamma = 0.5: Görüntüyü AYDINLATIR, karanlık bölgeleri ortaya çıkarır")
print("• Gamma = 1.0: ORJİNAL görüntü, hiçbir değişiklik yapmaz")
print("• Gamma = 1.5: Görüntüyü hafif KOYULAŞTIRIR, kontrastı artırır")
print("• Gamma = 2.0: Görüntüyü belirgin şekilde KOYULAŞTIRIR")
print("• Gamma = 2.5: Görüntüyü aşırı KOYULAŞTIRIR, detay kaybı olabilir")

print("\n💡 PRATİK KULLANIM ÖNERİLERİ:")
print("✓ Karanlık fotoğraflar → Gamma 0.3 - 0.7")
print("✓ Normal fotoğraflar → Gamma 0.8 - 1.2")
print("✓ Aşırı parlak fotoğraflar → Gamma 1.3 - 2.0")
print("✓ X-ray, tıbbi görüntüler → Gamma 1.5 - 2.5")

print("✅ Soru 5 - Gamma düzeltme başarılı! 🎉")

print("\n" + "="*50)
print("TEBRİKLER! GÖRÜNTÜ İŞLEME ÖDEVİ TAMAMLANDI!")
print("="*50)
print("📚 TAMAMLANAN SORULAR:")
print("   ✅ Soru 1: Nokta İşlemleri")
print("   ✅ Soru 2: Histogram Analizi")
print("   ✅ Soru 3: Kontrast Germe")
print("   ✅ Soru 4: Histogram Eşitleme")
print("   ✅ Soru 5: Gamma Düzeltmesi")
print("\n📁 ÇIKTILAR 'outputs/' KLASÖRÜNE KAYDEDİLDİ")
print("ÖDEV BAŞARIYLA TAMAMLANDI!")