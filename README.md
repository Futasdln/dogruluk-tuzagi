# Doğruluk (Accuracy) Tuzağı

BGP 215 Bulut Bilişim ve Yapay Zekâ dersi bireysel projesi.

## Problem

İşlemlerin yalnızca %1'inin sahtekârlık olduğu bir veride, her işleme "normal" diyen bir program %99 doğruluk alır ama tek bir sahtekârlık bile yakalayamaz. Bu proje bu tuzağı gösterir. Ardından gerçek bir modeli precision, recall, F1 ve `class_weight` ile değerlendirir.

Karşılaştırılan üç model:

1. **Hep çoğunluk sınıfı (önce):** Hiçbir şey öğrenmez, her zaman "normal" der.
2. **Lojistik regresyon:** Gerçek bir model, ancak dengesizliğe karşı ayarı yok.
3. **Lojistik regresyon + class_weight (sonra):** Azınlık sınıfındaki hataya daha yüksek ceza verir.

## Veri kaynağı

Veri sentetiktir ve kod her çalıştığında scikit-learn'ün [`make_classification`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_classification.html) fonksiyonuyla üretilir. Gerçek kişi ya da banka verisi içermez.

| | Normal | Sahtekârlık | Toplam |
|---|---|---|---|
| Eğitim | 14850 | 150 | 15000 |
| Test | 4950 | 50 | 5000 |

## Çalıştırma

```bash
pip install -r requirements.txt
python dogruluk_tuzagi.py
```

Sonuçlar birkaç saniyede `outputs/` klasörüne yazılır. Python 3.14 ve scikit-learn 1.10 ile denendi.

## Sonuçlar

| Model | Doğruluk (Accuracy) | Kesinlik (Precision) | Duyarlılık (Recall) | F1 | Doğru normal (TN) | Yanlış alarm (FP) | Kaçan (FN) | Yakalanan (TP) |
|---|---|---|---|---|---|---|---|---|
| Hep çoğunluk sınıfı | 0.990 | 0.000 | 0.000 | 0.000 | 4950 | 0 | 50 | 0 |
| Lojistik regresyon | 0.990 | 0.500 | 0.060 | 0.107 | 4947 | 3 | 47 | 3 |
| Lojistik regresyon + class_weight | 0.859 | 0.063 | 0.940 | 0.117 | 4246 | 704 | 3 | 47 |

![Önce ve sonra confusion matrix](outputs/confusion_matrix.png)

![Metrik karşılaştırması](outputs/metrik_grafigi.png)

### Sonuç tek bir veriye mi bağlı?

Aynı deney 10 farklı tohumla (1-10) tekrarlandı. Ortalamalar:

| Model | Doğruluk (Accuracy) | Kesinlik (Precision) | Duyarlılık (Recall) | F1 |
|---|---|---|---|---|
| Hep çoğunluk sınıfı | 0.990 | 0.000 | 0.000 | 0.000 |
| Lojistik regresyon | 0.995 | 0.903 | 0.566 | 0.661 |
| Lojistik regresyon + class_weight | 0.927 | 0.176 | 0.930 | 0.282 |

`class_weight` recall'u 10 denemenin 10'unda yükseltti, F1'i ise 10'unda da düşürdü. Yani ücretsiz bir iyileştirme değildir: daha çok sahtekârlık yakalar, karşılığında daha çok yanlış alarm verir.

### Neden %99 doğruluk iyi değil?

Testteki 5000 işlemin yalnızca 50 tanesi sahtekârlık olduğu için, her işleme "normal" diyen model %99.0 doğruluk alır. Ancak bu model hiçbir sahtekârlığı yakalayamaz; duyarlılığı (recall) ve F1 değeri 0'dır. Doğruluk her doğru tahmini eşit saydığı için sonucu 4950 normal işlem belirler, sahtekârlıktaki hatalar görünmez. class_weight kullanan modelin doğruluğu %85.9 olsa da 50 sahtekârlıktan 47 tanesini yakalar; bedeli 704 yanlış alarmdır. Bu yüzden dengesiz veride doğruluğa tek başına bakılmaz; kesinlik (precision), duyarlılık, F1 ve confusion matrix birlikte okunur.

## Katman, maliyet ve risk

### Hangi veri, hangi servis?

Veri sentetiktir (bkz. *Veri kaynağı*). Proje hiçbir bulut servisi, ücretli API ya da API anahtarı kullanmaz. Yalnızca açık kaynak Python kütüphaneleriyle (scikit-learn, pandas, matplotlib) bilgisayarda çalışır.

### Hangi katman?

Proje yapay zekâ (model) katmanındadır: veriden karar veren bir model kurar ve bu modelin başarısını ölçer. Bir bankada bu model, işlemleri kaydeden veri katmanıyla müşterinin gördüğü uygulama katmanı arasında çalışırdı. Buluta taşınacak olsaydı en uygun hizmet modeli PaaS olurdu: kod ve veri bizde kalır, sunucuyu ve işletim sistemini sağlayıcı yönetir. Program birkaç saniyede biten küçük bir iş olduğu için sanal makine kiralamak (IaaS) gereksizdir.

### Maliyet ne olur?

**Hesaplama maliyeti 0 TL'dir.** Ücretli servis kullanılmadı. Program bu bilgisayarda ilk çalıştırmada yaklaşık 18 saniye, sonraki çalıştırmalarda yaklaşık 3 saniye sürdü.

**Asıl maliyet modelin hatalarıdır.** Kaçan bir sahtekârlık (FN) para kaybıdır. Yanlış alarm (FP) ise bir çalışanın işlemi incelemesi ve müşterinin rahatsız olması demektir. 42 tohumunda class_weight, kaçan sahtekârlığı 47'den 3'e indirdi (44 eksik), yanlış alarmı ise 3'ten 704'e çıkardı (701 fazla). Yani class_weight ancak kaçan bir sahtekârlık, bir yanlış alarmdan 701 / 44 ≈ 16 kat daha pahalıysa toplamda daha ucuza gelir. 10 tohumda bu eşik 9.6 ile 70 kat arasında değişti. Bu yüzden ağırlık, kurumun kendi maliyetlerine göre seçilmelidir.

### Risk ve KVKK?

- **Projede kişisel veri yok.** Veri kodla üretildiği için hiçbir gerçek kişiyle ilişkili değildir; KVKK'nın 3. maddesindeki "kişisel veri" tanımına girmez. Depoda API anahtarı veya şifre yoktur; `.env` dosyası `.gitignore` ile depo dışında tutulur.
- **Gerçek veriyle KVKK yükümlülükleri başlar.** Banka işlemleri kişisel veridir. İşlemek için açık rıza ya da kanundaki diğer şartlardan biri gerekir (madde 5). Veri mümkünse anonim hâle getirilmeli (madde 3) ve korunmalıdır (madde 12). Yurt dışındaki bir bulut sunucusuna yüklenecekse yurt dışına aktarım kurallarına uyulmalıdır (madde 9).
- **Otomatik karar riski.** Model bir müşterinin kartını tek başına bloke ederse, kişi yalnızca otomatik sistemle verilen bu karara itiraz edebilir (madde 11/1-g). Bu yüzden alarmlara son kararı bir çalışan vermelidir. class_weight modelinin 704 yanlış alarmı, bu incelemenin iş yükünü gösterir.
- **Model eskiyebilir.** Sahtekârlar zamanla davranış değiştirir; model düzenli aralıklarla yeni veriyle yeniden ölçülmelidir.

## Sınırlılıklar

1. **Veri sentetik.** Gerçek sahtekârlık verisinde eksik değer, zamanla değişen davranış ve kategorik bilgi bulunur; buradaki sayılar gerçek bir sisteme taşınamaz.
2. **Testte yalnızca 50 sahtekârlık var.** Tek bir işlemin farklı tahmin edilmesi recall'u 0.02 değiştirir.
3. **Ana örnek zor bir veri.** 42 tohumunda ağırlıksız modelin recall değeri 0.06, 10 tohumun ortalamasında ise 0.566'dır. Ana tablo, tohum kontrolüyle birlikte okunmalıdır.
4. **Yalnızca lojistik regresyon denendi.** Karar eşiği 0.5'te bırakıldı; eşik ayarı ve başka modeller kapsam dışıdır.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `dogruluk_tuzagi.py` | Projenin tüm kodu |
| `outputs/metrik_tablosu.csv` | Önce/sonra metrik tablosu |
| `outputs/confusion_matrix.png` | İki confusion matrix |
| `outputs/metrik_grafigi.png` | Metriklerin karşılaştırması |
| `outputs/aciklama.md` | 5 cümlelik açıklama |
| `outputs/tohum_kontrolu.csv` | 10 tohumun ayrı ayrı sonuçları |
| `docs/akis_semasi.png` | Akış şeması |
| `rapor/rapor.pdf` | Proje raporu |
| `NOTLAR.md` | Ne denedim, ne yanlış gitti, nasıl düzelttim |

## Akış şeması

![Akış şeması](docs/akis_semasi.png)

## Kaynaklar

Erişim tarihi: 15.12.2026

- [make_classification](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_classification.html)
- [DummyClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html)
- [LogisticRegression ve class_weight](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [precision_score ve zero_division](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_score.html)

Erişim tarihi: 23.12.2026

- [6698 sayılı Kişisel Verilerin Korunması Kanunu (mevzuat.gov.tr)](https://www.mevzuat.gov.tr/mevzuatmetin/1.5.6698.pdf)
