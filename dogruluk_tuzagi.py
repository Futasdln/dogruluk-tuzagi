# DOĞRULUK (ACCURACY) TUZAĞI
# Verinin %1'i sahtekârlıksa, hep "normal" diyen model bile %99 doğruluk alır.

import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# AYARLAR
ORNEK_SAYISI = 20000
SAHTE_ORANI = 0.01  # %1 sahtekârlık
SINIF_AYRIMI = 1.5  # büyüdükçe problem kolaylaşır
TEST_ORANI = 0.25
SINIF_AGIRLIGI = "balanced"
TOHUM = 42  # aynı tohum = aynı sonuç

# Tablodaki sütun adları
METRIKLER = ["Doğruluk", "Kesinlik", "Duyarlılık", "F1"]
SAYILAR = ["Doğru normal", "Yanlış alarm", "Kaçan", "Yakalanan"]


# Sahte veriyi üretir, eğitim ve test olarak böler
def veri_hazirla(tohum):
    # X = işlemlerin özellikleri, y = etiket (0: normal, 1: sahtekârlık)
    X, y = make_classification(
        n_samples=ORNEK_SAYISI,
        n_features=10,  # toplam özellik
        n_informative=5,  # işe yarayan özellik
        n_redundant=2,  # diğerlerinden türetilen özellik
        weights=[1 - SAHTE_ORANI],  # normal işlemlerin oranı
        flip_y=0,  # etiketleri rastgele bozma
        class_sep=SINIF_AYRIMI,
        random_state=tohum,
    )
    # stratify=y: iki parçada da %1 oranı korunur
    return train_test_split(X, y, test_size=TEST_ORANI, stratify=y, random_state=tohum)


# Bir modeli eğitir ve test verisinde ölçer
def model_olc(model, veri):
    X_egitim, X_test, y_egitim, y_test = veri

    # Eğit, sonra hiç görmediği veride tahmin yap
    model.fit(X_egitim, y_egitim)
    tahmin = model.predict(X_test)

    # Matrisin 4 hücresi sırayla: TN, FP, FN, TP
    tn, fp, fn, tp = confusion_matrix(y_test, tahmin).ravel()

    return {
        "Doğruluk": accuracy_score(y_test, tahmin),
        # Hiç "sahtekârlık" denmezse sıfıra bölme olur, 0 yaz
        "Kesinlik": precision_score(y_test, tahmin, zero_division=0),
        "Duyarlılık": recall_score(y_test, tahmin),
        "F1": f1_score(y_test, tahmin),
        "Doğru normal": tn,
        "Yanlış alarm": fp,
        "Kaçan": fn,
        "Yakalanan": tp,
    }


# Üç modeli aynı veride karşılaştırır
def modelleri_karsilastir(tohum):
    veri = veri_hazirla(tohum)

    # 1) Hep "normal" der  2) Gerçek model  3) Sahtekârlığa ağırlık veren model
    cogunluk = DummyClassifier(strategy="most_frequent")
    agirliksiz = LogisticRegression(max_iter=1000)
    agirlikli = LogisticRegression(max_iter=1000, class_weight=SINIF_AGIRLIGI)

    sonuclar = {
        "Hep çoğunluk sınıfı": model_olc(cogunluk, veri),
        "Lojistik regresyon": model_olc(agirliksiz, veri),
        "Lojistik regresyon + class_weight": model_olc(agirlikli, veri),
    }
    # Her model tabloda bir satır olur
    return pd.DataFrame.from_dict(sonuclar, orient="index")


# Önce ve sonra matrislerini yan yana çizer
def matrisleri_ciz(once, sonra):
    sekil, (sol, sag) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")

    for satir, alan, baslik in [
        (once, sol, "ÖNCE: Hep çoğunluk sınıfı"),
        (sonra, sag, "SONRA: class_weight"),
    ]:
        # 4 sayıyı 2x2 tabloya çevir ve çiz
        matris = satir[SAYILAR].to_numpy(dtype=int).reshape(2, 2)
        cizim = ConfusionMatrixDisplay(matris, display_labels=["Normal", "Sahtekârlık"])
        cizim.plot(ax=alan, cmap="Blues", colorbar=False, values_format="d")
        alan.set(title=baslik, xlabel="Tahmin", ylabel="Gerçek")

    sekil.savefig("outputs/confusion_matrix.png", dpi=150)


# Dört metriği çubuk grafikle gösterir
def grafik_ciz(tablo):
    # .T satır ve sütunu değiştirir: yatayda metrikler olur
    alan = tablo[METRIKLER].T.plot.bar(
        figsize=(10, 5), rot=0, width=0.8, color=["#257de0", "#f47230", "#00b894"]
    )
    # Çubukların üstüne değerini yaz
    for cubuklar in alan.containers:
        alan.bar_label(cubuklar, fmt="%.2f")

    alan.set(title="Üç modelin karşılaştırması", ylim=(0, 1.3))
    alan.legend(loc="upper right")
    alan.figure.savefig("outputs/metrik_grafigi.png", dpi=150)


# "Neden %99 doğruluk iyi değil?" sorusunu 5 cümlede yanıtlar
def aciklama_yaz(once, sonra):
    sahte = once["Kaçan"] + once["Yakalanan"]
    normal = once["Doğru normal"] + once["Yanlış alarm"]

    metin = (
        f"Testteki {normal + sahte:.0f} işlemin yalnızca {sahte:.0f} tanesi sahtekârlık olduğu için, "
        f"her işleme \"normal\" diyen model %{once['Doğruluk'] * 100:.1f} doğruluk alır. "
        f"Ancak bu model hiçbir sahtekârlığı yakalayamaz; duyarlılığı (recall) ve F1 değeri 0'dır. "
        f"Doğruluk her doğru tahmini eşit saydığı için sonucu {normal:.0f} normal işlem belirler, "
        f"sahtekârlıktaki hatalar görünmez. "
        f"class_weight kullanan modelin doğruluğu %{sonra['Doğruluk'] * 100:.1f} olsa da "
        f"{sahte:.0f} sahtekârlıktan {sonra['Yakalanan']:.0f} tanesini yakalar; "
        f"bedeli {sonra['Yanlış alarm']:.0f} yanlış alarmdır. "
        f"Bu yüzden dengesiz veride doğruluğa tek başına bakılmaz; "
        f"kesinlik (precision), duyarlılık, F1 ve confusion matrix birlikte okunur."
    )
    with open("outputs/aciklama.md", "w", encoding="utf-8") as dosya:
        dosya.write("# Neden %99 doğruluk iyi değil?\n\n" + metin + "\n")
    return metin


# Deneyi 10 farklı veriyle tekrarlar, ortalamasını alır
def tohum_kontrolu():
    tablolar = [modelleri_karsilastir(tohum) for tohum in range(1, 11)]
    # Tabloları alt alta ekle (başına tohum numarası yaz) ve kaydet
    hepsi = pd.concat(tablolar, keys=range(1, 11))
    hepsi.round(3).to_csv("outputs/tohum_kontrolu.csv", encoding="utf-8-sig")
    # Aynı modelin satırlarını ortala
    return hepsi.groupby(level=1, sort=False)[METRIKLER].mean()


# ANA PROGRAM
def main():
    os.makedirs("outputs", exist_ok=True)

    # Modelleri karşılaştır ve tabloyu kaydet
    tablo = modelleri_karsilastir(TOHUM)
    tablo.round(3).to_csv("outputs/metrik_tablosu.csv", encoding="utf-8-sig")

    # İlk satır "önce", son satır "sonra" modelidir
    once = tablo.iloc[0]
    sonra = tablo.iloc[-1]

    matrisleri_ciz(once, sonra)
    grafik_ciz(tablo)
    metin = aciklama_yaz(once, sonra)
    ortalama = tohum_kontrolu()

    print(tablo.round(3).to_string())
    print("\n10 farklı verinin ortalaması:")
    print(ortalama.round(3).to_string())
    print("\n" + metin)


main()
