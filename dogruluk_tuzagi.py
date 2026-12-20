# DOĞRULUK (ACCURACY) TUZAĞI
# Verinin %1'i sahtekârlıksa, hep "normal" diyen model bile %99 doğruluk alır.

import os

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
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


# ANA PROGRAM
def main():
    os.makedirs("outputs", exist_ok=True)

    # Modelleri karşılaştır ve tabloyu kaydet
    tablo = modelleri_karsilastir(TOHUM)
    tablo.round(3).to_csv("outputs/metrik_tablosu.csv", encoding="utf-8-sig")

    print(tablo.round(3).to_string())


main()
