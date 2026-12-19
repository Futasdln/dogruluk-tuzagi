# DOĞRULUK (ACCURACY) TUZAĞI
# Verinin %1'i sahtekârlıksa, hep "normal" diyen model bile %99 doğruluk alır.

from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# AYARLAR
ORNEK_SAYISI = 20000
SAHTE_ORANI = 0.01  # %1 sahtekârlık
SINIF_AYRIMI = 1.5  # büyüdükçe problem kolaylaşır
TEST_ORANI = 0.25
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


# ANA PROGRAM
def main():
    X_egitim, X_test, y_egitim, y_test = veri_hazirla(TOHUM)

    # Hep "normal" diyen model: veriye bakmaz, en çok gördüğü sınıfı söyler
    cogunluk = DummyClassifier(strategy="most_frequent")
    cogunluk.fit(X_egitim, y_egitim)
    tahmin = cogunluk.predict(X_test)

    # Testteki sahtekârlıklardan kaçına "sahtekârlık" dendi?
    yakalanan = (tahmin[y_test == 1] == 1).sum()

    print(f"Testteki işlem sayısı: {len(y_test)}")
    print(f"Testteki sahtekârlık sayısı: {y_test.sum()}")
    print(f"Hep 'normal' diyen modelin doğruluğu: %{accuracy_score(y_test, tahmin) * 100:.1f}")
    print(f"Yakalanan sahtekârlık: {yakalanan} / {y_test.sum()}")


main()
