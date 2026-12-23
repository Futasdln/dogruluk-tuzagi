# Ne denedim, ne yanlış gitti, nasıl düzelttim

Bu projede yapay zekâ aracı (Claude) kullandım. Kodu satır satır okudum ve her adımı kendim çalıştırarak kontrol ettim.

**1. Sahtekârlık oranı %1 çıkmadı.** `make_classification` fonksiyonuna `weights=[0.99]` verdim, ama sahtekârlık oranı %1 yerine %1.59 çıktı. Sebebi `flip_y` parametresiymiş: varsayılan değeri 0.01 ve etiketlerin %1'ini rastgele değiştiriyor. `flip_y=0` yazınca oran tam %1 oldu.

**2. Gerçek model de tuzağa düştü.** Lojistik regresyonun, hep "normal" diyen modelden açıkça iyi çıkacağını düşünüyordum. İkisi de %99 doğruluk aldı; lojistik regresyon 50 sahtekârlıktan yalnızca 3'ünü yakaladı. Bunu doğruluğa bakarak değil, duyarlılığa (0.06) bakınca fark ettim. Bu yüzden ağırlıksız modeli de tabloya ayrı bir satır olarak ekledim.

**3. class_weight çok fazla yanlış alarm verdi.** `class_weight="balanced"` ile 50 sahtekârlıktan 47'si yakalandı, ama 704 normal işlem de yanlışlıkla işaretlendi. Ağırlığı elle `{0: 1, 1: 10}` yapınca yanlış alarm 117'ye indi, ama yakalanan sahtekârlık da 20'ye düştü. Buradan yakalamakla yanlış alarm arasında bir denge olduğunu öğrendim. Yine de "balanced" ayarında kaldım: 10 sayısını test sonucuna bakarak seçseydim modeli test verisine göre ayarlamış olurdum, "balanced" ise ağırlığı sadece sınıf sayılarından hesaplıyor.

**4. Tek bir veriye bakmak beni yanıltıyordu.** 42 tohumunda class_weight F1'i 0.107'den 0.117'ye çıkardı; ben de raporda "F1'i de iyileştiriyor" yazacaktım. Deneyi 10 farklı tohumla tekrarlayınca F1'in 10'unda da düştüğünü, duyarlılığın ise 10'unda da yükseldiğini gördüm. Bunun için koda `tohum_kontrolu()` fonksiyonunu ekledim ve yorumumu buna göre değiştirdim.

**5. İlk kod sunumda açıklanamayacak kadar uzundu.** Kodun ilk hâli 250 satırdı ve anlatması zor kısımları vardı. Fonksiyonları azalttım, değişken adlarını ve tablo başlıklarını Türkçe yaptım, her adımın üstüne kısa bir yorum ekledim. Kod 180 satıra indi; sonuçların değişmediğini, yeni tabloyu eski tabloyla karşılaştırarak kontrol ettim.

**6. Terminalde bir satır görünmedi.** Bir çalıştırmada "10 farklı verinin ortalaması" tablosunda "Hep çoğunluk sınıfı" satırı ekranda yoktu. Önce kodda hata var sandım, ama programın çıktısını kontrol edince satırın yazıldığını gördüm; sorun terminalin görüntüsündeydi. Terminali temizleyip yeniden çalıştırınca satır göründü.

**7. Hocanın sunum sorularının yarısı projede yoktu.** Hoca derste her sunumun şu altı soruyu cevaplaması gerektiğini söyledi: problem, veri/servis, katman, başarı ölçütü, maliyet, risk ve KVKK. Projemi bu listeye göre tekrar okuyunca problem, veri ve ölçütün olduğunu, ama katman, maliyet ve KVKK'nın hiç yazılmadığını gördüm. Rapora "Katman, maliyet ve risk" bölümü, sunuma da bir slayt ekledim. Aynı bölümü README'ye de eklemiştim, ama bunlar sunumda sorulacak konular olduğu ve README'nin kısa kalması gerektiği için sonra çıkardım. Maliyet kısmını tahminle değil, kodun ürettiği hata sayılarıyla hesapladım: 42 tohumunda class_weight, ancak kaçan bir sahtekârlık bir yanlış alarmdan yaklaşık 16 kat pahalıysa daha ucuza geliyor.
