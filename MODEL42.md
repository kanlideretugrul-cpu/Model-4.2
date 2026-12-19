# CE491 • Model 4.2 | Deneysel kart ölçümü
Bu sürüm için önce bu belgeyi okuyun. Diğer kurulum notları eski sürümlere aittir.

## Başlatma
Güncelleme paketi Model 4 veya 4.1'in kök klasörüne açılır. Eski dosyaları değiştirir.
Önce ayrı bir kopya veya GitHub dalı kullanın. Tam paket tek başına yeterlidir.
Python 3.12 sanal ortamında paket klasöründen çalıştırın.

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Streamlit Cloud için ana dosya app.py. Mevcut Supabase şeması değişmedi.
Bağlantı olmadan ölçüm yapılabilir. Anahtarları depoya koymayın.
Model 4.1 öncelik kuralları ve bina değerlendirmesi korunur. Ağırlıklar değişmedi.

## İlk deneme
Eleman hasarı ekranından ornek_sentetik.png dosyasını yükleyin. ArUco kartı ve Sağ seçin.
Örnek gerçek bir bina değildir. Kart 50 mm ve aynı düzlem varsayımıyla sentetik oluşturuldu.
Bu deney için kart onayını işaretleyip Hasarı analiz et düğmesine basın.
Kart kimliği 23, sözlük DICT_4X4_50. Turuncu çerçeve kartı, yeşil çerçeve ölçülen alanı gösterir.
Örnek çizginin yatay kalınlığı 6 piksel, ölçeği 20 px/mm, nominal genişliği 0,30 mm.
Düzensiz çizginin dik kesitleri değişebilir. Eğitim veya bağımsız başarı testi için kullanmayın.

## Gerçek deney
PDF'yi A4 ve %100 ile yazdırın. Siyah karenin ENİNİ VE BOYUNU doğrulayın.
70 mm dış kesim çizgisini izleyin. Güvenli laboratuvar numunesinde tek kart kullanın.
Önce genel fotoğrafı, sonra aynı elemanın kartlı yakın çekimini yüklemek tercih edilir.
Kartın ÜST oku yukarı kabul edilir. Yönü buna göre seçin. Renkli çerçeveyi kontrol edin.
Seçilen kenardan 3 mm sonra başlayan 50 × 50 mm alan tamamen kadraja girmeli.
Kamera orijinal dosyasını kullanın. En fazla 15 MB ve 40 megapiksel. Görüntüyü büyütmeyin.
Ölçüm için orijinalde yaklaşık 15 px/mm veya üstünü hedefleyin. Bu bir deneysel kalite filtresidir.
Lens distorsiyonu, düzlem farklılıkları ve baskı ölçeği otomatik doğrulanamaz.
Referans yoksa Yalnız piksel kullanın. Bilinen referans modunda 1600 px sınırı sürer.

## Yorumlama
Kart homografisi ile yerel düzlem düzeltilir. DeepCrack iskeletine dik kesitler ve koyu kenarların
ayrı eşiklenmesiyle elde edilen kesitler karşılaştırılır. Beş yakın kesitin medyanlarının en büyüğü
raporlanır. Bu değer fiziksel maksimumu garanti etmez. Dal, gölge, boşluk ve doku hata yaratır.
Hiç ölçüm alınamaması hasarsızlık göstermez. Tek piksel farkına dayanan uyarı belirsizlik hesabı değildir.
Otomatik kart tahmini sınıfı veya bina kaydını değiştirmez. Fiziksel ölçüm için Manuel ölçüm kullanın.
CSV ile sonuçları indirin. Aynı noktaları çatlak ölçerle kontrol edip ölçülemeyenleri de raporlayın.
Başarı ekranı kartın doğruluğunu ölçmez. Araştırma prototipidir. Güvenlik kararı için kullanılmaz.
