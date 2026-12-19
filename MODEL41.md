# CE491 • Model 4.1
Model 4 (15981df57d7aee41b04da3faa0454e4d32f4d9e0) üzerine karar kuralları güncellemesi.
Eğitim ağırlıkları, bina hesapları ve Supabase şeması aynıdır. Eski raporlar önceki eğitim sonuçlarıdır.
Önceki sürümün README ve MODEL4_KURULUM belgeleri tarihsel bilgi içindir.

## Kurulum
Mevcut Model-4 deposunda ayrı bir dal açın. Küçük güncelleme ZIP'ini açıp dosyaları dalın köküne koyun.
app.py, building_ui.py ve yolo_engine.py değişir. element_rules.py, test_element_rules.py ve bu belge eklenir.
Streamlit'te test için bu dalı ve app.py dosyasını seçin. Mevcut veritabanını kullanacaksanız SQL'i tekrar çalıştırmayın.
Yeni bir uygulama mevcut Secrets bilgilerini otomatik devralmaz. Anahtarları depoya eklemeyin.
Depo bağlantısı olmadan eleman analizi kullanılabilir. Canlı kayıtları etkilememek için testleri kayıt yapmadan yürütün.
Tam ZIP için Python 3.12 ortamında kök dizinde python -m pip install -r requirements.txt
ve ardından python -m streamlit run app.py komutlarını kullanın. .part dosyalarını uygulama kendisi okur.

## Eleman ekranı
1. Fotoğrafı ekleyin. YOLO'nun gösterdiği her ek hasar türünü inceleyin. Aynı türden birden fazla kutu varsa elemanın tamamını göz önünde bulundurun.
2. Eksik bulguları elle ekleyin. Açık donatı için deprem kaynaklı kabuk kaybını doğrulayın.
3. Burkulmada ölçüm veya mühendis doğrulamasıyla C/D ayrımı yapın. RBM için δ/s < 0,05 ve δ < 15 mm C, eşiklerden herhangi birinin aşılması D. Sınır veya eksik veride kesin ayrım yapılamıyorsa kayıt bekler.
4. Tek hasar çatlaksa en geniş deprem kaynaklı taşıyıcı beton çatlağını mm olarak girip iki kutuyu onaylayın. 0,3 mm A verir. Değerlendirilemeyen görüntüye sınıf verilmez.
5. Burkulma veya D adayı varsa SDNET ve DeepCrack atlanır. Manuel genişlik girildiğinde de otomatik ölçüm çalışmaz.
6. Alt sınır uygulandığında daha yüksek görsel tahmin korunur. Sadece çatlak onayı ölçümü doğrudan uygular. Girdi değişince tekrar analiz edin.
7. Otomatik test ekranı mühendis onaylı akışı ölçmez. İnceleme bekleyen adaylar sonuçsuz sayılır. Eski başarı oranlarıyla doğrudan karşılaştırmayın.

Dayanak: https://www.resmigazete.gov.tr/eskiler/2025/06/20250622-1-1.pdf bölüm 2.1.
Araştırma prototipidir. Resmî hasar, güvenlik veya binaya giriş kararı vermez.
