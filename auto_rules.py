"""One shared decision path for the interactive page and accuracy tests."""
from decision_r2 import band,card_check

DAMAGE_D={'core_crushing','rebar_fracture','permanent_axial_shortening','permanent_shear_deformation'}
DAMAGE_B={'exposed_rebar','cover_crushing','cover_spalling'}

def assess(raw,rows,width,card,pixel):
    labels={d['class'] for d in rows}
    out=dict(ham_tahmin=raw,girilen_mm=width,catlak_analizi='Atlandı',kullanilan_mm=None)
    def done(g,reason,source,review=False):
        out.update(nihai_sinif=g,gerekce=reason,kaynak=source,kontrol=review or g is None)
        return out
    if raw not in ('O','A','B','C','D'):
        return done(None,'Görüntü değerlendirilemedi. Yeni fotoğraf gerekli.','Görüntü')
    strong={d['class'] for d in rows if d['confidence']>=.50}
    if raw=='D' or strong & DAMAGE_D or 'rebar_buckling_severe' in strong:
        return done('D','Ağır hasar adayı. Çatlak ölçümü atlandı. Sahada doğrulayın.','YOLO' if strong & (DAMAGE_D|{'rebar_buckling_severe'}) else 'MRDenseNet')
    if labels & DAMAGE_D or 'rebar_buckling_severe' in labels:
        return done(None,'Ağır hasar şüphesi. Düşük skorlu tespit nedeniyle çatlak analizi durdu.','YOLO')
    if 'rebar_buckling_mild' in strong or ('rebar_buckling' in labels and raw=='C'):
        return done('C','Burkulma adayı. Çatlak analizi atlandı. Burkulma şiddeti sahada doğrulanmalı.','Yapısal bulgu ve görsel tahmin',True)
    if labels & {'rebar_buckling','rebar_buckling_mild'}:
        return done(None,'Donatı burkulması adayı var. Şiddeti fotoğraftan belirlenemedi. Çatlak analizi atlandı.','YOLO')
    if width is not None:
        g=band(width)
        if not g:raise ValueError('Genişliği pozitif girin veya boş bırakın.')
        out['kullanilan_mm']=width
        if g=='A' and strong & DAMAGE_B:
            return done('B','Beton veya donatı hasarı adayı ölçümün üzerinde. Bulguyu doğrulayın.','YOLO ve manuel ölçüm',True)
        return done(g,'Girilen çatlak genişliği esas alındı.'+(' Görsel tahmin daha ağır. Ek hasarı kontrol edin.' if 'OABCD'.index(raw)>'OABCD'.index(g) else ''),'Manuel ölçüm', 'OABCD'.index(raw)>'OABCD'.index(g) or bool(labels & DAMAGE_B))
    if labels & DAMAGE_B:
        if not strong & DAMAGE_B:
            return done(None,'Ek hasar şüphesi var. Tek çatlak varsayımıyla ölçüm yapılmadı.','YOLO')
        return done('C' if raw=='C' else 'B','Kabuk betonu veya donatı hasarı adayı var. Otomatik çatlak ölçümü atlandı.','YOLO ve MRDenseNet',True)
    try:
        c=card()
    except ValueError as exc:
        out['kart_uyari']=str(exc)
        c=None
    if c is not None:
        out.update(_detail=c,catlak_analizi='ArUco',kenar_mm=c.get('kart_tahmin_mm'),maske_mm=c.get('maske_kesit_mm'))
        if c.get("yontem")=="subpixel":
            out.update(profil_medyan_mm=c.get("profil_medyan_mm"),kesit_sayisi=c.get("kesit_sayisi"),
                       tarama_payi_mm=c.get("tarama_payi_mm"),sinir_yakin=c.get("sinir_yakin"))
            w=c.get("kart_tahmin_mm")
            if not c.get("olcum_adayi_uygun") or not band(w):
                return done(None,"Yeterli sayıda güvenilir kesit bulunamadı. Daha yakın çekin veya ölçüm girin.","ArUco")
            if c.get("sinir_yakin",True):
                return done(None,"Ölçüm sınıf sınırına yakın. Çatlakölçer ile doğrulayıp genişliği girin.","ArUco")
        else:
            w=card_check(c)
        if w:
            out['kullanilan_mm']=w
            if raw==band(w):
                return done(raw,'Ölçüm kalite kontrolünü geçti. MRDenseNet aynı sınıfı önerdi.','ArUco ve MRDenseNet')
            return done(None,f'Kart ölçümü {band(w)}, görsel model {raw} öneriyor. Fiziksel genişliği girin.','Ölçüm uyuşmazlığı')
        return done(None,'Kart ölçümü yetersiz veya iki ölçüm uyuşmuyor. Fiziksel genişliği girin.','ArUco')
    p=pixel()
    out.update(_detail=p,catlak_analizi='Piksel')
    if raw=='O' and (p['segment_catlak_adayi'] or p['sdnet_catlak_adayi'] or 'concrete_crack' in labels):
        return done(None,'Çatlak adayı görüldü. Ölçek bulunamadı. Kartlı fotoğraf veya ölçülmüş genişlik gerekli.','Piksel')
    return done(raw,'Kullanılabilir ölçek yok. Yalnız görsel model tahmini.','MRDenseNet',True)
