import io, json, zipfile, unicodedata
from pathlib import PurePosixPath, Path
from aruco_scale import analyze_card, DIRECTIONS
import pandas as pd
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from engine import Engine, MODEL, LABELS, REJECT, pixel_hash, normalize_label, parse_optional_width, norm
from crack_engine import CrackEngine, reference_scale, auto_grade
from yolo_engine import review, detect_damage, NAMES as DAMAGE_NAMES
from element_rules import decide, skip_cracks, pending_types
import hashlib
from building_ui import record_element, show_building
import project_storage as storage
from dashboard_ui import apply_theme, page_intro, result_card, grade_chart, step_label, accuracy_chart, grade_legend, confusion_heatmap

st.set_page_config(page_title='C491 / Hasar tespiti', page_icon='🏗️', layout='wide')
apply_theme()
NAMES={**{c:f'{c} sınıfı' for c in LABELS[:-1]},'O':'O — Hasarsız (görsel tahmin)',REJECT:'Değerlendirilemez'}
EXT={'.jpg','.jpeg','.png','.bmp','.webp','.tiff','.tif'}
MAX_BYTES=15*1024*1024
@st.cache_resource(show_spinner='Eğitilmiş model ve CNN ağırlıkları yükleniyor…')
def get_engine(): return Engine()
@st.cache_resource(show_spinner='SDNET ve DeepCrack ağırlıkları yükleniyor…')
def get_cracks(): return CrackEngine()
@st.cache_data
def known_hashes():
    d=pd.read_csv(MODEL/'known_hashes.csv',dtype=str)
    result=dict(zip(d.image_hash,d.split))
    for path in [MODEL/'sdnet/split_manifest.csv',MODEL/'deepcrack/train_manifest.csv',MODEL/'deepcrack/val_manifest.csv']:
        frame=pd.read_csv(path,dtype=str)
        for h in frame.loc[frame.split.isin(['train','val','valid']),'sha256']:
            result[h]='train'
    return result
def report(name): return json.loads((MODEL/'reports'/name).read_text())
def percent(x): return '—' if x is None else f'%{100*x:.2f}'
def csv_bytes(d): return d.to_csv(index=False).encode('utf-8-sig')
def filekey(s): return unicodedata.normalize('NFC',str(s).replace('\\','/').split('/')[-1]).strip().casefold()
def width_widget(key):
    return st.text_input('Ölçülmüş deprem kaynaklı beton çatlağı genişliği (mm) — opsiyonel',key=key,placeholder='Örn. 1,2 veya boş bırak',help='En geniş doğrulanmış taşıyıcı beton çatlağı. Sıva, rötre veya nedeni bilinmeyen çatlak için boş bırak.')
def read_image(data):
    if len(data)>MAX_BYTES: raise ValueError('Tek fotoğraf en fazla 15 MB olabilir.')
    return pixel_hash(data)

def evaluate(data,actual,width,name,seen,scale=None,confirmed=False,run_cracks=True):
    h=read_image(data); split=known_hashes().get(h,'yeni / eşleşmedi')
    if split in ('train','valid','val','excluded'): raise ValueError(f'Eğitim/doğrulama verisinde mevcut ({split}); teste alınmadı.')
    if h in seen: raise ValueError('Aynı piksel içeriği daha önce test edildi.')
    base=get_engine().predict(data,width)
    r={'foto_id':name,'gercek':actual,**base,'veri_kokeni':split,'image_hash':h,
       'model2_tahmin':base['uygulama_tahmini'],'otomatik_tahmin':None,'catlak_modulu_hata':None,
       'model2_durum':'manuel veya görsel'}
    try:
        rows,_=detect_damage(data)
        pending=pending_types(rows)
        r.update(yolo_tespit_sayisi=len(rows),yolo_hata=None,bekleyen=",".join(sorted(pending)))
    except Exception as exc:
        r.update(yolo_hata=str(exc),sinif_41=None,gerekce_41="YOLO çalışmadı")
        return r
    if run_cracks and not skip_cracks(width,(),pending):
        try:
            c=get_cracks().analyze(data,scale)
            r.update(c)
            r['otomatik_tahmin']=auto_grade(base['ham_tahmin'],c,confirmed)
            if width is None and r['otomatik_tahmin'] is not None:
                r['model2_tahmin']=r['otomatik_tahmin']
                r['model2_durum']='deneysel otomatik genişlik'
        except Exception as e:
            r['catlak_modulu_hata']=str(e)
            r['model2_durum']='çatlak modülü hata; Model 1B'
    else:r['model2_durum']='çatlak modülü çalıştırılmadı'
    r.update(decide(base["ham_tahmin"],r["model2_tahmin"],width,pending=pending,
                    auto=r.get("otomatik_aday_mm") if confirmed else None))
    return r

def result_table(rows):
    if not rows:
        st.info('Henüz test sonucu yok. Tekli veya toplu bir test başlatınca başarı oranı burada görünecek.')
        return
    d=pd.DataFrame(rows)
    structural=d[d.gercek.isin(['O','A','B','C','D'])].copy()
    valid=structural[structural.sinif_41.notna()] if 'sinif_41' in structural else structural.iloc[0:0]
    correct=int(valid.gercek.eq(valid.sinif_41).sum()) if len(valid) else 0
    st.subheader('Model 4.1 — genel başarı oranı')
    if len(structural):
        result_card('Model 4.1 · genel başarı oranı',f'%{100*correct/len(structural):.2f}',None,f'{correct} / {len(structural)} doğru tahmin')
        a,b,c=st.columns(3)
        a.metric('Test fotoğrafı',len(structural))
        b.metric('Doğru tahmin',correct)
        c.metric('Yanlış / sonuç yok',len(structural)-correct)
        accuracy_chart(correct,len(structural))
        st.caption(f'{correct}/{len(structural)} doğru; YOLO hataları başarısız sayılır. X gerçek etiketleri bu orana dahil değildir.')
    else:st.info('O/A/B/C/D etiketli test fotoğrafı yok.')
    st.caption('Bu oturumun test oranıdır. YOLO eğitim geçmişi ve bina bazında bağımsızlık doğrulanmadı; bağımsız saha başarısı değildir.')
    with st.expander('Ayrıntılı test raporu'):
        if len(valid):
            st.write('Başarılı işlem gören örnek sayısı:',len(valid))
            st.write('Macro F1 (işlenen örnekler):',percent(f1_score(valid.gercek,valid.sinif_41,labels=['O','A','B','C','D'],average='macro',zero_division=0)))
            matrix=pd.DataFrame(confusion_matrix(valid.gercek,valid.sinif_41,labels=LABELS),index=LABELS,columns=LABELS)
            st.markdown("**Confusion Matrix — sınıflandırma matrisi**")
            confusion_heatmap(matrix)
            st.dataframe(matrix)
        st.dataframe(d.drop(columns='image_hash'),hide_index=True)
    st.download_button('Test sonuçlarını indir (CSV)',csv_bytes(d),'CE491_Model41_test.csv','text/csv',key='download_results')


def yes(v):
    return norm(v) in ('evet','yes','true','1','1_0','onayli')
def load_labels(upload):
    data=io.BytesIO(upload.getvalue())
    if upload.name.lower().endswith('.xlsx'):
        book=pd.ExcelFile(data);df=pd.read_excel(book,sheet_name='Veriler' if 'Veriler' in book.sheet_names else 0,dtype=object)
    else:df=pd.read_csv(data,sep=None,engine='python',dtype=object,encoding='utf-8-sig')
    aliases={'photo_id':'foto_id','foto_adi':'foto_id','fotograf_adi':'foto_id','fotograf':'foto_id','filename':'foto_id','image':'foto_id','damage_class':'hasar_sinifi','class':'hasar_sinifi','sinif':'hasar_sinifi','gercek':'hasar_sinifi','catlak_genisligi':'catlak_genisligi_mm','crack_width_mm':'catlak_genisligi_mm','reference_mm':'referans_mm','reference_px':'referans_px'}
    df.columns=[aliases.get(norm(c),norm(c)) for c in df.columns]
    if df.columns.duplicated().any() or not {'foto_id','hasar_sinifi'}<=set(df):raise ValueError('Excel başlıkları foto_id, hasar_sinifi olmalı.')
    labels={};conflicts=set();errors=[]
    for _,r in df.iterrows():
        if pd.isna(r.foto_id) or pd.isna(r.hasar_sinifi):continue
        k=filekey(r.foto_id)
        try:
            pair=(normalize_label(r.hasar_sinifi),parse_optional_width(r.get('catlak_genisligi_mm')),reference_scale(r.get('referans_mm'),r.get('referans_px')),yes(r.get('beton_catlagi_onayli','')))
        except Exception as e:errors.append(f'{r.foto_id}: {e}');conflicts.add(k);continue
        if k in labels and labels[k]!=pair:conflicts.add(k);errors.append(f'{r.foto_id}: çelişkili etiket veya ölçüm.')
        labels[k]=pair
    for k in conflicts:labels.pop(k,None)
    return labels,errors
def zip_images(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        entries=[i for i in z.infolist() if not i.is_dir() and PurePosixPath(i.filename).suffix.lower() in EXT and '__MACOSX' not in i.filename]
        if len(entries)>300 or sum(i.file_size for i in entries)>250*1024*1024: raise ValueError('Bir test paketi en fazla 300 fotoğraf ve açılmış 250 MB olabilir. Küçük partilere ayırın.')
        for i in entries:
            if i.file_size>MAX_BYTES: yield i.filename,None; continue
            yield i.filename,z.read(i)


def show_original_reports():
    st.subheader('Eğitim raporları — farklı görevler')
    for folder,name,metrics in [
      (MODEL/'reports','Model 1B: hasar sınıflandırması',[('Accuracy','accuracy'),('Macro F1','macro_f1'),('Balanced Accuracy','balanced_accuracy')]),
      (MODEL/'sdnet','SDNET2018: çatlak var/yok',[('Accuracy','accuracy'),('Macro F1','macro_f1'),('Çatlak Recall','crack_recall')]),
      (MODEL/'deepcrack','DeepCrack: piksel segmentasyonu',[('Dice','dice'),('IoU','iou'),('Recall','recall'),('Pixel Accuracy','pixel_accuracy')])]:
        st.markdown('**'+name+'**')
        fname='test_selected_metrics.json' if folder.name=='reports' else 'test_metrics.json'
        try:
            m=json.loads((folder/fname).read_text());cols=st.columns(len(metrics))
            for c,(label,key) in zip(cols,metrics):c.metric(label,percent(m.get(key)))
            with st.expander(name+' — özgün test raporu'):
                cm=folder/('test_selected_confusion_matrix.csv' if folder.name=='reports' else 'test_confusion_matrix.csv')
                if cm.is_file():st.dataframe(pd.read_csv(cm,index_col=0),use_container_width=True)
                else:st.warning('Matris dosyası bulunamadı; test sayfası çalışmaya devam eder.')
                st.json(m)
        except (OSError,ValueError) as e:st.warning(f'Rapor okunamadı: {e}')
    st.info('Birleşik Model 2 için önceden ölçülmüş hasar sınıflandırma doğruluğu yoktur. Yukarıdaki raporlar ayrı görevleri gösterir.')
def reference_widgets(key):
    a,b=st.columns(2)
    mm=a.text_input('Referans uzunluğu (mm)',key=key+'mm',placeholder='Örn. 50')
    px=b.text_input('Aynı referans uzunluğu (piksel)',key=key+'px',placeholder='Örn. 200')
    return mm,px
def show_cracks(c):
    if not c:return
    a,b=st.columns(2)
    a.metric('SDNET çatlak aday yamaları',f"{c['sdnet_pozitif_yama']} / {c['sdnet_yama_sayisi']}")
    b.metric('Segmentasyon çatlak aday piksel oranı',percent(c['maske_piksel_orani']))
    st.caption('SDNET ve segmentasyon bağımsız çalışır. Negatif sonuç hasarsızlığı kanıtlamaz. Skorlar kalibre edilmiş olasılık değildir.')
    if c['sdnet_catlak_adayi']!=c['segment_catlak_adayi']:st.warning('İki çatlak modülü arasında uyuşmazlık var; görsel kontrol gerekli.')
    if '_overlay' in c:
        a,b=st.columns(2);a.image(c['_overlay'],caption='Segmentasyon maskesi – kırmızı aday bölgeler',width=300)
        b.image(c['_mask'],caption='Tahmin edilen piksel maskesi',width=300)
    st.caption(f"Orijinal: {c['orijinal_boyut']} · İşlenen: {c['analiz_boyutu']}")
    if c['yeniden_boyutlandirildi']:st.warning('Bellek sınırı nedeniyle görüntü küçültüldü. Bu analizde mm ölçümü kapalı. Ölçüm için en uzun kenarı en fazla 1600 piksel olan orijinal yakın çekim/kırpılmış fotoğraf kullan; referansı aynı görüntüden ölç.')
    table=pd.DataFrame({'Ölçüm':['Medyan','P95','Maksimum'],'px':[c['median_px'],c['p95_px'],c['max_px']],'mm (deneysel)':[c['median_mm'],c['p95_mm'],c['max_mm']]})
    st.dataframe(table.round(3),hide_index=True,use_container_width=True)
    if 'aruco_id' in c:return
    if c['otomatik_aday_mm'] is None:st.info('Otomatik genişlik sınıf kontrolüne uygun bulunmadı: ölçek, çözünürlük, maske veya örnek sayısı yetersiz olabilir.')
    elif 'aruco_id' not in c:st.caption('Maksimum maske genişliği deneysel adaydır; sıva çatlağı, birleşimler veya maske hataları sonucu büyütebilir. Fiziksel ölçümle doğrulanmalıdır.')

st.sidebar.markdown('''<div class="ce-brand"><strong style="font-size:1.42rem;letter-spacing:-.025em;line-height:1.25">C491 / Hasar tespiti</strong><small>MODEL 4.2 · ARAŞTIRMA PROTOTİPİ</small></div>''',unsafe_allow_html=True)
st.sidebar.caption('Deprem sonrası hasar değerlendirme')
DEPOT_READY=storage.gate()
# Sidebar navigation: native buttons, with session-persistent selection.
st.markdown("""<style>
[data-testid="stSidebar"] [data-testid="stButton"] button {
    width:100%; min-height:2.55rem; padding:.55rem .8rem;
    justify-content:flex-start; text-align:left;
    border:1px solid transparent; border-radius:7px;
    background:transparent; color:#e6edf6; box-shadow:none;
}
[data-testid="stSidebar"] [data-testid="stButton"] button p {
    color:#e6edf6; font-weight:500; text-align:left; margin:0;
}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
    background:#263e55; border-color:#405b75; color:white;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"],
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
    background:#36536e; border-color:#456783; color:white;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] p,
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] p {
    font-weight:650; color:white;
}
[data-testid="stSidebar"] [data-testid="stButton"] button:focus-visible {
    outline:2px solid #8dc8fa; outline-offset:2px;
}
</style>""",unsafe_allow_html=True)
MENU_PAGES = {
    "1": ("▣  Eleman hasarı", "1. Eleman hasar sınıfı"),
    "2": ("▥  Doğruluk oranı", "2. Doğruluk oranı"),
    "3": ("▤  Bina hasarı", "3. Bina hasar sınıfı"),
}
if st.session_state.get("ce491_nav_page") not in MENU_PAGES:
    st.session_state["ce491_nav_page"] = "1"

def select_nav_page(key):
    st.session_state["ce491_nav_page"] = key

st.sidebar.markdown("**İşlem seç**")
for nav_key, (nav_label, _) in MENU_PAGES.items():
    st.sidebar.button(
        nav_label, key=f"ce491_nav_{nav_key}",
        type="primary" if st.session_state["ce491_nav_page"] == nav_key else "secondary",
        use_container_width=True,
        on_click=select_nav_page, args=(nav_key,)
    )
page = MENU_PAGES[st.session_state["ce491_nav_page"]][1]
st.sidebar.divider()
st.sidebar.markdown('**SİSTEM**')
st.sidebar.caption('Ortak depo: '+('Yapılandırıldı' if DEPOT_READY else 'Kapalı'))
st.sidebar.caption('MRDenseNet · SDNET · DeepCrack · YOLO11s')
st.sidebar.caption('Gebze Teknik Üniversitesi · İnşaat Mühendisliği')
page_intro(page[0])
if page.startswith('1'):
    st.download_button("Referans kartını indir (PDF)",Path(__file__).with_name("CE491_ArUco_50mm.pdf").read_bytes(),"CE491_ArUco_50mm.pdf","application/pdf")
    if st.button('Yeni analiz / temizle'):
        st.session_state['single_id']=st.session_state.get('single_id',0)+1;st.session_state.pop('single_result',None);st.rerun()
    sid=st.session_state.get('single_id',0)
    step_label('01','Görüntü ve ölçüm')
    photo_col,measure_col=st.columns([1,1])
    with photo_col:
        with st.container(border=True):
            st.markdown('**Eleman fotoğrafı**')
            source=st.radio('Fotoğraf kaynağı',['Dosya seç','Fotoğraf çek'],horizontal=True,key=f'source_{sid}')
            img=st.file_uploader('Eleman fotoğrafı',type=['jpg','jpeg','png','webp','bmp','tiff','tif'],key=f'photo_{sid}') if source=='Dosya seç' else st.camera_input('Fotoğraf çek',key=f'camera_{sid}')
            if img:
                try:
                    read_image(img.getvalue())
                    st.image(ImageOps.exif_transpose(Image.open(io.BytesIO(img.getvalue()))),caption=img.name,width=320)
                except Exception as e:st.error(str(e))
            else:st.caption('Kolon, kiriş, perde veya merdiven görüntüsü ekle.')
    if not img:
        measure_col.info("Görsel eklediğinizde hasar kontrolü ve ölçüm alanları açılır.")
        st.stop()
    try:
        data=img.getvalue()
        h=read_image(data)
    except Exception as e:
        st.error(str(e))
        st.stop()
    key=f"v42_{sid}_{h}_"
    with measure_col:
        with st.container(border=True):
            st.markdown("**Yapısal hasar kontrolü**")
            evidence=review(data,key)
    accepted=evidence["accepted"]
    pending=evidence["pending"]
    blocked=skip_cracks(None,accepted,pending)
    w=mm=px=""
    manual=scale_ok=only=False
    mode="Atlandı"
    direction=None
    close_data=data
    close_hash=h
    with st.container(border=True):
        st.markdown("**Mühendislik girdileri**")
        if blocked:
            st.info("Burkulma veya D tipi hasar bulgusu nedeniyle çatlak analizi atlandı.")
        else:
            mode=st.radio("Çatlak ölçümü",["ArUco kartı","Bilinen referans","Manuel ölçüm","Yalnız piksel"],horizontal=True,key=key+"method",index=3)
            if mode=="ArUco kartı":
                st.caption("Kartı %100 ölçekte basın. Siyah karenin iki kenarını kontrol edin. Kartın ÜST oku yukarıdayken çatlağın bulunduğu yönü seçin.")
                direction=st.radio("Karta göre ölçüm alanı",DIRECTIONS,horizontal=True,key=key+"direction")
                detail=st.file_uploader("Aynı elemanın kartlı yakın çekimi (isteğe bağlı)",type=["jpg","jpeg","png","webp"],key=key+"detail")
                if detail:
                    close_data=detail.getvalue()
                    try:close_hash=read_image(close_data)
                    except Exception as exc:
                        st.error(str(exc))
                        st.stop()
                else:
                    st.caption("Ölçüm için ana fotoğraf kullanılacak. Kart görsel sınıflandırmayı etkileyebilir.")
                scale_ok=st.checkbox("Siyah kare 50 × 50 mm. Kart ve çatlak aynı düzlemde, fotoğraflar aynı elemana ait.",key=key+"ok"+close_hash+direction)
            elif mode=="Manuel ölçüm":
                w=width_widget(key+"width")
                manual=st.checkbox("Ölçüm, deprem kaynaklı en geniş taşıyıcı beton çatlağına aittir.",key=key+"manual"+w)
                if not accepted and not pending:
                    only=st.checkbox("Elemanı inceledim. Bu çatlak dışında yapısal hasar yok.",key=key+"only"+w)
                    st.caption("Bu onay ile sınıfı doğrudan manuel ölçüm belirler. Aksi durumda ölçüm alt sınırdır.")
            elif mode=="Bilinen referans":
                mm,px=reference_widgets(key+"ref")
                scale_ok=st.checkbox("Ölçek aynı düzlemde ve perspektif düzeltildi.",key=key+"scale"+str((mm,px)))
                st.caption("Uzun kenarı en fazla 1600 px olan orijinal yakın çekim kullanın.")
    settings=(w,manual,mm,px,scale_ok,only,evidence,mode,direction,close_hash)
    if pending:
        st.warning("İncelenmemiş YOLO adayları var. Sınıfı kesinleştirmek için her birini doğrulayın veya dışlayın.")
    if evidence["error"] and not st.checkbox("YOLO sonucu olmadan elle incelemeyi tamamladım.",key=key+"fallback"):
        st.stop()
    if st.button('Hasarı analiz et',type='primary',disabled=img is None):
        try:
            data=img.getvalue();h=read_image(data);width=parse_optional_width(w);scale=reference_scale(mm,px)
            if direction and not scale_ok:raise ValueError("Kart boyutunu ve düzlemi doğrulayın.")
            if mode=="Bilinen referans" and scale is None:raise ValueError("İki referans değerini girin.")
            if mode=="Manuel ölçüm" and not width:raise ValueError("Pozitif genişlik girin.")
            if width == 0:raise ValueError('Pozitif ölçüm girin veya alanı boş bırakın.')
            if width and not manual:raise ValueError('Manuel ölçümün beton çatlağına ait olduğunu onayla.')
            if scale is not None and not scale_ok:raise ValueError('Fiziksel referansı onayla veya iki referans alanını boş bırak.')
            with st.spinner('Eleman değerlendiriliyor…'):
                base=get_engine().predict(data,width)
                c=err=None
                if not skip_cracks(width,accepted,pending):
                    try:
                        c=analyze_card(get_cracks(),close_data,direction) if direction else get_cracks().analyze(data,scale,visuals=True)
                    except Exception as e:err=str(e)
            st.session_state['single_result']=(h,settings,base,c,err)
        except Exception as e:st.session_state.pop('single_result',None);st.error(f'Analiz başarısız: {e}')
    result=st.session_state.get('single_result')
    if img and result:
        try:same=read_image(img.getvalue())==result[0] and settings==result[1]
        except Exception:same=False
        if same:
            _,_,base,c,err=result
            step_label('02','Hasar analizi')
            headline=st.empty()
            if err and direction:st.error("Kart ölçümü yapılamadı. "+err)
            elif err:st.error('Çatlak modülü çalışmadı; mevcut Model 1B sonucu korunuyor. '+err)
            with st.expander('MRDenseNet — sınıflandırma detayları'):
                a,b=st.columns(2);a.metric('Ham MRDenseNet',NAMES[base['ham_tahmin']]);b.metric('Model 1B',NAMES[base['uygulama_tahmini']])
                st.caption('Üye oy oranı: '+percent(base['uye_oy_orani'])+' (kalibre edilmiş olasılık değil).')
            token=key+hashlib.sha256(repr(settings).encode()).hexdigest()[:16]
            confirmed=False
            if c:
                if direction:
                    st.image(c["_preview"],caption="Turuncu • kart    /    Yeşil • ölçülen 50 × 50 mm alan",width=550)
                    st.caption(f"Kaynak yoğunluğu en az {c['kaynak_min_px_mm']:.1f} px/mm • Düzeltilmiş alan {c['olcek_mm_px']:.4f} mm/px")
                    if c.get("kart_tahmin_mm") is not None:
                        left,right=st.columns(2)
                        left.metric("Kenar tahmini",f"{c['kart_tahmin_mm']:.2f} mm")
                        right.metric("Maske tahmini",f"{c['maske_kesit_mm']:.2f} mm")
                        st.caption("En geniş bölge için beş komşu kesitin medyanı kullanılır. Turkuaz halka kenar tahmininin yerini gösterir. İki yöntemin ölçüm noktaları farklı olabilir.")
                        st.image(c["_edges"],caption="Koyu çatlak kenarlarından elde edilen ikinci maske",width=300)
                        if c["kesit_farki_mm"]>c["olcek_mm_px"] or any(min(c['kart_tahmin_mm'],c['maske_kesit_mm'])<=t<=max(c['kart_tahmin_mm'],c['maske_kesit_mm']) for t in (.5,3)):
                            st.warning("Ölçümler bir pikselden fazla farklı veya sınıf sınırını kapsıyor. Fiziksel ölçümle kontrol edin.")
                    else: st.warning("Güvenilir kesit adayı bulunamadı. Bu, çatlak olmadığı anlamına gelmez.")
                with st.expander("SDNET ve DeepCrack — çatlak analizi",expanded=bool(direction)):
                    show_cracks(c)
                if c["otomatik_aday_mm"] is not None:
                    confirmed=st.checkbox("Ölçeği, maskeyi ve ölçüm yerini kontrol ettim. Deprem kaynaklı taşıyıcı beton çatlağı ölçümünü alt sınır olarak kullan.",key=token+"auto")
            width=base["catlak_genisligi_mm"]
            auto=c["otomatik_aday_mm"] if confirmed else None
            decision=decide(base["ham_tahmin"],base["uygulama_tahmini"],width,accepted,pending,evidence["rbm"],only,auto)
            grade=decision["sinif_41"]
            if direction:
                decision["sinif_41"]=None
                decision["izinli_siniflar"]=[]
                decision["gerekce_41"]="Deneysel kart ölçümü. Eleman sınıfı atanmadı."
                grade=None
            with headline.container():
                result_card("Model 4.2 · araştırma tahmini","Kart ölçümü • sınıf atanmadı" if direction else NAMES.get(grade,"İnceleme gerekli"),grade,decision["gerekce_41"])
            if accepted:
                st.write("Doğrulanan bulgular • "+", ".join(DAMAGE_NAMES[k] for k in accepted))
            if width:
                st.write(f"Manuel ölçüm {width:g} mm • Otomatik ölçüm atlandı.")
            if only and grade and grade!=base["ham_tahmin"]:
                st.warning("Görsel tahmin farklı. Kaydetmeden önce ek hasar bulunmadığını tekrar kontrol edin.")
            if grade:
                st.caption("Kaydedilebilir sınıflar • "+", ".join(decision["izinli_siniflar"]))
            grade_legend()
            st.caption("Araştırma prototipi. Resmî hasar veya bina kullanım kararı için kullanılamaz.")
            export={"foto_id":img.name,**base,**{k:v for k,v in (c or {}).items() if not k.startswith("_")},
                    **decision,"olcum_yontemi":mode,"olcum_hash":close_hash,"olcum_yonu":direction,"olcek_onay":scale_ok,"model_version":"Model4.2","yalniz_catlak":only,"otomatik_onay":confirmed,
                    "catlak_modulu_hata":err,"catlak_analizi_atlandi":bool(width or blocked),
                    **{"inceleme_"+k:v for k,v in evidence.items()}}
            if direction:
                st.info("Kart ölçümü deneyseldir ve sınıfa aktarılmaz. Kayıt için fiziksel ölçümü Manuel ölçüm bölümünden girin.")
            if DEPOT_READY and grade and not direction:
                try:record_element(data,img.name,h,export,token+str(confirmed))
                except Exception as e:st.error(str(e))
            st.download_button("Analizi indir (CSV)",csv_bytes(pd.DataFrame([export])),"CE491_Model42_analiz.csv","text/csv")
        else:st.caption('Girdi değişti; yeni analiz başlat.')
elif page.startswith('3'):
    if DEPOT_READY:
        try:show_building()
        except Exception as e:st.error(str(e))
    else:st.info('Bina kayıtları için ortak depo yapılandırması gerekir.')
else:
    st.info('Bu ekran 4.1 temel sınıflandırmasını test eder. Kart ölçümleri bu orana dahil edilmez.')
    st.caption('Başarı oranı Model 4.1 otomatik adayının O/A/B/C/D test sonuçlarından hesaplanır. İnceleme bekleyenler sonuçsuz sayılır. Manuel hasar onayı, yalnız çatlak seçimi ve RBM bu ölçüme dahil değildir.')
    with st.expander('Özgün eğitim raporları — farklı görevler'):
        show_original_reports()
        st.write('YOLO11s 640 validation: mAP50 %25,70; mAP50–95 %13,70. Bunlar hasar sınıflandırma doğruluğu değildir.')
    step_label('01','Test verilerini yükle')
    st.caption('Gerçek sınıfı sen belirlersin. Tam piksel kopyaları eğitim/doğrulamadan dışlanır; aynı elemanın farklı fotoğrafları veya veri seti kırpımları otomatik belirlenemez.')
    if st.button('Test listesini sıfırla'):
        st.session_state['tests']=[];st.session_state['test_errors']=[];st.session_state['test_id']=st.session_state.get('test_id',0)+1;st.rerun()
    tid=st.session_state.get('test_id',0);rows=st.session_state.setdefault('tests',[]);errors=st.session_state.setdefault('test_errors',[])
    run_cracks=True
    method=st.radio('Test yöntemi',['Tek tek fotoğraf','Toplu fotoğraf + Excel/CSV'],horizontal=True)
    if method=='Tek tek fotoğraf':
        img=st.file_uploader('Test fotoğrafı',type=['jpg','jpeg','png','webp','bmp','tiff'],key=f'test_{tid}')
        actual=st.selectbox('Gerçek hasar sınıfı',LABELS,index=None,format_func=lambda x:NAMES[x],key=f'actual_{tid}')
        width=width_widget(f'test_width_{tid}')
        manual=st.checkbox('Varsa manuel ölçüm taşıyıcı beton çatlağına ait.',key=f'tm_{tid}')
        mm,px=reference_widgets(f'tref_{tid}')
        confirmed=st.checkbox('Ölçek ve taşıyıcı beton çatlağı doğrulandı; deneysel otomatik genişlik karşılaştırmasına izin ver.',key=f'tc_{tid}')
        if st.button('Test et ve listeye ekle',type='primary',disabled=img is None or actual is None):
            try:
                w=parse_optional_width(width);scale=reference_scale(mm,px)
                if w and not manual:raise ValueError('Manuel ölçümü doğrula.')
                if scale is not None and not confirmed:raise ValueError('Referans ve çatlağı doğrula veya referansı boş bırak.')
                rows.append(evaluate(img.getvalue(),actual,w,img.name,{r['image_hash'] for r in rows},scale,confirmed,run_cracks));st.success('Test sonucu eklendi.')
            except Exception as e:st.error(str(e))
    else:
        fields=['foto_id','hasar_sinifi','catlak_genisligi_mm','referans_mm','referans_px','beton_catlagi_onayli']
        st.download_button('Etiket şablonu (CSV)',csv_bytes(pd.DataFrame(columns=fields)),'CE491_Model2_etiket_sablonu.csv','text/csv')
        st.caption('İlk iki sütun zorunlu. Genişlik ve referans alanları opsiyonel. Otomatik aday için beton_catlagi_onayli=evet ve iki referans değeri gerekir. Manuel ölçümlerin yapısal beton çatlağına ait olduğundan emin ol.')
        table=st.file_uploader('Gerçek sınıflar (Excel veya CSV)',type=['xlsx','csv'],key=f'table_{tid}')
        uploads=st.file_uploader('Test fotoğrafları (tek ZIP veya çoklu fotoğraf)',type=['zip','jpg','jpeg','png','webp','bmp','tiff','tif'],accept_multiple_files=True,key=f'batch_{tid}')
        checked=st.checkbox('Excel’deki mevcut manuel genişlikler ve onaylı referanslar kontrol edildi.',key=f'bc_{tid}')
        if st.button('Toplu testi başlat',type='primary',disabled=not(table and uploads)):
            try:
                labs,issues=load_labels(table);errors.extend(issues)
                if any((w and w>0) or s is not None for _,w,s,_ in labs.values()) and not checked:raise ValueError('Ölçüm/referans doğrulamasını onayla.')
                if len(uploads)>300 or sum(u.size for u in uploads)>150*1024*1024:raise ValueError('En fazla 300 dosya ve 150 MB yükleyin.')
                if any(u.name.lower().endswith('.zip') for u in uploads) and len(uploads)!=1:raise ValueError('Tek ZIP yükleyin.')
                items=zip_images(uploads[0].getvalue()) if uploads[0].name.lower().endswith('.zip') else ((u.name,u.getvalue()) for u in uploads)
                files=list(items);names=[filekey(n) for n,_ in files];counts=pd.Series(names).value_counts().to_dict()
                seen={r['image_hash'] for r in rows};pre=[];hashlabels={};matched=set()
                for n,data in files:
                    k=filekey(n)
                    if k not in labs:errors.append(f'{n}: etiket bulunamadı');continue
                    matched.add(k)
                    if counts[k]>1:errors.append(f'{n}: tekrarlanan dosya adı');continue
                    try:
                        if data is None:raise ValueError('15 MB sınırını aşıyor')
                        h=read_image(data);truth,w,s,confirm=labs[k]
                        hashlabels.setdefault(h,set()).add((truth,w,s,confirm));pre.append((n,data,h,truth,w,s,confirm))
                    except Exception as e:errors.append(f'{n}: {e}')
                for k in set(labs)-matched:errors.append(f'{k}: fotoğraf yüklenmedi')
                prog=st.progress(0);status=st.empty()
                for i,(n,data,h,truth,w,s,confirm) in enumerate(pre):
                    status.write(f'{i+1}/{len(pre)} — {n}')
                    try:
                        if len(hashlabels[h])>1:raise ValueError('Aynı görüntü için çelişkili etiket/ölçüm.')
                        r=evaluate(data,truth,w,n,seen,s,confirm and checked,run_cracks);rows.append(r);seen.add(h)
                    except Exception as e:errors.append(f'{n}: {e}')
                    prog.progress((i+1)/len(pre))
                status.write('Toplu test tamamlandı.');st.success(f'{len(rows)} geçerli benzersiz görüntü.')
            except Exception as e:st.error(str(e))
    step_label('02','Performans özeti')
    result_table(rows)
    if errors:
        with st.expander(f'Atlanan kayıtlar / hatalar ({len(errors)})'):
            err=pd.DataFrame({'aciklama':errors});st.dataframe(err,hide_index=True);st.download_button('Hata listesini indir',csv_bytes(err),'CE491_Model2_test_hatalari.csv','text/csv')
