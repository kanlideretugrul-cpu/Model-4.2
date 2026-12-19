
import io
import math
import hashlib
import threading

from pathlib import Path
from PIL import Image, ImageOps

import streamlit as st
import pandas as pd

GRADES = ["O", "A", "B", "C", "D"]

ROOT = Path(__file__).resolve().parent

WEIGHTS = ROOT / "model/yolo/best.pt"

CLASSES = [
    "concrete_crack",
    "core_crushing",
    "cover_crushing",
    "cover_spalling",
    "exposed_rebar",
    "rebar_buckling",
    "rebar_fracture"
]

NAMES = {
    "concrete_crack": "Beton çatlağı",
    "core_crushing": "Çekirdek beton ezilmesi",
    "cover_crushing": "Kabuk beton ezilmesi",
    "cover_spalling": "Kabuk beton dökülmesi",
    "exposed_rebar": "Açığa çıkmış donatı",
    "rebar_buckling": "Donatı burkulması",
    "rebar_fracture": "Donatı kopması",
    "permanent_axial_shortening": "Kalıcı boy kısalması",
    "permanent_shear_deformation": "Kalıcı kayma şekil değiştirmesi"
}

# Deneysel, doğrulanmamış başlangıç eşiği.
CONFIDENCE = 0.50

@st.cache_resource
def load_yolo():

    from ultralytics import YOLO

    expected = (
        WEIGHTS.parent / "weight_sha256.txt"
    ).read_text().strip()

    actual = hashlib.sha256(
        WEIGHTS.read_bytes()
    ).hexdigest()

    if actual != expected:
        raise RuntimeError("YOLO ağırlığı bozuk.")

    model = YOLO(str(WEIGHTS), task="detect")

    actual_classes = [
        model.names[i]
        for i in range(len(model.names))
    ]

    if actual_classes != CLASSES:
        raise RuntimeError(
            "YOLO sınıf sıralaması uyuşmuyor."
        )

    return model, threading.RLock()


@st.cache_data(max_entries=8, show_spinner=False)
def detect_damage(data):

    model, lock = load_yolo()

    with Image.open(io.BytesIO(data)) as im:

        image = ImageOps.exif_transpose(
            im
        ).convert("RGB")

    with lock:

        result = model.predict(
            source=image,
            imgsz=640,
            conf=0.25,
            iou=0.50,
            device="cpu",
            verbose=False
        )[0]

        rows = []

        for box in result.boxes:

            cls = int(box.cls.item())
            conf = float(box.conf.item())

            x1, y1, x2, y2 = (
                box.xyxy[0].cpu().tolist()
            )

            rows.append({
                "class": model.names[cls],
                "confidence": conf,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            })

        annotated = result.plot()

    buffer = io.BytesIO()

    Image.fromarray(
        annotated[:, :, ::-1]
    ).save(buffer, format="PNG")

    return rows, buffer.getvalue()



from element_rules import FLOORS, parse_number, buckling_grade, pending_types

def review(data,key):
    accepted, dismissed, rows = [], [], []
    err = rbm = ratio = delta_mm = None
    try:
        with st.spinner("YOLO ile hasar bölgeleri aranıyor…"):
            rows, annotated = detect_damage(data)
    except Exception as exc:
        err = str(exc)
        st.warning("YOLO çalışmadı. Bulguları elle kontrol edin. " + err)
    if rows:
        st.image(annotated,caption="YOLO adayları • mühendis kontrolü gerekli",width=340)
        st.dataframe(pd.DataFrame([{"Hasar":NAMES[r["class"]],"Skor (%)":round(r["confidence"]*100,1)} for r in rows]),hide_index=True)
    elif not err:
        st.caption("YOLO aday bulamadı. Görüntüyü ayrıca inceleyin.")
    labels = dict(NAMES)
    labels["exposed_rebar"]="Depremde kabuk betonu dökülerek açığa çıkan donatı"
    options=sorted(pending_types(rows))
    for k in options:
        answer=st.radio(labels[k],["İncelenmedi","Doğrula","Dışla"],horizontal=True,key=key+k)
        if answer=="Doğrula": accepted.append(k)
        if answer=="Dışla": dismissed.append(k)
    accepted += st.multiselect("Ayrıca doğruladığınız hasarlar", [k for k in FLOORS if k not in options],
                               format_func=labels.get,key=key+"extra",placeholder="Varsa seçin")
    if "rebar_buckling" in accepted:
        mode=st.radio("Boyuna donatı burkulması",["C/D henüz belirsiz","Hafif (C) — mühendis doğruladı","İleri (D) — mühendis doğruladı","RBM ile ölç"],key=key+"mode")
        if mode.startswith("Hafif"): rbm="C"
        if mode.startswith("İleri"): rbm="D"
        if mode.startswith("RBM"):
            st.caption("Kutu genişliği yerine donatı ekseninin yanal sapmasını ölçün.")
            values=[st.text_input(label,key=key+str(i)) for i,label in enumerate(
                ["Yanal sapma δ (px)","Etriye aralığı s (px)","Etriye aralığı s (mm)"])]
            ok=st.checkbox("Ölçümler aynı düzlemde ve perspektif düzeltildi.",key=key+"rbm")
            try:
                dp,sp,sm=map(parse_number,values)
                if dp and sp:
                    ratio,delta_mm,g=buckling_grade(dp,sp,sm)
                    st.write(f"δ/s = {ratio:.2%} • δ = {delta_mm:.2f} mm" if delta_mm is not None else f"δ/s = {ratio:.2%}")
                    if ok: rbm=g
                    if not g: st.warning("Ölçek eksik veya sınır değer. C/D ayrımını inceleyin.")
            except ValueError as e: st.warning(str(e))
    pending=sorted(pending_types(rows,accepted,dismissed))
    return dict(accepted=accepted,pending=pending,dismissed=dismissed,rbm=rbm,ratio=ratio,
                delta_mm=delta_mm,error=err,count=len(rows))
