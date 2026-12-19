"""CE491 4.1 — eleman düzeyinde araştırma kuralları."""
import math

GRADES = tuple("OABCD")
FLOORS = {
    "core_crushing":"D", "rebar_fracture":"D",
    "permanent_axial_shortening":"D", "permanent_shear_deformation":"D",
    "cover_spalling":"B", "cover_crushing":"B", "exposed_rebar":"B",
    "rebar_buckling":"C",
}

def width_grade(w):
    if w is None or w == 0:
        return None
    if not math.isfinite(w) or w < 0:
        raise ValueError("Geçersiz çatlak ölçümü.")
    return "A" if w <= .5 else "B" if w <= 3 else "C"

def greatest(*grades):
    return max((g for g in grades if g in GRADES), key=GRADES.index, default=None)

def pending_types(rows, accepted=(), dismissed=()):
    return {r["class"] for r in rows if r["class"] in FLOORS} - set(accepted) - set(dismissed)

def skip_cracks(width, accepted, pending):
    return bool(width or set(accepted).union(pending).intersection(
        k for k,v in FLOORS.items() if v in ("C","D")))

def decide(raw, adjusted, width=None, accepted=(), pending=(), rbm=None, only=False, auto=None):
    accepted, pending = set(accepted), set(pending)
    if only and (accepted or not width):
        raise ValueError("Yalnız çatlak seçimi için pozitif ölçüm ve başka hasar bulunmaması gerekir.")
    if rbm is not None and (rbm not in ("C","D") or "rebar_buckling" not in accepted):
        raise ValueError("Burkulma girdisi tutarsız.")
    w = width_grade(width or auto)
    floor = greatest(w,rbm,*(FLOORS[k] for k in accepted))
    candidate = greatest(floor,*(FLOORS[k] for k in pending))
    def result(grade, reason, allowed=()):
        return dict(sinif_41=grade, gerekce_41=reason, izinli_siniflar=list(allowed),
                    alt_sinir=floor, aday_alt_sinir=candidate)
    if raw not in GRADES:
        return result(None,"Görüntü değerlendirilemedi. Yeni fotoğraf veya mühendis incelemesi gerekiyor.")
    if pending:
        return result(None,"İşaretlenen ek hasarları doğrulayın veya dışlayın. Aday alt sınır " + candidate + ".")
    if "rebar_buckling" in accepted and rbm is None and floor != "D":
        return result(None,"Burkulma doğrulandı. C/D ayrımı için ölçüm veya mühendis değerlendirmesi gerekiyor.")
    if only:
        return result(w,f"Tek bulgu doğrulanmış beton çatlağı. En geniş ölçüm {width:g} mm.",[w])
    allowed = GRADES[GRADES.index(floor):] if floor else GRADES
    grade = greatest(raw,adjusted,floor)
    reason = "Görüntüye dayalı tahmin."
    if floor:
        reason = f"Doğrulanan bulgulara göre en düşük sınıf {floor}."
        if grade != floor:
            reason += " Daha yüksek görsel tahmin inceleme için korundu."
    return result(grade,reason,allowed)

def parse_number(value):

    if not str(value).strip():
        return None

    number = float(
        str(value).strip().replace(",", ".")
    )

    if not math.isfinite(number) or number <= 0:
        raise ValueError(
            "Ölçümler pozitif ve sonlu olmalıdır."
        )

    return number


def buckling_grade(delta_px, s_px, s_mm=None):

    ratio = delta_px / s_px

    delta_mm = (
        ratio * s_mm
        if s_mm is not None else None
    )

    equal_ratio = math.isclose(
        ratio, 0.05, abs_tol=1e-9
    )

    equal_mm = (
        delta_mm is not None
        and math.isclose(
            delta_mm, 15.0, abs_tol=1e-8
        )
    )

    grade = None

    if (
        ratio > 0.05 and not equal_ratio
    ) or (
        delta_mm is not None
        and delta_mm > 15
        and not equal_mm
    ):
        grade = "D"

    elif (
        ratio < 0.05
        and not equal_ratio
        and delta_mm is not None
        and delta_mm < 15
        and not equal_mm
    ):
        grade = "C"

    return ratio, delta_mm, grade


