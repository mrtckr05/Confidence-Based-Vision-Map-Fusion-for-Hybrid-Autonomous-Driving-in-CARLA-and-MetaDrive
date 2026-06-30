"""
MetaDrive navigation modülünden ileri bakış (lookahead) hedef noktası alır.

MetaDrive 0.4.3 navigation API:
    nav.current_ref_lanes  → şu an üzerinde olduğumuz yolun lane LİSTESİ
                             (paralel şeritler — sol/orta/sağ şerit gibi)
    nav.next_ref_lanes     → bir sonraki yolun lane listesi
    nav.current_lane       → tam olarak bulunduğumuz lane (current_ref_lanes'in biri)

Algoritma:
    1) current_lane üzerinde s + lookahead yeterse, oradan al
    2) Lane sonu geçerse:
       - Aynı şeritteki (aynı index'teki) bir sonraki road segment'e geç
       - next_ref_lanes içinden current_ref_lanes'teki indeksi koru
"""
import numpy as np

_DEBUG_DUMPED = False


def _dump_nav_once(nav, vehicle):
    global _DEBUG_DUMPED
    if _DEBUG_DUMPED:
        return
    _DEBUG_DUMPED = True
    # Sessiz bırakıyoruz, sadece sürpriz bir hata olursa açarız
    pass


def get_navigation_target(env, lookahead_m=8.0):
    """
    Aracın bulunduğu lane chain'inde lookahead mesafesinde hedef nokta bulur.
    Birden fazla lane segmenti aşması gerekiyorsa zincirleme ilerler.
    """
    out = {"valid": False, "local_x": 0.0, "local_y": 0.0, "heading_err": 0.0}

    try:
        vehicle = env.agent
        nav = vehicle.navigation
        current_lane = vehicle.lane
    except AttributeError:
        return out
    if current_lane is None:
        return out

    # Aracın şu anki lane üzerindeki uzunlamasına konumu
    try:
        long_pos, _ = current_lane.local_coordinates(vehicle.position)
    except Exception:
        return out

    # Aracın hangi şerit indeksinde olduğunu öğren (sol/orta/sağ)
    current_ref = list(getattr(nav, "current_ref_lanes", []) or [])
    next_ref = list(getattr(nav, "next_ref_lanes", []) or [])
    try:
        lane_idx_in_ref = current_ref.index(current_lane)
    except ValueError:
        lane_idx_in_ref = 0  # bulamadıysak en soldaki şeride bak

    # Şu anki lane'den başla, lookahead mesafe biriktir, gerekirse next_ref_lanes'e geç
    remaining = lookahead_m
    target_lane = current_lane
    target_long = long_pos

    # Adım 1: bu lane'in kalan kısmına bak
    available_in_current = current_lane.length - long_pos
    if remaining <= available_in_current:
        target_long = long_pos + remaining
    else:
        # Bu lane bitiyor, sonraki lane'e geç
        remaining -= available_in_current
        if next_ref and lane_idx_in_ref < len(next_ref):
            target_lane = next_ref[lane_idx_in_ref]
            target_long = min(remaining, target_lane.length - 0.1)
        else:
            # Sonraki lane bulunamadı, mevcut lane sonunda kal
            target_lane = current_lane
            target_long = current_lane.length - 0.1

    try:
        target_world = target_lane.position(target_long, 0.0)
    except Exception:
        return out

    target_world = np.asarray(target_world, dtype=float)[:2]
    veh_pos = np.asarray(vehicle.position, dtype=float)[:2]
    veh_heading = float(vehicle.heading_theta)

    dx = target_world[0] - veh_pos[0]
    dy = target_world[1] - veh_pos[1]
    cos_h = np.cos(-veh_heading)
    sin_h = np.sin(-veh_heading)
    local_x = dx * cos_h - dy * sin_h
    local_y = dx * sin_h + dy * cos_h

    heading_err = np.arctan2(local_y, max(local_x, 0.1))

    out.update({
        "valid": True,
        "local_x": float(local_x),
        "local_y": float(local_y),
        "heading_err": float(heading_err),
    })
    return out