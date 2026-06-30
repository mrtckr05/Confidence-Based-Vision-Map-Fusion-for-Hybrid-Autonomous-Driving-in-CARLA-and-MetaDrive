"""
UNet maskesinden şerit eğrisi çıkarma + Cross Track Error hesabı.

Pipeline:
1. Binary maske → sol/sağ şerit pikselleri ayrıştır
2. Her şeride 2. derece polinom fit
3. Bakış mesafesindeki (lookahead) şerit merkezi
4. Aracın merkez ekseni ile sapma → CTE
"""
import numpy as np
import cv2


def split_lanes(mask, threshold=127):
    """
    Binary maskeyi sol/sağ ego şerit çizgilerine ayır.

    Eski yaklaşım: ortadan böl → karşı şerit çizgilerini de alıyordu.
    Yeni yaklaşım: bağlı bileşenleri (connected components) bul,
    her bileşenin alt yarıdaki ortalama x'ine bak, araç merkezine
    (W/2) en yakın olan SOL ve SAĞ bileşenleri seç.
    Bu sayede karşı şerit çizgileri ve refüj filtrelenir.
    """
    import cv2
    binary = (mask > threshold).astype(np.uint8)
    H, W = binary.shape
    mid = W // 2

    # Bağlı bileşenleri bul
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    left_candidates = []   # (mean_x, label_id)
    right_candidates = []
    MIN_PIXELS = 30        # gürültü filtresi
    REFUJ_BAND = 15        # ortaya bu kadar yakın olan = refüj, at

    for lbl in range(1, n_labels):  # 0 = arkaplan
        if stats[lbl, cv2.CC_STAT_AREA] < MIN_PIXELS:
            continue
        ys, xs = np.where(labels == lbl)
        # Sadece alt yarıyı (yakın mesafe) baz al — orada kim sağda kim solda
        bottom_mask = ys > H * 0.5
        if bottom_mask.sum() < 5:
            continue
        mean_x_bottom = xs[bottom_mask].mean()

        # Ortaya çok yakın bileşenleri at (orta refüj, kavşak çizgisi vb.)
        if abs(mean_x_bottom - mid) < REFUJ_BAND:
            continue

        if mean_x_bottom < mid:
            left_candidates.append((mean_x_bottom, lbl))
        else:
            right_candidates.append((mean_x_bottom, lbl))

    # Sol = en sağdaki sol aday (yani araca en yakın)
    # Sağ = en soldaki sağ aday
    left_lbl = max(left_candidates)[1] if left_candidates else None
    right_lbl = min(right_candidates)[1] if right_candidates else None

    left_pts = np.empty((0, 2), dtype=int)
    right_pts = np.empty((0, 2), dtype=int)
    if left_lbl is not None:
        ys, xs = np.where(labels == left_lbl)
        left_pts = np.column_stack([xs, ys])
    if right_lbl is not None:
        ys, xs = np.where(labels == right_lbl)
        right_pts = np.column_stack([xs, ys])

    return left_pts, right_pts


def fit_polynomial(points, degree=2):
    """
    Şerit piksellerine polinom fit (x = f(y) şeklinde).
    y'ye göre fit ediyoruz çünkü şeritler dikeyde uzanır.
    Az nokta varsa derece düşürülür, RankWarning sustulur.
    """
    if len(points) < 10:
        return None
    xs, ys = points[:, 0], points[:, 1]
    # Yetersiz dikey çeşitlilik varsa lineer fit'e düş
    if np.unique(ys).size < degree + 2:
        degree = 1
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # tüm uyarıları sustur
            coeffs = np.polyfit(ys, xs, degree)
        return coeffs
    except (np.linalg.LinAlgError, ValueError):
        return None


def get_lane_center(left_coeffs, right_coeffs, y_eval, img_width):
    """
    Verilen y koordinatında şerit merkezini hesapla.
    Bir şerit kayıpsa diğerini + sabit ofset kullan.
    """
    LANE_WIDTH_PX = img_width * 0.4  # ampirik

    if left_coeffs is not None and right_coeffs is not None:
        x_left = np.polyval(left_coeffs, y_eval)
        x_right = np.polyval(right_coeffs, y_eval)
        return (x_left + x_right) / 2
    elif left_coeffs is not None:
        x_left = np.polyval(left_coeffs, y_eval)
        return x_left + LANE_WIDTH_PX / 2
    elif right_coeffs is not None:
        x_right = np.polyval(right_coeffs, y_eval)
        return x_right - LANE_WIDTH_PX / 2
    return None


def compute_cte_and_heading(mask, lookahead_ratio=0.6):
    """
    Maskeden Cross Track Error (piksel) ve heading hatası (radyan) döndürür.

    Returns:
        cte: pozitif → araç şeridin solunda, sağa dönmeli
        heading_err: şerit teğeti ile araç ekseni arasındaki açı
        confidence: 0-1 arası, fit kalitesi
    """
    H, W = mask.shape
    left_pts, right_pts = split_lanes(mask)
    left_c = fit_polynomial(left_pts)
    right_c = fit_polynomial(right_pts)

    # Güven skoru
    conf = 0.0
    if left_c is not None: conf += 0.5
    if right_c is not None: conf += 0.5

    if conf == 0:
        return None, None, 0.0

    y_eval = int(H * lookahead_ratio)
    lane_center_x = get_lane_center(left_c, right_c, y_eval, W)

    if lane_center_x is None:
        return None, None, 0.0

    # CTE: araç merkezi (W/2) ile şerit merkezi farkı
    vehicle_center_x = W / 2
    cte = lane_center_x - vehicle_center_x  # piksel cinsinden

    # Heading: iki farklı y'de şerit merkezini hesapla, eğim al
    y1, y2 = int(H * 0.5), int(H * 0.8)
    x1 = get_lane_center(left_c, right_c, y1, W)
    x2 = get_lane_center(left_c, right_c, y2, W)
    if x1 is None or x2 is None:
        heading_err = 0.0
    else:
        # y1 (uzak/ileri, küçük y) ile y2 (yakın, büyük y) arasındaki
        # şerit merkezi sapması = heading hatası
        dy = abs(y2 - y1)
        dx = x1 - x2  # ileri yönde lateral sapma
        heading_err = np.arctan2(dx, dy)

    return cte, heading_err, conf


def visualize_lanes(image, mask):
    """Görselleştirme - debug için"""
    H, W = mask.shape
    overlay = image.copy()
    if overlay.shape[:2] != (H, W):
        overlay = cv2.resize(overlay, (W, H))

    left_pts, right_pts = split_lanes(mask)
    left_c = fit_polynomial(left_pts)
    right_c = fit_polynomial(right_pts)

    ys = np.linspace(H * 0.4, H - 1, 30).astype(int)
    if left_c is not None:
        xs = np.polyval(left_c, ys).astype(int)
        for x, y in zip(xs, ys):
            if 0 <= x < W:
                cv2.circle(overlay, (x, y), 2, (0, 255, 0), -1)
    if right_c is not None:
        xs = np.polyval(right_c, ys).astype(int)
        for x, y in zip(xs, ys):
            if 0 <= x < W:
                cv2.circle(overlay, (x, y), 2, (0, 255, 255), -1)

    # Şerit merkezi
    for y in ys:
        c = get_lane_center(left_c, right_c, y, W)
        if c is not None:
            cv2.circle(overlay, (int(c), y), 2, (255, 0, 0), -1)

    return overlay