import carla
import time
import queue
import numpy as np
import cv2
import os
import random

# --- AYARLAR ---
KAYIT_SURESI = 600*1.5      # 10 Dakika boyunca veri topla
IMG_WIDTH = 320
IMG_HEIGHT = 160
NUM_TRAFFIC = 40        # Trafikteki araç sayısı
NUM_PEDESTRIANS = 20    # Yaya sayısı
ANA_KAYIT_KLASORU = r"C:\\carla projem\\mc_semSegm_data"
# --- CARLA RENK PALETİ (Senin Dosyana Göre) ---
# ID: (Blue, Green, Red) -> OpenCV BGR formatında
LABEL_COLORS = {
    0:  (0, 0, 0),       # Unlabeled
    1:  (128, 64, 128),  # Road (Yol)
    2:  (232, 35, 244),  # SideWalk (Kaldırım)
    3:  (70, 70, 70),    # Building
    4:  (156, 102, 102), # Wall
    5:  (153, 153, 190), # Fence
    6:  (153, 153, 153), # Pole
    7:  (30, 170, 250),  # TrafficLight
    8:  (0, 220, 220),   # TrafficSign
    9:  (35, 142, 107),  # Vegetation
    10: (152, 251, 152), # Terrain
    11: (180, 130, 70),  # Sky
    12: (60, 20, 220),   # Pedestrian (Yaya)
    13: (0, 0, 255),     # Rider
    14: (142, 0, 0),     # Car (Araba)
    15: (70, 0, 0),      # Truck
    16: (100, 60, 0),    # Bus
    17: (100, 80, 0),    # Train
    18: (230, 0, 0),     # Motorcycle
    19: (32, 11, 119),   # Bicycle
    20: (160, 190, 110), # Static
    21: (50, 120, 170),  # Dynamic
    22: (80, 90, 55),    # Other
    23: (150, 60, 45),   # Water
    24: (50, 234, 157),  # RoadLine (Şerit Çizgileri)
    25: (81, 0, 81),     # Ground
    26: (100, 100, 150), # Bridge
    27: (140, 150, 230), # RailTrack
    28: (180, 165, 180)  # GuardRail
}

def colorize_mask(mask_array):
    """Gri tonlamalı ID maskesini renkli görsele çevirir."""
    color_image = np.zeros((mask_array.shape[0], mask_array.shape[1], 3), dtype=np.uint8)
    for label_id, color in LABEL_COLORS.items():
        color_image[mask_array == label_id] = color
    return color_image

def main():
    # Klasörleri Oluştur
    print(f"📂 Hedef Klasör Hazırlanıyor: {ANA_KAYIT_KLASORU}")
    
    rgb_path = os.path.join(ANA_KAYIT_KLASORU, 'rgb')
    mask_path = os.path.join(ANA_KAYIT_KLASORU, 'mask_id')
    viz_path = os.path.join(ANA_KAYIT_KLASORU, 'mask_viz')
    
    os.makedirs(rgb_path, exist_ok=True)
    os.makedirs(mask_path, exist_ok=True)
    os.makedirs(viz_path, exist_ok=True)

    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()
    
    # Ayarlar: Senkron Mod (Veri Kaybı Olmasın)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1
    world.apply_settings(settings)
    
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.global_percentage_speed_difference(50.0) # Trafiği biraz yavaşlat (Güvenli sürüş)

    actor_list = []
    
    try:
        print("🚦 Trafik ve Yayalar Ekleniyor...")
        
        # --- 1. TRAFİK EKLEME ---
        spawn_points = world.get_map().get_spawn_points()
        random.shuffle(spawn_points)
        
        # Araçlar
        for i in range(min(NUM_TRAFFIC, len(spawn_points))):
            bp = random.choice(bp_lib.filter('vehicle.*'))
            if int(bp.get_attribute('number_of_wheels')) == 4:
                v = world.try_spawn_actor(bp, spawn_points[i])
                if v:
                    v.set_autopilot(True, tm.get_port())
                    actor_list.append(v)
        
        # Yayalar (Basit versiyon)
        walker_bp = bp_lib.filter('walker.pedestrian.*')
        controller_bp = bp_lib.find('controller.ai.walker')
        
        for i in range(NUM_PEDESTRIANS):
            loc = world.get_random_location_from_navigation()
            if loc:
                w_bp = random.choice(walker_bp)
                walker = world.try_spawn_actor(w_bp, carla.Transform(loc))
                if walker:
                    controller = world.try_spawn_actor(controller_bp, carla.Transform(), walker)
                    if controller:
                        actor_list.append(walker)
                        actor_list.append(controller)
                        controller.start()
                        controller.go_to_location(world.get_random_location_from_navigation())

        # --- 2. BİZİM ARABA ---
        ego_bp = bp_lib.filter('model3')[0]
        # Listedeki son noktaya koy (Çakışma riskini azalt)
        ego_vehicle = world.spawn_actor(ego_bp, spawn_points[-1])
        ego_vehicle.set_autopilot(True)
        actor_list.append(ego_vehicle)

        # --- 3. KAMERALAR ---
        # RGB
        rgb_bp = bp_lib.find('sensor.camera.rgb')
        rgb_bp.set_attribute('image_size_x', str(IMG_WIDTH))
        rgb_bp.set_attribute('image_size_y', str(IMG_HEIGHT))
        rgb_bp.set_attribute('fov', '110')
        rgb_cam = world.spawn_actor(rgb_bp, carla.Transform(carla.Location(x=2.5, z=0.7)), attach_to=ego_vehicle)
        
        # Segmentasyon (RAW)
        seg_bp = bp_lib.find('sensor.camera.semantic_segmentation')
        seg_bp.set_attribute('image_size_x', str(IMG_WIDTH))
        seg_bp.set_attribute('image_size_y', str(IMG_HEIGHT))
        seg_bp.set_attribute('fov', '110')
        seg_cam = world.spawn_actor(seg_bp, carla.Transform(carla.Location(x=2.5, z=0.7)), attach_to=ego_vehicle)

        actor_list.extend([rgb_cam, seg_cam])
        
        # Kuyruklar
        rgb_q = queue.Queue(); rgb_cam.listen(rgb_q.put)
        seg_q = queue.Queue(); seg_cam.listen(seg_q.put)

        print("⌛ Sensörler ısınıyor (İlk 20 kare atlanacak)...")
        # İlk 20 kareyi boşa çalıştır (Siyah ekran gelmesin diye)
        for _ in range(20):
            world.tick()
            if not rgb_q.empty(): rgb_q.get()
            if not seg_q.empty(): seg_q.get()

        print(f"📸 VERİ TOPLAMA BAŞLADI! Hedef: {KAYIT_SURESI} saniye")
        start_time = time.time()
        frame_id = 0

        while time.time() - start_time < KAYIT_SURESI:
            world.tick()
            
            # Veri gelene kadar bekle (Blocking Get)
            rgb_data = rgb_q.get()
            seg_data = seg_q.get()

            # --- İŞLEME ---
            # RGB Resim
            raw_rgb = np.frombuffer(rgb_data.raw_data, dtype=np.dtype("uint8"))
            im_rgb = np.reshape(raw_rgb, (IMG_HEIGHT, IMG_WIDTH, 4))[:, :, :3]

            # Segmentasyon Resmi
            raw_seg = np.frombuffer(seg_data.raw_data, dtype=np.dtype("uint8"))
            im_seg = np.reshape(raw_seg, (IMG_HEIGHT, IMG_WIDTH, 4))
            
            # ID Kanalını Al (0-28 arası değerler buradadır)
            mask_id = im_seg[:, :, 2]
            
            # Kontrol: Resim tamamen boş mu? (Sensör hatası kontrolü)
            if np.max(mask_id) == 0:
                print(f"⚠️ Kare {frame_id} BOŞ (Simsiyah)! Atlanıyor...")
                continue

            # İnsan için renklendir
            mask_viz = colorize_mask(mask_id)

            # --- KAYDET ---
            try:
                # 1. RGB Resim
                cv2.imwrite(f'{rgb_path}/{frame_id}.png', im_rgb)
                
                # 2. ID Maskesi (Eğitim için - Simsiyah görünür ama doludur)
                cv2.imwrite(f'{mask_path}/{frame_id}.png', mask_id)
                
                # 3. Renkli Maske (Kontrol için)
                cv2.imwrite(f'{viz_path}/{frame_id}.png', mask_viz)

                if frame_id % 50 == 0:
                    print(f"✅ Kare {frame_id} OK. (İçerik Max ID: {np.max(mask_id)})")
                
                frame_id += 1
                
            except Exception as e:
                print(f"❌ Kayıt Hatası: {e}")

    finally:
        print("\n🛑 Simülasyon Durduruluyor...")
        
        # Ayarları Geri Al
        if 'world' in locals() and world is not None:
            settings = world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            world.apply_settings(settings)
            tm.set_synchronous_mode(False)

        # Güvenli Temizlik (Hata vermeden sil)
        print("🧹 Aktörler temizleniyor...")
        if 'actor_list' in locals():
            for a in actor_list:
                try:
                    if a.is_alive: a.destroy()
                except RuntimeError:
                    pass
                    
        print("✅ Bitti. Dosyaları 'seg_data_multi' klasöründe kontrol et.")

if __name__ == '__main__':
    try: main()
    except KeyboardInterrupt: pass