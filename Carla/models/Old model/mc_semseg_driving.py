import carla
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import queue
import math

# --- AYARLAR ---
MODEL_PATH = 'unet_multiclass_final.pth'
IMG_WIDTH = 320
IMG_HEIGHT = 160
NUM_CLASSES = 29
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- RENK PALETİ ---
LABEL_COLORS = {
    0:  (0, 0, 0),       1:  (128, 64, 128), 2:  (232, 35, 244), 3:  (70, 70, 70),
    4:  (156, 102, 102), 5:  (153, 153, 190), 6:  (153, 153, 153), 7:  (30, 170, 250),
    8:  (0, 220, 220),   9:  (35, 142, 107), 10: (152, 251, 152), 11: (180, 130, 70),
    12: (60, 20, 220),   13: (0, 0, 255),    14: (142, 0, 0),    15: (70, 0, 0),
    16: (100, 60, 0),    17: (100, 80, 0),   18: (230, 0, 0),    19: (32, 11, 119),
    20: (160, 190, 110), 21: (50, 120, 170), 22: (80, 90, 55),   23: (150, 60, 45),
    24: (50, 234, 157),  25: (81, 0, 81),    26: (100, 100, 150), 27: (140, 150, 230),
    28: (180, 165, 180)
}

# ==========================================
# MODEL MİMARİSİ
# ==========================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.conv(x)

class UNetMultiClass(nn.Module):
    def __init__(self, n_channels, n_classes):
        super(UNetMultiClass, self).__init__()
        self.d1 = DoubleConv(n_channels, 32); self.p1 = nn.MaxPool2d(2)
        self.d2 = DoubleConv(32, 64); self.p2 = nn.MaxPool2d(2)
        self.d3 = DoubleConv(64, 128); self.p3 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(128, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2); self.u3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2); self.u2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2); self.u1 = DoubleConv(64, 32)
        self.out = nn.Conv2d(32, n_classes, 1)

    def forward(self, x):
        c1 = self.d1(x); p1 = self.p1(c1)
        c2 = self.d2(p1); p2 = self.p2(c2)
        c3 = self.d3(p2); p3 = self.p3(c3)
        bn = self.bottleneck(p3)
        up_3 = self.up3(bn); merge3 = torch.cat([up_3, c3], dim=1); x = self.u3(merge3)
        up_2 = self.up2(x); merge2 = torch.cat([up_2, c2], dim=1); x = self.u2(merge2)
        up_1 = self.up1(x); merge1 = torch.cat([up_1, c1], dim=1); x = self.u1(merge1)
        return self.out(x)

# --- YARDIMCILAR ---
def colorize_mask(mask_id):
    height, width = mask_id.shape
    color_image = np.zeros((height, width, 3), dtype=np.uint8)
    for label_id, color in LABEL_COLORS.items():
        color_image[mask_id == label_id] = color
    return color_image

def predict_mask(model, img_array):
    img = img_array[:, :, :3]
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img / 255.0
    img = img.transpose((2, 0, 1))
    img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        output = model(img_tensor)
        pred_map = torch.argmax(output, dim=1).squeeze().cpu().numpy()
    
    mask_binary = np.zeros_like(pred_map, dtype=np.uint8)
    mask_binary[pred_map == 1] = 255
    mask_binary[pred_map == 24] = 255
    
    mask_viz = colorize_mask(pred_map)
    return mask_binary, mask_viz

def decide_takeoff_direction(model, left_img, right_img):
    mask_bin_l, mask_viz_l = predict_mask(model, left_img)
    mask_bin_r, mask_viz_r = predict_mask(model, right_img)
    score_left = np.sum(mask_bin_l == 255)
    score_right = np.sum(mask_bin_r == 255)
    
    print(f"📊 ANALİZ: Sol: {score_left} | Sağ: {score_right}")
    # Aynalara bak (Opsiyonel, gecikme yapmasın diye kapattım)
    # cv2.imshow("Sol Ayna", mask_viz_l)
    # cv2.imshow("Sag Ayna", mask_viz_r)
    # cv2.waitKey(1)

    if score_left > score_right: return "LEFT"
    else: return "RIGHT"

class PIDController:
    def __init__(self, Kp, Ki, Kd):
        self.Kp = Kp; self.Ki = Ki; self.Kd = Kd
        self.prev_error = 0.0; self.integral = 0.0
    def step(self, error):
        self.integral += error
        derivative = error - self.prev_error
        output = (self.Kp * error) + (self.Ki * self.integral) + (self.Kd * derivative)
        self.prev_error = error
        return output

def calculate_pid_steer(mask, pid):
    height, width = mask.shape
    scan_line_y = int(height * 0.65)
    scan_line = mask[scan_line_y, :]
    white_pixels = np.where(scan_line == 255)[0]
    
    if len(white_pixels) > 10:
        road_center = int(np.mean(white_pixels))
        image_center = int(width / 2)
        error = (road_center - image_center) / (width / 2)
        steer = pid.step(error)
        steer = np.clip(steer, -1.0, 1.0)
        return steer, 0.4 # Gazı biraz kıstım (0.4) daha kontrollü gitsin
    else:
        return 0.0, 0.0

# ==========================================
# ANA FONKSİYON
# ==========================================
def main():
    print(f"🧠 Model Yükleniyor... ({DEVICE})")
    model = UNetMultiClass(n_channels=3, n_classes=NUM_CLASSES).to(DEVICE)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print("✅ Model Başarıyla Yüklendi.")
    except Exception as e: print(f"❌ Model Hatası: {e}"); return
    model.eval()

    # PID'yi biraz daha sakinleştirdim (Salınımı azaltmak için)
    pid = PIDController(Kp=0.6, Ki=0.0, Kd=0.1)
    
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()
    settings = world.get_settings()
    settings.synchronous_mode = False
    world.apply_settings(settings)

    actor_list = []
    
    try:
        # --- PARK VE BAŞLANGIÇ KONUMU ---
        print("📍 Park yeri hazırlanıyor...")
        spawn_points = world.get_map().get_spawn_points()
        starting_point = spawn_points[0]
        
        yaw_radians = math.radians(starting_point.rotation.yaw)
        right_vector_x = math.cos(yaw_radians + math.pi/2)
        right_vector_y = math.sin(yaw_radians + math.pi/2)
        OFFSET_DISTANCE = 6.75 
        
        starting_point.location.x += right_vector_x - OFFSET_DISTANCE
        starting_point.location.y += right_vector_y * OFFSET_DISTANCE
        starting_point.location.z += 1.0 
        
        vehicle = world.try_spawn_actor(bp_lib.filter('model3')[0], starting_point)
        if not vehicle: print("❌ Park yeri dolu!"); return
        
        print(f"✅ Araç Hazır (ID: {vehicle.id})")
        actor_list.append(vehicle)
        vehicle.set_simulate_physics(True)
        time.sleep(2.0) # Bekleme süresini azalttım (Hızlı test için)

        # --- KAMERALAR ---
        cam_bp = bp_lib.find('sensor.camera.rgb')
        cam_bp.set_attribute('image_size_x', str(IMG_WIDTH))
        cam_bp.set_attribute('image_size_y', str(IMG_HEIGHT))
        cam_bp.set_attribute('fov', '110')

        front_cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=2.5, z=0.7)), attach_to=vehicle)
        left_cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=0.0, y=-1.0, z=1.0), carla.Rotation(yaw=-150)), attach_to=vehicle)
        right_cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=0.0, y=1.0, z=1.0), carla.Rotation(yaw=150)), attach_to=vehicle)

        actor_list.extend([front_cam, left_cam, right_cam])
        q_front = queue.Queue(); front_cam.listen(q_front.put)
        q_left = queue.Queue(); left_cam.listen(q_left.put)
        q_right = queue.Queue(); right_cam.listen(q_right.put)

        # --- KALKIŞ ANALİZİ (LATENCY FIX) ---
        print("\n🔍 Analiz için kuyruk temizleniyor...")
        # Kuyrukta biriken eski görüntüleri boşalt
        while not q_left.empty(): q_left.get()
        while not q_right.empty(): q_right.get()
        
        # Taze veri bekle
        data_l = q_left.get(); data_r = q_right.get()
        img_l = np.reshape(np.frombuffer(data_l.raw_data, dtype=np.dtype("uint8")), (IMG_HEIGHT, IMG_WIDTH, 4))
        img_r = np.reshape(np.frombuffer(data_r.raw_data, dtype=np.dtype("uint8")), (IMG_HEIGHT, IMG_WIDTH, 4))
        
        direction = decide_takeoff_direction(model, img_l, img_r)
        
        # --- KALKIŞ MANEVRASI (DAİRE ÇİZMEYİ ENGELLEME) ---
        print(f"🚀 {direction} tarafına YUMUŞAK çıkış yapılıyor...")
        
        # Direksiyonu kıstım: 0.3 -> 0.15 (Daha az dönüş)
        steer_val = -0.15 if direction == 'LEFT' else 0.15
        
        # Gazı kıstım: 0.3 -> 0.25 (Daha yavaş)
        vehicle.apply_control(carla.VehicleControl(throttle=0.25, steer=steer_val))
        
        # Süreyi kıstım: 3.5 sn -> 2.0 sn (Tam tur dönmesin diye)
        time.sleep(2.0)
        
        # Toparlama
        vehicle.apply_control(carla.VehicleControl(throttle=0.2, steer=0.0)) # Düzle
        time.sleep(1.0)
        
        left_cam.stop(); right_cam.stop()
        left_cam.destroy(); right_cam.destroy()

        # --- OTONOM SÜRÜŞ (NO LAG MODU) ---
        print("🤖 Otopilot Devrede (Real-Time Fix)...")
        while True:
            # 1. LAG ÇÖZÜMÜ: KUYRUĞU BOŞALT (FLUSH)
            # Eğer kuyrukta 10 resim varsa, 9'unu at, en sonuncusunu al.
            current_data = None
            while not q_front.empty():
                current_data = q_front.get()
            
            if current_data is None: continue # Veri gelmediyse bekle
            
            # 2. İşleme
            img = np.frombuffer(current_data.raw_data, dtype=np.dtype("uint8"))
            img = np.reshape(img, (IMG_HEIGHT, IMG_WIDTH, 4))
            
            mask_binary, mask_viz = predict_mask(model, img)
            steer, throttle = calculate_pid_steer(mask_binary, pid)
            
            vehicle.apply_control(carla.VehicleControl(throttle=throttle, steer=steer))
            
            # Ekrana Bas
            cv2.imshow("Otopilot (Gecikmesiz)", mask_viz)
            # cv2.imshow("Gercek", img[:,:,:3]) # İstersen bunu aç, ama FPS düşürebilir
            
            if cv2.waitKey(1) == ord('q'): break

    finally:
        print("🧹 Temizlik...")
        for a in actor_list:
            if a.is_alive: a.destroy()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    try: main()
    except KeyboardInterrupt: pass