import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

def main():
    # Doğrudan yeni toplanan verilerin olduğu kesin konumu hedefliyoruz
    dataset_dir = Path("C:/Users/smcek/OneDrive/Masaüstü/grad_project/lane_pipeline/dataset")
    img_dir = dataset_dir / "images"
    
    if not img_dir.exists():
        print(f"Hata: Resim dizini bulunamadı: {img_dir}")
        return

    images = sorted(os.listdir(img_dir))
    print(f"Toplam {len(images)} görsel düzeltilecek...")

    for fname in tqdm(images):
        fpath = str(img_dir / fname)
        
        # Windows Türkçe karakter (Masaüstü) / Unicode uyumlu dosya okuma
        try:
            img_array = np.fromfile(fpath, dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            
            if img is None:
                continue
            
            # R <-> B kanal dönüşümü
            fixed = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            
            # Unicode uyumlu dosya yazma
            is_success, im_buf_arr = cv2.imencode(".png", fixed)
            if is_success:
                im_buf_arr.tofile(fpath)
        except Exception as e:
            print(f"\n{fname} işlenirken hata oluştu: {e}")
            continue

    print("Renk düzeltme işlemi başarıyla tamamlandı!")

if __name__ == "__main__":
    main()
