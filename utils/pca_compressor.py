import numpy as np
import cv2
import time
from sklearn.decomposition import PCA

class PCACompressor:
    def __init__(self):
        self.runtime = 0
        self.original_size = 0
        self.compressed_size = 0
        
    def compress(self, image_path, n_components):
        """
        Kompresi gambar menggunakan PCA
        n_components: jumlah komponen PCA yang digunakan
        """
        start_time = time.time()
        
        # Baca gambar
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Gambar tidak ditemukan atau format tidak didukung")
        
        # Simpan ukuran asli
        self.original_size = img.shape
        
        # Convert ke float dan normalisasi
        img_float = img.astype(np.float32) / 255.0
        
        # Reshape: (height*width, channels) untuk PCA
        h, w, c = img_float.shape
        img_flat = img_float.reshape(-1, c)
        
        # Terapkan PCA
        pca = PCA(n_components=n_components)
        img_pca = pca.fit_transform(img_flat)
        img_reconstructed = pca.inverse_transform(img_pca)
        
        # Reshape kembali ke ukuran asli
        img_reconstructed = img_reconstructed.reshape(h, w, c)
        
        # Clip nilai ke [0,1] dan konversi ke uint8
        img_reconstructed = np.clip(img_reconstructed, 0, 1)
        img_compressed = (img_reconstructed * 255).astype(np.uint8)
        
        # Hitung ukuran kompresi (estimasi)
        self.compressed_size = img_compressed.shape
        
        # Hitung runtime
        self.runtime = time.time() - start_time
        
        return img_compressed
    
    def get_compression_ratio(self):
        """Hitung persentase kompresi berdasarkan jumlah pixel"""
        orig_pixels = self.original_size[0] * self.original_size[1]
        comp_pixels = self.compressed_size[0] * self.compressed_size[1]
        ratio = (1 - comp_pixels / orig_pixels) * 100
        return round(ratio, 2)
