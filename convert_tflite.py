import tensorflow as tf
import numpy as np
import os
import cv2

# Đường dẫn đến folder dataset của bạn
DATASET_PATH = "dataset_rgb"  # Thay bằng tên folder chứa 2 sub-folder của bạn
IMG_SIZE = (240, 240)


def representative_dataset():
    # Lấy danh sách tất cả các ảnh từ cả 2 folder
    image_paths = []
    for root, dirs, files in os.walk(DATASET_PATH):
        for file in files:
            if file.endswith(('.jpg', '.png', '.jpeg')):
                image_paths.append(os.path.join(root, file))

    # Chọn ngẫu nhiên khoảng 100 ảnh để làm mẫu (representative)
    np.random.shuffle(image_paths)
    selected_paths = image_paths[:100]

    for path in selected_paths:
        # Đọc ảnh, chuyển về RGB, resize
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE)

        # Chuyển thành float32 và thêm dimension batch (1, 240, 240, 3)
        img = img.astype(np.float32)
        img = np.expand_dims(img, axis=0)

        # QUAN TRỌNG: KHÔNG CHIA 255 ở đây nếu trong model đã có lớp Rescaling
        # Nếu model của bạn có layers.Rescaling(1./255) ở đầu, hãy giữ nguyên 0-255
        yield [img]


# Load model .h5 cũ
model = tf.keras.models.load_model("fire_detection_rgb_2402x240.h5")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset

# Ép kiểu hoàn toàn sang int8 cho vi điều khiển
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_quant = converter.convert()

with open("fire_detection_rgb_240x240_int8_v2.tflite", "wb") as f:
    f.write(tflite_quant)

print("Convert thành công với ảnh thực tế!")