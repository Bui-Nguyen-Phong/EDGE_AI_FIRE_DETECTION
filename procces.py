import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img, save_img
import numpy as np
from cv2 import imwrite

input_dir = "dataset_rgb/non_fire_images"

datagen = ImageDataGenerator(
    rotation_range=30,
    horizontal_flip=True,
    vertical_flip=True,
    zoom_range=0.2,
    brightness_range=[0.8,1.2]
)

image_list = os.listdir(input_dir)

target_total = 750   # muốn cân bằng với fire (~755)
current_total = len(image_list)
need_to_generate = target_total - current_total

count = 0
idx = 0

while count < need_to_generate:
    img_name = image_list[idx % current_total]  # lặp lại dataset nếu cần
    img_path = os.path.join(input_dir, img_name)

    img = load_img(img_path)
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)

    for batch in datagen.flow(x, batch_size=1):
        new_img = batch[0].astype('uint8')

        # đặt tên KHÔNG trùng
        save_path = os.path.join(input_dir, f"aug_{count}.jpg")
        save_img(save_path, new_img)

        count += 1
        break

    idx += 1

print("Added:", count, "images")
print("Total now:", len(os.listdir(input_dir)))
imwrite(path, gray)