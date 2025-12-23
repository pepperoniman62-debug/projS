import cv2
import numpy as np
import os
import shutil

def segment_words(image_path, output_folder="output"):
    if os.path.exists(output_folder):
        shutil.rmtree(output_folder)
    os.makedirs(output_folder)

    img = cv2.imread(image_path)
    if img is None:
        print("Файл не найден!")
        return

    img_h, img_w = img.shape[:2]

    #Улучшение контраста (CLAHE)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl,a,b))
    enhanced_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    #Удаление шума с сохранением границ букв
    gray = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)

    #Уменьшил blockSize до 21 для захвата мелких союзов
    thresh = cv2.adaptiveThreshold(filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 21, 12)

    #Склейка (Kernel)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    #Поиск контуров
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    #Сортировка по строкам
    def get_contour_precedence(contour, cols):
        tolerance_factor = 30 # Уменьшили для более плотных строк
        origin = cv2.boundingRect(contour)
        return ((origin[1] // tolerance_factor) * tolerance_factor) * cols + origin[0]

    contours = sorted(contours, key=lambda ctr: get_contour_precedence(ctr, img_w))

    word_count = 0
    for ctr in contours:
        x, y, w, h = cv2.boundingRect(ctr)
        
        # Лимиты (фильтруем шум и гигантские куски)
        if (10 < w < img_w // 4) and (10 < h < img_h // 18):
            # Добавляем отступ (padding) 4 пикселя со всех сторон
            p = 4
            y1, y2 = max(0, y-p), min(img_h, y+h+p)
            x1, x2 = max(0, x-p), min(img_w, x+w+p)
            
            roi = img[y1:y2, x1:x2]
            
            cv2.imwrite(f"{output_folder}/img_{word_count}.jpg", roi)
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            word_count += 1

    cv2.imwrite(f"{output_folder}/_result_segmentation.jpg", img)
    print(f"--- Результат улучшен! ---")
    print(f"Найдено слов: {word_count}")
    
    cv2.imshow('Final Result', cv2.resize(img, (0,0), fx=0.5, fy=0.5))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    segment_words('input/input.jpg', output_folder='output')