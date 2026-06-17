from ultralytics import YOLO  # Импортируем библиотеку YOLOv8
from database import save_detection  # Импортируем функцию сохранения результатов в БД

# Загружаем предобученную модель YOLOv8 (nano версия)
model = YOLO('yolov8n.pt')


def detect_objects(image_path, image_id=None, conf=0.25):
    """
    Функция выполняет распознавание объектов на изображении.

    :param image_path: путь к изображению
    :param image_id: ID изображения в базе данных (если нужно сохранить результат)
    :param conf: порог уверенности модели
    :return: список обнаруженных объектов и изображение с разметкой
    """
    # Запускаем модель на изображении
    results = model(image_path, conf=conf)
    detections = []

    # Проходим по всем найденным объектам
    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])  # Номер класса
            confidence = float(box.conf[0])  # Уверенность модели
            x1, y1, x2, y2 = box.xyxy[0].tolist()  # Координаты рамки
            class_name = model.names[cls]  # Название класса (человек, машина и т.д.)

            # Сохраняем результат в базу данных (если передан image_id)
            if image_id:
                save_detection(image_id, class_name, confidence, x1, y1, x2, y2)

            # Добавляем объект в список
            detections.append({
                'class': class_name,
                'confidence': round(confidence, 2),
                'bbox': [round(x1), round(y1), round(x2), round(y2)]
            })

    # Возвращаем список объектов и изображение с нарисованными рамками
    return detections, results[0].plot() if results else None