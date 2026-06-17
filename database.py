import sqlite3

DB_NAME = "detections.db"   # Название файла базы данных


def init_db():
    """Создаёт таблицы в базе данных (если их ещё нет)"""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    # Таблица для изображений
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            upload_date DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Таблица для результатов детекции
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id INTEGER,
            class_name TEXT NOT NULL,
            confidence REAL NOT NULL,
            bbox_x1 REAL, bbox_y1 REAL, bbox_x2 REAL, bbox_y2 REAL,
            detection_date DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (image_id) REFERENCES Images(id)
        )
    ''')
    conn.commit()
    conn.close()


def save_image(filename, filepath):
    """Сохраняет информацию о загруженном изображении"""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO Images (filename, filepath) VALUES (?, ?)", (filename, filepath))
    image_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return image_id


def save_detection(image_id, class_name, confidence, x1, y1, x2, y2):
    """Сохраняет один найденный объект в базу данных"""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO Detections (image_id, class_name, confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (image_id, class_name, confidence, x1, y1, x2, y2))
    conn.commit()
    conn.close()


def get_all_detections():
    """Возвращает всю историю распознаваний"""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT d.id, i.filename, d.class_name, d.confidence, 
               d.bbox_x1, d.bbox_y1, d.bbox_x2, d.bbox_y2, d.detection_date
        FROM Detections d
        JOIN Images i ON d.image_id = i.id
        ORDER BY d.detection_date DESC
    ''')
    rows = cursor.fetchall()
    conn.close()
    return rows