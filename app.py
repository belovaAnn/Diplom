import streamlit as st
from PIL import Image
import pandas as pd
from detection import detect_objects
from database import init_db, save_image, get_all_detections

# ====================== НАСТРОЙКА СТРАНИЦЫ ======================
st.set_page_config(
    page_title="YOLOv8 • Распознавание объектов",
    page_icon="🔎",
    layout="wide"
)

# ====================== КАСТОМНЫЙ CSS ======================
st.markdown("""
<style>
    /* Светло-розовый фон */
    .stApp {
        background-color: #FFF0F5;
    }

    .main-header {
        font-size: 2.7rem;
        font-weight: 700;
        color: #C026D3;
        text-align: center;
        margin-bottom: 0.3rem;
        text-shadow: 2px 2px 4px rgba(192, 38, 211, 0.15);
    }

    .stButton>button {
        background-color: #E11D8C;
        color: white;
        border-radius: 14px;
        padding: 0.7rem 2rem;
        font-weight: 600;
        font-size: 1.05rem;
        box-shadow: 0 4px 12px rgba(225, 29, 140, 0.3);
        transition: all 0.3s ease;
    }

    .stButton>button:hover {
        background-color: #BE185D;
        transform: translateY(-3px);
        box-shadow: 0 6px 16px rgba(225, 29, 140, 0.4);
    }

    .icon {
        font-size: 1.6rem;
        filter: drop-shadow(2px 3px 4px rgba(0,0,0,0.15));
    }
</style>
""", unsafe_allow_html=True)

# ====================== ЗАГОЛОВОК ======================
st.markdown('<p class="main-header">🔎 YOLOv8 — Распознавание объектов</p>', unsafe_allow_html=True)
st.markdown(
    '<p style="text-align:center; color:#9F7AEA; font-size:1.1rem;">Дипломный проект | Шершнева Анна Алексеевна</p>',
    unsafe_allow_html=True)
st.divider()

init_db()

# ====================== ВКЛАДКИ ======================
tab1, tab2, tab3 = st.tabs(["📷 Детекция", "📜 История", "ℹ️ О проекте"])

# ====================== ВКЛАДКА ДЕТЕКЦИЯ ======================
with tab1:
    st.markdown("### 📤 Загрузка изображения")

    col1, col2 = st.columns([1, 1.2])

    with col1:
        uploaded_file = st.file_uploader("Выберите изображение", type=["jpg", "jpeg", "png"],
                                         label_visibility="collapsed")

        st.markdown("**⚙️ Настройки**")
        conf_threshold = st.slider("Порог уверенности", 0.10, 0.95, 0.40, 0.05)

        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="🖼️ Оригинал", use_column_width=True)

    with col2:
        if uploaded_file:
            if st.button("🚀 Запустить распознавание", use_container_width=True):
                with st.spinner("🔄 Анализирую изображение..."):
                    filepath = "temp.jpg"
                    image.save(filepath)
                    image_id = save_image(uploaded_file.name, filepath)

                    detections, result_img = detect_objects(filepath, image_id, conf_threshold)

                    if result_img is not None:
                        st.image(result_img, caption="✅ Результат детекции", use_column_width=True)

                        if detections:
                            st.success(f"🎯 Обнаружено объектов: **{len(detections)}**")

                            df = pd.DataFrame(detections)
                            st.dataframe(df, use_container_width=True)

                            csv = df.to_csv(index=False).encode('utf-8')
                            st.download_button("📥 Скачать результаты (CSV)", csv, "detections.csv", "text/csv",
                                               use_container_width=True)
                        else:
                            st.warning("⚠️ Объекты не найдены")

# ====================== ВКЛАДКА ИСТОРИЯ ======================
with tab2:
    st.markdown("### 📜 История распознаваний")

    if st.button("🔄 Обновить историю", use_container_width=True):
        records = get_all_detections()
        if records:
            df = pd.DataFrame(records, columns=["ID", "Файл", "Класс", "Уверенность", "X1", "Y1", "X2", "Y2", "Дата"])
            st.dataframe(df, use_container_width=True, height=480)
        else:
            st.info("📭 История пока пуста")

# ====================== ВКЛАДКА О ПРОЕКТЕ ======================
with tab3:
    st.markdown("### ℹ️ О проекте")
    st.write("""
    Приложение разработано в рамках дипломного проекта  
    по специальности **09.02.07 «Информационные системы и программирование»**.

    **Технологии:** YOLOv8 • Streamlit • SQLite • OpenCV
    """)

st.sidebar.success("Приложение готово ✨")