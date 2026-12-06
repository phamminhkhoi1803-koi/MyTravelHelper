import streamlit as st
from transformers import pipeline
import re

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳", layout="wide")

@st.cache_resource
def load_models():
    sentiment = pipeline(
        "text-classification",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest"
    )
    zero_shot = pipeline(
        "zero-shot-classification",
        model="typeform/distilbert-base-uncased-mnli"
    )
    ner = pipeline(
        "token-classification",
        model="dslim/bert-base-NER",
        aggregation_strategy="simple"
    )
    return sentiment, zero_shot, ner

sentiment_pipe, zero_shot_pipe, ner_pipe = load_models()

st.title("🧳 MyTravelHelper – Trợ lý Du lịch Ảo")
st.caption("Sử dụng mô hình Hugging Face chạy local (free)")

tab1, tab2, tab3 = st.tabs([
    "1. Phân tích cảm xúc Review",
    "2. Intent + Entities",
    "3. Chủ đề trong Review"
])

# ========== TAB 1: Sentiment ==========
with tab1:
    st.subheader("Phân tích cảm xúc đánh giá chuyến đi")
    review = st.text_area("Nhập review của bạn:", height=150,
                          placeholder="Ví dụ: The hotel was great but the food was expensive...")
    
    if st.button("Phân tích cảm xúc", key="btn1"):
        if review.strip():
            with st.spinner("Đang phân tích..."):
                result = sentiment_pipe(review)[0]
                label = result["label"].lower()
                score = result["score"]
                
                if "positive" in label:
                    st.success(f"**Cảm xúc: Tích cực** ({score*100:.1f}%)")
                elif "negative" in label:
                    st.error(f"**Cảm xúc: Tiêu cực** ({score*100:.1f}%)")
                else:
                    st.info(f"**Cảm xúc: Trung tính** ({score*100:.1f}%)")
        else:
            st.warning("Vui lòng nhập review!")

# ========== TAB 2: Intent + Entities ==========
with tab2:
    st.subheader("Phân loại ý định + Trích xuất thực thể")
    query = st.text_input("Nhập yêu cầu của bạn:",
                          placeholder="Ví dụ: Find me a hotel in Da Nang next Friday")
    
    if st.button("Phân tích yêu cầu", key="btn2"):
        if query.strip():
            with st.spinner("Đang xử lý..."):
                # Intent
                intent_labels = ["find a hotel", "book a tour", "ask for directions", 
                                 "find restaurants", "other"]
                intent_result = zero_shot_pipe(query, candidate_labels=intent_labels)
                
                # Entities (NER)
                entities = ner_pipe(query)
                
                # Regex cho thời gian
                time_pattern = r'\b(next|this|last)?\s*(monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|month|tomorrow|today)\b'
                time_match = re.search(time_pattern, query.lower())
                
                st.write("### Kết quả")
                st.write(f"**Intent:** `{intent_result['labels'][0]}` ({intent_result['scores'][0]*100:.1f}%)")
                
                st.write("**Entities:**")
                locations = [e["word"] for e in entities if e["entity_group"] == "LOC"]
                if locations:
                    st.write(f"- Location: {', '.join(locations)}")
                if time_match:
                    st.write(f"- Time: {time_match.group()}")
                if not locations and not time_match:
                    st.write("- Không tìm thấy thực thể rõ ràng")
        else:
            st.warning("Vui lòng nhập yêu cầu!")

# ========== TAB 3: Topics ==========
with tab3:
    st.subheader("Nhận diện chủ đề trong Review")
    review2 = st.text_area("Nhập review:", height=150, key="review2",
                           placeholder="Ví dụ: The food was delicious but the room was small and expensive...")
    
    threshold = st.slider("Ngưỡng tin cậy", 0.3, 0.9, 0.5, 0.05)
    
    if st.button("Phát hiện chủ đề", key="btn3"):
        if review2.strip():
            with st.spinner("Đang phân tích..."):
                topics = ["food", "accommodation", "price", "transportation", "service"]
                result = zero_shot_pipe(review2, candidate_labels=topics, multi_label=True)
                
                st.write("### Chủ đề được đề cập:")
                found = False
                for label, score in zip(result["labels"], result["scores"]):
                    if score >= threshold:
                        st.write(f"- **{label.capitalize()}**: {score*100:.1f}%")
                        found = True
                if not found:
                    st.info("Không tìm thấy chủ đề nào vượt ngưỡng.")
        else:
            st.warning("Vui lòng nhập review!")

st.markdown("---")
st.caption("Lab 04 – Hugging Face & NLP | Chạy hoàn toàn free bằng transformers pipeline")