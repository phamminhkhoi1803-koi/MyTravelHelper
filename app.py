import streamlit as st
from transformers import pipeline
import re

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳", layout="wide")


@st.cache_resource(show_spinner="Đang tải các mô hình NLP vào RAM (chỉ chạy 1 lần)...")
def load_models():
    sentiment = pipeline(
        "text-classification",
        model="lxyuan/distilbert-base-multilingual-cased-sentiments-student",
        device=-1,
    )
    zero_shot = pipeline(
        "zero-shot-classification",
        model="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        device=-1,
    )
    ner = pipeline(
        "token-classification",
        model="dslim/bert-base-NER",
        aggregation_strategy="simple",
        device=-1,
    )
    return sentiment, zero_shot, ner


sentiment_pipe, zero_shot_pipe, ner_pipe = load_models()


def normalize_sentiment(raw_label: str) -> str:
    lbl = raw_label.lower()
    if "pos" in lbl:
        return "positive"
    if "neg" in lbl:
        return "negative"
    return "neutral"


def split_clauses(text: str):
    """Tách câu và các mệnh đề tương phản (but, however, nhưng, tuy nhiên...) để phân tích khía cạnh."""
    sentences = re.split(r"[.!?;]+", text)
    clauses = []
    contrast_re = re.compile(
        r"\b(?:but|however|although|though|while|whereas|nhưng|tuy nhiên|mặc dù|song)\b",
        flags=re.IGNORECASE,
    )
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        for part in contrast_re.split(sent):
            part = part.strip(" ,:-")
            if len(part.split()) >= 2:
                clauses.append(part)
    return clauses if clauses else [text.strip()]


def analyze_aspects(text: str, aspects: list, threshold: float = 0.45):
    """Phân tích cảm xúc theo từng khía cạnh (Aspect-Based Sentiment Analysis)."""
    clauses = split_clauses(text)
    zs_outputs = zero_shot_pipe(clauses, candidate_labels=aspects, multi_label=True)
    if isinstance(zs_outputs, dict):
        zs_outputs = [zs_outputs]

    aspect_clauses = {asp: [] for asp in aspects}
    for clause, res in zip(clauses, zs_outputs):
        for lbl, scr in zip(res["labels"], res["scores"]):
            if scr >= threshold:
                aspect_clauses[lbl].append((clause, scr))

    results = []
    for asp in aspects:
        matched = aspect_clauses[asp]
        if not matched:
            results.append({"aspect": asp, "mentioned": False})
            continue
        matched.sort(key=lambda x: x[1], reverse=True)
        evidence = "; ".join(m[0] for m in matched)
        sent_res = sentiment_pipe(evidence, truncation=True, max_length=512)[0]
        results.append(
            {
                "aspect": asp,
                "mentioned": True,
                "sentiment": normalize_sentiment(sent_res["label"]),
                "score": sent_res["score"],
                "evidence": evidence,
            }
        )
    return results


st.title("🧳 MyTravelHelper – Trợ lý Du lịch Ảo")
st.caption("Sử dụng mô hình Hugging Face đa ngôn ngữ chạy local trên CPU (free)")

tab1, tab2, tab3 = st.tabs([
    "1. Phân tích cảm xúc Review (Tổng thể & Khía cạnh)",
    "2. Intent + Entities",
    "3. Chủ đề trong Review",
])

# ========== TAB 1: Overall + Aspect-Based Sentiment ==========
with tab1:
    st.subheader("Phân tích cảm xúc đánh giá chuyến đi")
    review = st.text_area(
        "Nhập review của bạn (hỗ trợ Tiếng Anh & Tiếng Việt):",
        height=130,
        placeholder="Ví dụ: The hotel rooms were spotless, and the street food was delicious. However, the room price was quite expensive...",
    )

    aspects_selected = st.multiselect(
        "Các khía cạnh cần phân tích (Aspect-Based Sentiment):",
        options=["price", "service", "rooms", "food", "transportation"],
        default=["price", "service", "rooms", "food", "transportation"],
    )

    if st.button("Phân tích cảm xúc", key="btn1", type="primary"):
        if review.strip():
            with st.spinner("Đang phân tích tổng thể và từng khía cạnh..."):
                result = sentiment_pipe(review, truncation=True, max_length=512)[0]
                label = normalize_sentiment(result["label"])
                score = result["score"]

                st.write("### 1. Cảm xúc tổng thể")
                if label == "positive":
                    st.success(f"**Cảm xúc tổng thể: Tích cực** ({score*100:.1f}%)")
                elif label == "negative":
                    st.error(f"**Cảm xúc tổng thể: Tiêu cực** ({score*100:.1f}%)")
                else:
                    st.info(f"**Cảm xúc tổng thể: Trung tính** ({score*100:.1f}%)")

                if aspects_selected:
                    st.write("### 2. Phân tích cảm xúc theo từng khía cạnh (ABSA)")
                    absa_results = analyze_aspects(review, aspects_selected)
                    cols = st.columns(len(absa_results))
                    for col, item in zip(cols, absa_results):
                        with col:
                            st.markdown(f"**{item['aspect'].capitalize()}**")
                            if not item["mentioned"]:
                                st.caption("⚪ Không đề cập")
                            elif item["sentiment"] == "positive":
                                st.success(f"🟢 Tích cực ({item['score']*100:.1f}%)")
                                st.caption(f"Dẫn chứng: *\"{item['evidence']}\"*")
                            elif item["sentiment"] == "negative":
                                st.error(f"🔴 Tiêu cực ({item['score']*100:.1f}%)")
                                st.caption(f"Dẫn chứng: *\"{item['evidence']}\"*")
                            else:
                                st.info(f"🟡 Trung tính ({item['score']*100:.1f}%)")
                                st.caption(f"Dẫn chứng: *\"{item['evidence']}\"*")
        else:
            st.warning("Vui lòng nhập review!")

# ========== TAB 2: Intent + Entities ==========
with tab2:
    st.subheader("Phân loại ý định + Trích xuất thực thể")
    query = st.text_input(
        "Nhập yêu cầu của bạn (Tiếng Anh hoặc Tiếng Việt):",
        placeholder="Ví dụ: Find me a beachfront hotel in Da Nang for next Friday with a budget around $120 per night.",
    )

    if st.button("Phân tích yêu cầu", key="btn2", type="primary"):
        if query.strip():
            with st.spinner("Đang nhận diện ý định và trích xuất thực thể..."):
                intent_labels = [
                    "find a hotel",
                    "book a tour",
                    "ask for directions",
                    "find restaurants",
                    "book transportation",
                ]
                intent_result = zero_shot_pipe(query, candidate_labels=intent_labels)

                # 1. Địa điểm từ NER + bổ sung địa danh VN phổ biến
                entities = ner_pipe(query)
                locations = []
                for e in entities:
                    if e["entity_group"] == "LOC" and not e["word"].startswith("##"):
                        locations.append(e["word"])

                vn_places = re.findall(
                    r"\b(?:Hà Nội|Ha Noi|Hồ Chí Minh|Ho Chi Minh|Sài Gòn|Saigon|Đà Nẵng|Da Nang|Nha Trang|Đà Lạt|Da Lat|Phú Quốc|Phu Quoc|Hội An|Hoi An|Huế|Hue|Vũng Tàu|Vung Tau|Sapa|Hạ Long|Ha Long)\b",
                    query,
                    flags=re.IGNORECASE,
                )
                for p in vn_places:
                    if p.lower() not in [loc.lower() for loc in locations]:
                        locations.append(p)

                # 2. Thời gian (Tiếng Anh & Tiếng Việt)
                time_pattern = (
                    r"\b(?:next|this|last)?\s*(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|weekend|month|tomorrow|today|tonight)\b"
                    r"|\b(?:hôm nay|ngày mai|ngày mốt|cuối tuần này|tuần sau|tuần tới|thứ\s+(?:hai|ba|tư|năm|sáu|bảy|2|3|4|5|6|7)(?:\s+tới)?|chủ nhật)\b"
                )
                times = [m.group(0).strip() for m in re.finditer(time_pattern, query, flags=re.IGNORECASE)]

                # 3. Ngân sách / Số lượng
                budget_pattern = r"\$\s?\d+(?:,\d{3})*(?:\.\d+)?|\b\d+(?:[.,]\d+)?\s*(?:USD|VND|triệu|tr|k)\b|\b\d+\s*(?:days?|nights?|people|ngày|đêm|người)\b"
                details = [m.group(0).strip() for m in re.finditer(budget_pattern, query, flags=re.IGNORECASE)]

                st.write("### Kết quả")
                st.write(f"**Intent:** `{intent_result['labels'][0]}` ({intent_result['scores'][0]*100:.1f}%)")

                st.write("**Entities:**")
                if locations:
                    st.write(f"- **Location:** {', '.join(locations)}")
                if times:
                    st.write(f"- **Time:** {', '.join(times)}")
                if details:
                    st.write(f"- **Budget / Duration:** {', '.join(details)}")
                if not locations and not times and not details:
                    st.write("- Không tìm thấy thực thể rõ ràng")
        else:
            st.warning("Vui lòng nhập yêu cầu!")

# ========== TAB 3: Topics ==========
with tab3:
    st.subheader("Nhận diện chủ đề trong Review")
    review2 = st.text_area(
        "Nhập review (Tiếng Anh hoặc Tiếng Việt):",
        height=130,
        key="review2",
        placeholder="Ví dụ: Đồ ăn đặc sản ở đây cực kỳ ngon và giá cả rất bình dân, nhưng xe buýt di chuyển hơi ít chuyến.",
    )

    threshold = st.slider("Ngưỡng tin cậy", 0.3, 0.9, 0.5, 0.05)

    if st.button("Phát hiện chủ đề", key="btn3", type="primary"):
        if review2.strip():
            with st.spinner("Đang phân tích chủ đề..."):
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
