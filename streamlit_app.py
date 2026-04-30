# streamlit_app.py
# ============================================================
# Streamlit RAG Chatbot
# - Converted from notebook-style RAG workflow to Streamlit app
# - PDF upload -> parsing -> chunking -> embedding -> vector search -> GPT answer
# ============================================================
#
# Recommended install:
# pip install streamlit openai pypdf numpy python-dotenv
#
# Optional, for better PDF parsing:
# pip install "unstructured[pdf]"
#
# Run:
# streamlit run streamlit_app.py

import os
import re
import math
from typing import List, Dict, Any

import streamlit as st


# ============================================================
# 0. Dependency check
# ============================================================

missing_packages = []

try:
    import numpy as np
except ImportError:
    np = None
    missing_packages.append("numpy")

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None
    missing_packages.append("openai")

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None
    missing_packages.append("pypdf")

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

# Optional parser
try:
    from unstructured.partition.pdf import partition_pdf
except Exception:
    partition_pdf = None


# ============================================================
# 1. Streamlit basic UI
# ============================================================

st.set_page_config(
    page_title="논문 기반 RAG 챗봇",
    page_icon="📚",
    layout="wide"
)

st.title("📚 논문 / PDF 기반 RAG 챗봇")
st.caption("PDF 문서를 업로드하면 문서 내용을 기반으로 GPT가 답변합니다.")

if missing_packages:
    st.error(
        "필수 라이브러리가 설치되어 있지 않습니다.\n\n"
        f"누락 패키지: {', '.join(missing_packages)}"
    )
    st.code(f"pip install {' '.join(missing_packages)}", language="bash")
    st.stop()

if load_dotenv:
    load_dotenv()


# ============================================================
# 2. API key
# ============================================================

with st.sidebar:
    st.header("🔑 API 설정")

    env_api_key = os.getenv("OPENAI_API_KEY", "")
    api_key_input = st.text_input(
        "OpenAI API Key",
        value=env_api_key,
        type="password",
        help=".env 파일에 OPENAI_API_KEY를 넣어도 됩니다."
    )

    model_name = st.selectbox(
        "답변 모델",
        ["gpt-4o-mini", "gpt-4.1-mini"],
        index=0
    )

    embedding_model_name = st.selectbox(
        "임베딩 모델",
        ["text-embedding-3-small", "text-embedding-3-large"],
        index=0
    )

if not api_key_input:
    st.info("왼쪽 사이드바에 OpenAI API Key를 입력하세요.", icon="🗝️")
    st.stop()

client = OpenAI(api_key=api_key_input)


# ============================================================
# 3. Session state
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = []

if "indexed_file_name" not in st.session_state:
    st.session_state.indexed_file_name = None


# ============================================================
# 4. PDF parsing
# ============================================================

def parse_pdf_with_unstructured(uploaded_file) -> List[Dict[str, Any]]:
    """
    Optional high-quality parser.
    Uses unstructured if installed.
    Returns element-like dicts.
    """
    if partition_pdf is None:
        raise RuntimeError("unstructured is not installed")

    import tempfile

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    elements = partition_pdf(filename=tmp_path, strategy="fast")

    parsed = []
    for el in elements:
        text = str(el).strip()
        if not text:
            continue

        element_type = type(el).__name__
        page_number = getattr(el.metadata, "page_number", None)

        parsed.append({
            "text": text,
            "type": element_type,
            "page": page_number
        })

    return parsed


def parse_pdf_with_pypdf(uploaded_file) -> List[Dict[str, Any]]:
    """
    Basic parser fallback.
    Extracts text page by page.
    """
    reader = PdfReader(uploaded_file)
    parsed = []

    for page_idx, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        page_text = page_text.strip()

        if page_text:
            parsed.append({
                "text": page_text,
                "type": "PageText",
                "page": page_idx
            })

    return parsed


def parse_pdf(uploaded_file, parser_mode: str) -> List[Dict[str, Any]]:
    uploaded_file.seek(0)

    if parser_mode == "Unstructured 우선":
        try:
            return parse_pdf_with_unstructured(uploaded_file)
        except Exception as e:
            st.warning(f"Unstructured 파싱 실패 → pypdf로 대체합니다. 사유: {e}")
            uploaded_file.seek(0)
            return parse_pdf_with_pypdf(uploaded_file)

    return parse_pdf_with_pypdf(uploaded_file)


# ============================================================
# 5. Chunking
# ============================================================

def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_elements(
    elements: List[Dict[str, Any]],
    max_chunk_size: int = 900,
    overlap: int = 120
) -> List[Dict[str, Any]]:
    """
    Notebook logic converted to Streamlit-friendly function.
    - Title element starts a new section if Unstructured is used.
    - PageText fallback is split by character window.
    - Metadata includes section and pages.
    """
    chunks = []
    current_parts = []
    current_pages = set()
    current_section = "Document Start"

    def save_chunk():
        nonlocal current_parts, current_pages, current_section

        text = normalize_text(" ".join(current_parts))

        if len(text) >= 30:
            chunks.append({
                "text": text,
                "metadata": {
                    "section": current_section,
                    "pages": sorted(list(current_pages))
                }
            })

        current_parts = []
        current_pages = set()

    for el in elements:
        el_text = normalize_text(el.get("text", ""))
        el_type = el.get("type", "")
        page = el.get("page")

        if not el_text:
            continue

        if el_type in ["Footer", "Header", "PageNumber"]:
            continue

        # If using pypdf, each page can be long. Split it first.
        if len(el_text) > max_chunk_size:
            if current_parts:
                save_chunk()

            start = 0
            while start < len(el_text):
                end = start + max_chunk_size
                part = el_text[start:end]

                chunks.append({
                    "text": part,
                    "metadata": {
                        "section": current_section,
                        "pages": [page] if page else []
                    }
                })

                if end >= len(el_text):
                    break

                start = end - overlap

            continue

        if el_type == "Title":
            if current_parts:
                save_chunk()

            current_section = el_text
            current_parts.append(el_text)
            if page:
                current_pages.add(page)
            continue

        candidate = normalize_text(" ".join(current_parts + [el_text]))

        if len(candidate) > max_chunk_size and current_parts:
            previous_tail = normalize_text(" ".join(current_parts))[-overlap:] if overlap > 0 else ""
            save_chunk()

            if previous_tail:
                current_parts.append(previous_tail)
            current_parts.append(el_text)
        else:
            current_parts.append(el_text)

        if page:
            current_pages.add(page)

    if current_parts:
        save_chunk()

    return chunks


# ============================================================
# 6. Embedding and in-memory vector DB
# ============================================================

def get_embedding(text: str, embedding_model: str) -> List[float]:
    response = client.embeddings.create(
        model=embedding_model,
        input=text
    )
    return response.data[0].embedding


def cosine_similarity(vec1, vec2) -> float:
    a = np.array(vec1)
    b = np.array(vec2)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def tokenize(text: str) -> List[str]:
    return re.findall(r"[가-힣A-Za-z0-9]+", text.lower())


def keyword_score(query: str, text: str) -> float:
    query_tokens = tokenize(query)
    text_tokens = tokenize(text)

    if not query_tokens or not text_tokens:
        return 0.0

    text_counter = {}
    for token in text_tokens:
        text_counter[token] = text_counter.get(token, 0) + 1

    score = 0.0
    for token in query_tokens:
        if token in text_counter:
            score += 1 + math.log(1 + text_counter[token])

    return score / len(query_tokens)


def build_vector_store(
    chunks: List[Dict[str, Any]],
    embedding_model: str
) -> List[Dict[str, Any]]:
    vector_store = []

    progress = st.progress(0)
    total = len(chunks)

    for idx, chunk in enumerate(chunks, start=1):
        embedding = get_embedding(chunk["text"], embedding_model)

        vector_store.append({
            "id": f"chunk_{idx}",
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "embedding": embedding
        })

        progress.progress(idx / total)

    progress.empty()
    return vector_store


def search_chunks(
    query: str,
    vector_store: List[Dict[str, Any]],
    embedding_model: str,
    top_k: int = 5,
    dense_weight: float = 0.75
) -> List[Dict[str, Any]]:
    """
    Hybrid search:
    - dense vector similarity
    - sparse keyword overlap score
    """
    if not vector_store:
        return []

    query_embedding = get_embedding(query, embedding_model)

    scored = []
    for item in vector_store:
        dense = cosine_similarity(query_embedding, item["embedding"])
        sparse = keyword_score(query, item["text"])
        hybrid = dense_weight * dense + (1 - dense_weight) * sparse

        scored.append({
            **item,
            "dense_score": dense,
            "sparse_score": sparse,
            "score": hybrid
        })

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


# ============================================================
# 7. Prompt and answer generation
# ============================================================

def make_context(chunks: List[Dict[str, Any]]) -> str:
    context_parts = []

    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        section = meta.get("section", "N/A")
        pages = meta.get("pages", [])

        context_parts.append(
            f"""[출처 {i}]
섹션: {section}
페이지: {pages}
검색점수: {chunk.get("score", 0):.4f}
내용:
{chunk["text"]}
"""
        )

    return "\n\n".join(context_parts)


def generate_answer(
    question: str,
    retrieved_chunks: List[Dict[str, Any]],
    chat_history: List[Dict[str, str]],
    model: str
) -> str:
    context = make_context(retrieved_chunks)

    system_prompt = """
당신은 사용자가 업로드한 PDF 문서를 기반으로 답변하는 한국어 RAG 챗봇입니다.

규칙:
1. 반드시 제공된 문서 맥락을 우선 근거로 답변하세요.
2. 문서에 없는 내용은 추측하지 말고 "업로드된 문서에서 해당 내용을 찾을 수 없습니다."라고 답하세요.
3. 답변은 핵심부터 간결하게 작성하세요.
4. 가능하면 답변 마지막에 참고한 출처 번호를 표시하세요.
"""

    recent_history = chat_history[-6:]

    messages = [
        {"role": "system", "content": system_prompt},
        *recent_history,
        {
            "role": "user",
            "content": f"""
아래는 검색된 문서 맥락입니다.

{context}

사용자 질문:
{question}

위 문서 맥락을 바탕으로 답변하세요.
"""
        }
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2
    )

    return response.choices[0].message.content or ""


# ============================================================
# 8. Sidebar controls
# ============================================================

with st.sidebar:
    st.header("📄 문서 설정")

    uploaded_pdf = st.file_uploader(
        "PDF 파일 업로드",
        type=["pdf"],
        accept_multiple_files=False
    )

    parser_mode = st.selectbox(
        "PDF 파서",
        ["pypdf 기본", "Unstructured 우선"],
        index=0,
        help="Unstructured를 쓰려면 별도 설치가 필요합니다."
    )

    max_chunk_size = st.slider("청크 크기", 500, 1800, 900, step=100)
    overlap = st.slider("청크 오버랩", 0, 400, 120, step=20)
    top_k = st.slider("검색 결과 수", 1, 10, 5)
    dense_weight = st.slider("벡터 검색 비중", 0.0, 1.0, 0.75, 0.05)

    if st.button("문서 인덱싱", type="primary"):
        if uploaded_pdf is None:
            st.warning("먼저 PDF 파일을 업로드하세요.")
        else:
            try:
                with st.spinner("PDF를 파싱하는 중입니다..."):
                    elements = parse_pdf(uploaded_pdf, parser_mode)

                if not elements:
                    st.error("PDF에서 텍스트를 추출하지 못했습니다. 스캔본 PDF라면 OCR 처리가 필요합니다.")
                else:
                    with st.spinner("문서를 청크로 분할하는 중입니다..."):
                        chunks = chunk_elements(
                            elements,
                            max_chunk_size=max_chunk_size,
                            overlap=overlap
                        )

                    if not chunks:
                        st.error("생성된 청크가 없습니다.")
                    else:
                        with st.spinner("임베딩을 생성하고 벡터 DB를 구축하는 중입니다..."):
                            st.session_state.vector_store = build_vector_store(
                                chunks,
                                embedding_model_name
                            )
                            st.session_state.indexed_file_name = uploaded_pdf.name

                        st.success(
                            f"인덱싱 완료: {uploaded_pdf.name} / "
                            f"{len(elements)}개 요소 / {len(chunks)}개 청크"
                        )

            except Exception as e:
                st.error(f"문서 인덱싱 중 오류가 발생했습니다: {e}")

    if st.button("대화 초기화"):
        st.session_state.messages = []
        st.rerun()

    if st.button("문서 인덱스 초기화"):
        st.session_state.vector_store = []
        st.session_state.indexed_file_name = None
        st.success("문서 인덱스를 초기화했습니다.")


# ============================================================
# 9. Main app
# ============================================================

col_status, col_help = st.columns([2, 1])

with col_status:
    if st.session_state.vector_store:
        st.success(
            f"현재 인덱싱된 문서: {st.session_state.indexed_file_name} "
            f"({len(st.session_state.vector_store)}개 청크)"
        )
    else:
        st.warning("아직 인덱싱된 문서가 없습니다. 왼쪽에서 PDF를 업로드하고 '문서 인덱싱'을 누르세요.")

with col_help:
    with st.expander("설치 명령어"):
        st.code(
            "pip install streamlit openai pypdf numpy python-dotenv\n"
            "# 선택: pip install \"unstructured[pdf]\"",
            language="bash"
        )


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if prompt := st.chat_input("문서에 대해 질문하세요."):
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not st.session_state.vector_store:
            answer = "먼저 PDF를 업로드하고 문서 인덱싱을 완료해 주세요."
            st.warning(answer)
        else:
            try:
                with st.spinner("관련 문서를 검색하고 답변을 생성하는 중입니다..."):
                    retrieved_chunks = search_chunks(
                        query=prompt,
                        vector_store=st.session_state.vector_store,
                        embedding_model=embedding_model_name,
                        top_k=top_k,
                        dense_weight=dense_weight
                    )

                    answer = generate_answer(
                        question=prompt,
                        retrieved_chunks=retrieved_chunks,
                        chat_history=st.session_state.messages,
                        model=model_name
                    )

                st.markdown(answer)

                with st.expander("참고한 문서 조각 보기"):
                    for i, chunk in enumerate(retrieved_chunks, start=1):
                        meta = chunk.get("metadata", {})
                        st.markdown(
                            f"""
**출처 {i}**
- 섹션: `{meta.get("section", "N/A")}`
- 페이지: `{meta.get("pages", [])}`
- Dense Score: `{chunk.get("dense_score", 0):.4f}`
- Sparse Score: `{chunk.get("sparse_score", 0):.4f}`
- Hybrid Score: `{chunk.get("score", 0):.4f}`

```text
{chunk["text"][:1600]}
```
"""
                        )

            except Exception as e:
                answer = f"답변 생성 중 오류가 발생했습니다: {e}"
                st.error(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
