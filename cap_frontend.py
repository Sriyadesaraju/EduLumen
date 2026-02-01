import streamlit as st
import time
import cv2
import mediapipe as mp
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import numpy as np
import os
import glob
from llama_index.core import (
    Settings,
    VectorStoreIndex,
    StorageContext,
    SimpleDirectoryReader
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
import faiss
from transformers import pipeline

# ---------------------------------------------------
# RAG MODEL SETUP
# ---------------------------------------------------

@st.cache_resource
def initialize_rag_system():
    """Initialize the RAG system with documents and models."""
    try:
        # Find PDF files in the current directory
        pdf_files = glob.glob("*.pdf") + glob.glob("**/*.pdf", recursive=True)
        
        if not pdf_files:
            # Try common paths
            possible_paths = [
                "OOP.pdf",
                "data/OOP.pdf",
                "documents/OOP.pdf",
                "/content/OOP.pdf"
            ]
            pdf_files = [p for p in possible_paths if os.path.exists(p)]
        
        if not pdf_files:
            return None, "No PDF files found. Please add a PDF file to the project directory."
        
        # Use the first PDF found
        pdf_path = pdf_files[0]
        
        # Configure RAG settings
        Settings.embed_model = HuggingFaceEmbedding(
            model_name="BAAI/bge-small-en-v1.5"
        )
        
        Settings.text_splitter = SentenceSplitter(
            chunk_size=800,
            chunk_overlap=100
        )
        
        # Load documents
        with st.spinner(f"Loading document: {pdf_path}..."):
            documents = SimpleDirectoryReader(
                input_files=[pdf_path]
            ).load_data()
        
        # Create vector store
        dimension = 384
        faiss_index = faiss.IndexFlatL2(dimension)
        vector_store = FaissVectorStore(faiss_index)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        # Build index
        with st.spinner("Building vector index..."):
            index = VectorStoreIndex.from_documents(
                documents,
                storage_context=storage_context
            )
        
        # Create retriever
        retriever = index.as_retriever(similarity_top_k=3)
        
        # Initialize LLM
        with st.spinner("Loading language model..."):
            llm = pipeline(
                "text2text-generation",
                model="google/flan-t5-base",
                max_new_tokens=200
            )
        
        return {"retriever": retriever, "llm": llm, "pdf_path": pdf_path}, None
        
    except Exception as e:
        return None, f"Error initializing RAG system: {str(e)}"

def query_rag(rag_system, question):
    """Query the RAG system with a question and return the answer."""
    try:
        retriever = rag_system["retriever"]
        llm = rag_system["llm"]
        
        # Retrieve relevant nodes
        nodes = retriever.retrieve(question)
        
        # Build context from retrieved nodes
        context = "\n\n".join(
            [n.node.get_content() for n in nodes]
        )
        
        # Create prompt
        prompt = f"""
Answer the question using ONLY the context below.
If the answer is not present, say "Not found in document".

Context:
{context}

Question:
{question}

Answer:
"""
        
        # Generate answer
        answer = llm(prompt)[0]["generated_text"]
        
        # Get source information
        sources = []
        for i, n in enumerate(nodes, 1):
            meta = n.node.metadata
            sources.append({
                "file": meta.get('file_name', 'Unknown'),
                "score": f"{n.score:.4f}"
            })
        
        return answer, sources, None
        
    except Exception as e:
        return None, None, f"Error querying RAG system: {str(e)}"

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(page_title="EduLumen AI", layout="wide")

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background-color: #0f1113;
    color: #e6e6e6;
}
.stButton>button {
    background-color: #1e1f21;
    color: white;
    border-radius: 999px;
}
.timer-box {
    text-align:center;
    font-size: 26px;
    color:#ff4b4b;
    font-weight:600;
}
.violation {
    color:#ff4b4b;
    font-weight:600;
}
.safe {
    color:#00e676;
    font-weight:600;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# SESSION STATE
# ---------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "focus_minutes" not in st.session_state:
    st.session_state.focus_minutes = 25

if "focus_start_time" not in st.session_state:
    st.session_state.focus_start_time = None

if "focus_running" not in st.session_state:
    st.session_state.focus_running = False

if "violation" not in st.session_state:
    st.session_state.violation = False

if "rag_system" not in st.session_state:
    st.session_state.rag_system = None
    st.session_state.rag_error = None

# Initialize RAG system
if st.session_state.rag_system is None and st.session_state.rag_error is None:
    rag_system, error = initialize_rag_system()
    if error:
        st.session_state.rag_error = error
    else:
        st.session_state.rag_system = rag_system

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------
with st.sidebar:
    st.markdown("## ⏱ Focus Mode (Proctored)")

    st.session_state.focus_minutes = st.slider(
        "Session length (minutes)",
        5, 90, st.session_state.focus_minutes
    )

    if st.button("▶ Start Focus"):
        st.session_state.focus_start_time = time.time()
        st.session_state.focus_running = True
        st.session_state.violation = False

    if st.button("⏹ Stop Focus"):
        st.session_state.focus_running = False

# ---------------------------------------------------
# TIMER LOGIC (NON-BLOCKING)
# ---------------------------------------------------
remaining_seconds = 0

if st.session_state.focus_running and not st.session_state.violation:
    elapsed = time.time() - st.session_state.focus_start_time
    remaining_seconds = int(st.session_state.focus_minutes * 60 - elapsed)

    if remaining_seconds <= 0:
        st.session_state.focus_running = False
        st.success("✅ Focus session completed!")

# ---------------------------------------------------
# MEDIAPIPE PROCTORING
# ---------------------------------------------------
mp_face = mp.solutions.face_detection

class ProctorProcessor(VideoProcessorBase):
    def __init__(self):
        self.face_detector = mp_face.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.6
        )

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.face_detector.process(rgb)

        # RULES
        if not results.detections:
            st.session_state.violation = True

        elif len(results.detections) > 1:
            st.session_state.violation = True

        else:
            st.session_state.violation = False

        # Draw detections
        if results.detections:
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                h, w, _ = img.shape
                x1 = int(bbox.xmin * w)
                y1 = int(bbox.ymin * h)
                x2 = int((bbox.xmin + bbox.width) * w)
                y2 = int((bbox.ymin + bbox.height) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        return img

# ---------------------------------------------------
# MAIN UI
# ---------------------------------------------------
st.markdown("<h1 style='text-align:center;'>EduLumen AI</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>AI-powered academic assistant</p>", unsafe_allow_html=True)

# TIMER DISPLAY
if st.session_state.focus_running:
    mins, secs = divmod(max(remaining_seconds, 0), 60)
    st.markdown(
        f"<div class='timer-box'>⏰ {mins:02d}:{secs:02d}</div>",
        unsafe_allow_html=True
    )

# VIOLATION ALERT
if st.session_state.violation:
    st.error("⚠️ Proctoring violation detected! Timer paused.")

# ---------------------------------------------------
# CAMERA STREAM
# ---------------------------------------------------
st.markdown("### 🎥 Proctoring Camera")

webrtc_streamer(
    key="proctor",
    video_processor_factory=ProctorProcessor,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

# ---------------------------------------------------
# CHAT SECTION
# ---------------------------------------------------
st.divider()

# Show RAG system status
if st.session_state.rag_error:
    st.warning(f"⚠️ {st.session_state.rag_error}")
    st.info("💡 To fix this, add a PDF file to your project directory and refresh the page.")
elif st.session_state.rag_system:
    st.success(f"✅ RAG system ready! Loaded: {st.session_state.rag_system.get('pdf_path', 'Unknown')}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask anything...")

if prompt:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Get response from RAG system
    with st.chat_message("assistant"):
        if st.session_state.rag_system:
            with st.spinner("Thinking..."):
                answer, sources, error = query_rag(st.session_state.rag_system, prompt)
            
            if error:
                response = f"❌ Error: {error}"
            elif answer:
                response = f"📘 {answer}"
                # Add source information if available
                if sources:
                    response += "\n\n**Sources:**"
                    for i, source in enumerate(sources, 1):
                        response += f"\n{i}. {source['file']} (Score: {source['score']})"
            else:
                response = "📘 I couldn't generate an answer. Please try rephrasing your question."
        else:
            response = "⚠️ RAG system is not initialized. Please check the error message above."
        
        st.markdown(response)
        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })
