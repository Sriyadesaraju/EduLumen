# EduLumen AI

An AI-powered academic assistant with integrated RAG (Retrieval Augmented Generation) capabilities and proctored focus mode for enhanced learning experiences.

## 🎯 Features

### 📚 RAG-Powered Chat Interface
- **Document-based Q&A**: Ask questions about your PDF documents and get accurate answers
- **Source Citations**: View source documents and relevance scores for each answer
- **Intelligent Retrieval**: Uses semantic search to find the most relevant context from your documents

### ⏱️ Focus Mode with Proctoring
- **Timer Management**: Set custom focus sessions (5-90 minutes)
- **Real-time Proctoring**: Face detection using MediaPipe to ensure:
  - Single person in frame
  - User presence monitoring
  - Automatic timer pause on violations
- **WebRTC Camera Integration**: Secure, real-time video streaming for proctoring

### 🎨 Modern UI
- Dark theme interface
- Responsive design
- Real-time status indicators
- Chat history preservation

## 🏗️ Architecture

### Tech Stack
- **Frontend**: Streamlit
- **RAG Framework**: LlamaIndex
- **Vector Store**: FAISS
- **Embeddings**: HuggingFace (BAAI/bge-small-en-v1.5)
- **LLM**: Google Flan-T5-base
- **Computer Vision**: MediaPipe, OpenCV
- **WebRTC**: streamlit-webrtc

### Components
1. **Frontend** (`cap_frontend.py`): Main Streamlit application
2. **RAG Model** (`working1pdf.py`): Original RAG implementation (reference)

## 📋 Prerequisites

- Python 3.8 or higher
- pip package manager
- Webcam (for proctoring feature)
- PDF documents to query

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd projectrag
   ```

2. **Install dependencies**
   ```bash
   pip install streamlit opencv-python mediapipe streamlit-webrtc numpy
   pip install llama-index llama-index-embeddings-huggingface llama-index-vector-stores-faiss
   pip install sentence-transformers faiss-cpu transformers torch
   ```

   Or install all at once:
   ```bash
   pip install streamlit opencv-python mediapipe streamlit-webrtc numpy \
              llama-index llama-index-embeddings-huggingface llama-index-vector-stores-faiss \
              sentence-transformers faiss-cpu transformers torch
   ```

3. **Add your PDF documents**
   - Place PDF files in the project directory
   - The system will automatically detect and load them on startup

## 💻 Usage

1. **Start the application**
   ```bash
   streamlit run cap_frontend.py
   ```

2. **Access the application**
   - Open your browser and navigate to `http://localhost:8501`
   - The app will automatically initialize the RAG system

3. **Using Focus Mode**
   - Set your desired session length in the sidebar
   - Click "▶ Start Focus" to begin
   - Allow camera access for proctoring
   - The timer will pause if violations are detected

4. **Using the Chat Interface**
   - Type your question in the chat input
   - The RAG system will retrieve relevant context from your PDFs
   - View answers with source citations

## 📁 Project Structure

```
projectrag/
├── cap_frontend.py          # Main Streamlit application
├── working1pdf.py          # Original RAG implementation (reference)
├── OOP.pdf                  # Example PDF document
```

## 🔧 Configuration

### RAG Settings
The RAG system is configured with:
- **Embedding Model**: `BAAI/bge-small-en-v1.5` (384 dimensions)
- **Chunk Size**: 800 tokens
- **Chunk Overlap**: 100 tokens
- **Top-K Retrieval**: 3 most relevant chunks
- **LLM**: `google/flan-t5-base` (200 max tokens)

### PDF Detection
The system automatically searches for PDFs in:
- Current directory (`*.pdf`)
- Subdirectories (`**/*.pdf`)
- Common paths: `OOP.pdf`, `data/OOP.pdf`, `documents/OOP.pdf`

## 🎓 How It Works

### RAG Pipeline
1. **Document Loading**: PDFs are loaded and split into chunks
2. **Embedding**: Text chunks are converted to vector embeddings
3. **Indexing**: Vectors are stored in FAISS for fast similarity search
4. **Retrieval**: User queries are embedded and matched against document chunks
5. **Generation**: Retrieved context is fed to the LLM to generate answers

### Proctoring System
1. **Face Detection**: MediaPipe detects faces in the video stream
2. **Rule Enforcement**:
   - No face detected → Violation
   - Multiple faces detected → Violation
   - Single face detected → Safe
3. **Timer Control**: Timer pauses automatically on violations

## 🐛 Troubleshooting

### ModuleNotFoundError
If you encounter import errors:
- Ensure you're using the correct Python version (check with `python --version`)
- Install packages using the same Python interpreter that runs Streamlit
- For Python 3.8: `python3.8 -m pip install <package>`

### No PDF Files Found
- Add PDF files to the project directory
- Refresh the Streamlit app
- Check the status message in the chat section

### Camera Not Working
- Grant camera permissions in your browser
- Check if other applications are using the camera
- Try refreshing the page

### Slow Initialization
- First-time setup downloads models (~350MB total)
- Subsequent runs are faster due to caching
- Be patient during the first initialization

## 📝 Notes

- The RAG system initializes on first load (may take 1-2 minutes)
- Models are cached after first download
- The system supports multiple PDFs (uses the first found)
- Chat history is preserved during the session

## 🔒 Privacy & Security

- Camera data is processed locally (no external transmission)
- Documents are processed on your machine
- No data is sent to external servers (except model downloads from HuggingFace)



## 👤 Authors
Sreesriya Desaraju
B. Sreeya Naidu
Hriday Tej
Ashish



## 🙏 Acknowledgments

- LlamaIndex for the RAG framework
- HuggingFace for embeddings and models
- Streamlit for the web framework
- MediaPipe for computer vision capabilities

---

**Note**: This project was developed as an academic assistant tool. Ensure you have proper permissions for any documents you process.

