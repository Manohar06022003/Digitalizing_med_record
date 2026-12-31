# AI-Integrated Medical Record Digitalization System (with RAG)

A Django web application for securely digitalizing, managing, and querying medical & legal records using a **Retrieval-Augmented Generation (RAG)** pipeline powered by **ChromaDB** and the **Google Gemini API**.

## Key Features
- **Secure Record Management:** User authentication, document upload (PDF, DOCX, TXT), dashboard overview, and record deletion.
- **Automated RAG Ingestion Pipeline (`core/rag.py`):**
  - Extracts text from uploaded PDFs (`pypdf`), Word documents (`python-docx`), and text files.
  - Splits documents into sentence-aware overlapping chunks (`chunk_size=500`, `chunk_overlap=100`).
  - Stores vector embeddings in a persistent **ChromaDB** collection using cosine similarity with `{user_id, record_id, title}` metadata.
- **Per-User Access Control & Metadata Filtering:** Every RAG query filters ChromaDB strictly by `user_id == request.user.id`, ensuring users can only query their own uploaded records.
- **Grounded Med AI Chat (`/core/ai-chat/`):**
  - Retrieves Top-K relevant chunks and injects them into a strict grounding system prompt for **Google Gemini** (`gemini-2.5-flash`).
  - Displays source document citations under each answer and prevents XSS using safe DOM rendering.
  - Automatically deletes associated vector chunks from ChromaDB whenever a record is deleted.
- **Security Best Practices:** Secrets (`SECRET_KEY`, `GEMINI_API_KEY`, `DEBUG`) loaded via `.env` (`python-dotenv`), `.env` excluded via `.gitignore`, CSRF protection and `@login_required` enforced on `/core/ai-chat/`.

## Tech Stack
- **Backend:** Python, Django, SQLite
- **RAG & AI:** ChromaDB (Vector Database), Google Gemini API, `pypdf`, `python-docx`
- **Frontend:** HTML, CSS, Bootstrap 5, Vanilla JavaScript

## Setup & Run Locally

1. **Clone the repository and create a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Copy `digital_records/.env.example` to `digital_records/.env` and add your free [Google AI Studio](https://aistudio.google.com/apikey) Gemini API key:
   ```env
   SECRET_KEY=your-django-secret-key
   DEBUG=True
   ALLOWED_HOSTS=127.0.0.1,localhost
   GEMINI_API_KEY=your-google-gemini-api-key
   GEMINI_MODEL=gemini-2.5-flash
   ```

4. **Run migrations and start the server:**
   ```bash
   cd digital_records
   python manage.py migrate
   python manage.py runserver
   ```

5. **Run automated RAG & security tests:**
   ```bash
   python manage.py test core
   ```
