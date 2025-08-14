# 📚 Book Recommender

A book recommendation system that helps you discover your next great read using semantic search and emotion-based filtering.

## ✨ Features

- **Semantic Search** – Finds relevant books based on user descriptions, themes, or topics.
- **Emotion-Based Filtering** – Filter results by emotional tone (Happy, Sad, Suspenseful, Surprising, Angry).
- **Category Filtering** – Narrow results by book categories.
- **Interactive Dashboard** – Built with Gradio for a clean, responsive UI.
- **Vector Search with Embeddings** – Uses HuggingFace embeddings with ChromaDB.
- **Custom Styling** – Modern dark-themed interface with a fixed header and improved user experience.

## 🗂 Project Structure

```
.
├── data-exploration.ipynb       # Data analysis & preprocessing
├── vector-search.ipynb          # Embedding generation & vector database setup
├── text-classfication.ipynb     # Classification pipeline for categories/tags
├── sentiment-analysis.ipynb     # Emotion detection in book descriptions
├── gradio-dashboard.py          # Main Gradio app with search & recommendations
├── books_with_emotions.csv      # Dataset with book metadata & emotion scores
├── tagged_description.txt       # Pre-tagged book descriptions for vector search
└── README.md                    # Project documentation
```

## 🛠 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/sajeena000/book-recommender.git
cd book-recommender
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows use `.venv\Scripts\activate`
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Environment Variables

Create a `.env` file in the root directory if you want to use OpenAI embeddings (optional):

```env
OPENAI_API_KEY=your_openai_api_key_here
```

The app uses HuggingFace embeddings (`all-MiniLM-L6-v2`) by default.

## 🚀 Usage

### Run the Dashboard

```bash
python gradio-dashboard.py
```

This will start the Gradio app and provide a local URL in your terminal:

```
Running on local URL:  http://127.0.0.1:7860
```

Open it in your browser and start searching for books.

## 🔍 How It Works

1. **Data Loading** – The app loads book metadata from `books_with_emotions.csv`.
2. **Document Preparation** – Book descriptions from `tagged_description.txt` are split into chunks for efficient search.
3. **Embeddings** –
   - Uses HuggingFace `all-MiniLM-L6-v2` embeddings by default.
   - Can optionally use OpenAI embeddings if API key is provided.
4. **Vector Search** – Uses **ChromaDB** for similarity search.
5. **Filtering** – Recommendations can be filtered by category or emotional tone.
6. **Interactive UI** – Gradio handles search input, dropdown filters, and result display.

## 📊 Related Notebooks

- **Data Exploration** (`data-exploration.ipynb`) – Data cleaning, formatting, and initial analysis.
- **Vector Search** (`vector-search.ipynb`) – Embedding creation and ChromaDB integration.
- **Text Classification** (`text-classfication.ipynb`) – Assigns categories to books.
- **Sentiment Analysis** (`sentiment-analysis.ipynb`) – Detects emotional tones for filtering.

## 📦 Dependencies

- `pandas`, `numpy`
- `gradio`
- `langchain`, `langchain_community`, `langchain_chroma`
- `huggingface_hub`
- `python-dotenv`
- `openai` *(optional)*

Install them via:

```bash
pip install pandas numpy gradio langchain langchain-community langchain-chroma huggingface_hub python-dotenv openai
```
