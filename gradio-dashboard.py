import pandas as pd
import numpy as np
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma

import gradio as gr
import os

load_dotenv()

# Load and prepare book data
books = pd.read_csv("books_with_emotions.csv")
books["large_thumbnail"] = books["thumbnail"] + "&fife=w800"
books["large_thumbnail"] = np.where(
    books["large_thumbnail"].isna(),
    "cover-not-found.jpeg",
    books["large_thumbnail"],
)

# Load documents for semantic search
raw_documents = TextLoader("tagged_description.txt", encoding="utf-8").load()
text_splitter = CharacterTextSplitter(separator="\n", chunk_size=200, chunk_overlap=0)
documents = text_splitter.split_documents(raw_documents)

# Initialize embeddings
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    print("Warning: OPENAI_API_KEY not found. Using free HuggingFace embeddings.")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
else:
    print("OpenAI API key found, using OpenAI embeddings.")
    from langchain_openai import OpenAIEmbeddings

    embeddings = OpenAIEmbeddings()

# Create Chroma vector database
db_books = Chroma.from_documents(documents, embeddings)


def retrieve_semantic_recommendations(
        query: str,
        category: str = None,
        tone: str = None,
        initial_top_k: int = 50,
        final_top_k: int = 50,  # Adjusted to fit 2 rows of 7
) -> pd.DataFrame:
    """Retrieves and filters book recommendations."""
    recs = db_books.similarity_search(query, k=initial_top_k)
    books_list = [int(rec.page_content.strip('"').split()[0]) for rec in recs]
    book_recs = books[books["isbn13"].isin(books_list)].head(initial_top_k)

    if category != "All":
        book_recs = book_recs[book_recs["simple_categories"] == category]

    if tone == "Happy":
        book_recs = book_recs.sort_values(by="joy", ascending=False)
    elif tone == "Surprising":
        book_recs = book_recs.sort_values(by="surprise", ascending=False)
    elif tone == "Angry":
        book_recs = book_recs.sort_values(by="anger", ascending=False)
    elif tone == "Suspenseful":
        book_recs = book_recs.sort_values(by="fear", ascending=False)
    elif tone == "Sad":
        book_recs = book_recs.sort_values(by="sadness", ascending=False)

    return book_recs.head(final_top_k)


def recommend_books(query: str, category: str, tone: str):
    """
    Processes the query and returns updates for the gallery and status displays.
    """
    if not query or not query.strip():
        # If the query is empty, hide everything and return
        return gr.update(value=[]), gr.update(visible=False), gr.update(visible=False)

    recommendations = retrieve_semantic_recommendations(query, category, tone)

    # Handle "No Results" case
    if recommendations.empty:
        no_results_message = gr.update(
            value="<h3 style='text-align:center; color: #B0B8C0;'>Sorry, no recommendations found. Please try another search.</h3>",
            visible=True
        )
        return gr.update(value=[]), gr.update(visible=False), no_results_message

    results = []
    for _, row in recommendations.iterrows():
        title = row['title']
        # Truncate title for a cleaner caption
        caption_title = (title[:20] + '...') if len(title) > 23 else title
        results.append((row["large_thumbnail"], caption_title))

    # If results are found, show the gallery and hide any status messages
    return gr.update(value=results), gr.update(visible=True), gr.update(visible=False)


categories = ["All"] + sorted(books["simple_categories"].dropna().unique())
tones = ["All", "Happy", "Surprising", "Angry", "Suspenseful", "Sad"]

custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Roboto+Slab:wght@400;700&display=swap');

/* --- General App Styling --- */
body, .gradio-container {
    font-family: 'Roboto Slab', serif !important;
    background: #2C333A !important;
    color: #EAEAEA !important;
    margin: 0;
    padding: 0;
}

/* --- Full-Width, Sticky App Header --- */
#app-header {
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    z-index: 1000;
    background-color: #111111;
    padding: 10px 25px;
    display: flex;
    align-items: center;
    color: white;
    box-sizing: border-box;
}
.app-logo {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-left: 20px; /* Shift title slightly to the right */
}
.app-title {
    font-size: 1.6rem;
    font-weight: 700;
}

/* --- Main Content Wrapper --- */
.content-wrapper {
    padding-top: 70px; /* Leave space for the fixed header */
}

/* --- Search Header Title --- */
.search-header {
    text-align: center;
    padding: 2rem 1rem;
}
.search-header h1 {
    color: #EAEAEA;
    font-size: 2.8rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}

/* --- Input Controls Section --- */
.input-section { max-width: 768px; margin: 0 auto; padding: 1rem; }
.block-label { color: #B0B8C0 !important; }

/* Search Box */
#search-box textarea {
    text-align: center;
    font-size: 1.1rem !important;
    border-radius: 25px !important;
    border: 1px solid #555 !important;
    background-color: #3A424A !important;
    color: #EAEAEA !important;
    padding: 15px !important;
}

/* Dropdowns */
.dropdown-row { justify-content: center; gap: 20px; }
.gradio-dropdown {
    background-color: #3A424A !important;
    border-radius: 10px !important;
    border: 1px solid #555 !important;
}

/* Submit Button */
#submit-button {
    border-radius: 25px !important;
    font-weight: bold !important;
    max-width: 300px;
    margin: 1.5rem auto !important;
    display: block !important;
    background: #1E6FBA !important;
    color: white !important;
    border: none !important;
}
#submit-button:hover { background: #165A9C !important; }

/* --- Status/Loading Message --- */
#status-display {
    max-width: 1200px;
    margin: -1rem auto 1rem auto;
}

/* --- Recommendations Section --- */
.recommendations-container {
    max-width: 1200px;
    margin: 0 auto; /* Center the container */
    padding: 20px;
    background-color: #3A424A;
    border: 1px solid #555;
    border-radius: 15px;
}
.recommendations-container h2 {
    text-align: center;
    color: #EAEAEA;
    font-size: 2rem;
    margin-top: 0;
    margin-bottom: 1.5rem;
}
#recommendation-gallery { background-color: transparent !important; }
#recommendation-gallery .gallery-item {
    border-radius: 10px !important; /* Rounded corners for book covers */
    overflow: hidden !important;
    box-shadow: none !important;
    border: none !important;
    background: transparent !important;
}
#recommendation-gallery .caption {
    background: rgba(0,0,0,0.7) !important;
    color: #EAEAEA !important;
    font-size: 0.9rem !important;
}
"""

# Build the Gradio Blocks interface
with gr.Blocks(
        theme=gr.themes.Default(),
        css=custom_css,
        title="Meet New Books"
) as dashboard:
    # App Header
    gr.HTML("""
        <div id="app-header">
            <div class="app-logo">
                <svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"></path><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"></path></svg>
                <span class="app-title">Meet New Books</span>
            </div>
        </div>
    """)

    # Main content area
    with gr.Column(elem_classes="content-wrapper"):
        # Search title
        gr.HTML("""
            <div class="search-header">
                <h1>What Would You Like To Read?</h1>
            </div>
        """)

        # Input controls
        with gr.Column(elem_classes="input-section"):
            user_query = gr.Textbox(
                label="",
                placeholder="Enter a description, theme, or topic...",
                elem_id="search-box",
                lines=1
            )
            with gr.Row(elem_classes="dropdown-row"):
                category_dropdown = gr.Dropdown(choices=categories, label="Select a category", value="All")
                tone_dropdown = gr.Dropdown(choices=tones, label="Select an emotional tone", value="All")

            submit_button = gr.Button("Find Recommendations", elem_id="submit-button")

        # A single component for status messages (Loading, No Results)
        status_display = gr.Markdown(
            "<h3 style='text-align:center; color: #B0B8C0;'>Loading...</h3>",
            elem_id="status-display",
            visible=False
        )

        # The container for recommendations, initially hidden
        with gr.Column(elem_classes="recommendations-container", visible=False) as recommendations_container:
            gr.Markdown("<h2>Recommendations</h2>")
            output_gallery = gr.Gallery(
                label="",
                columns=7,
                rows=2,
                object_fit="cover",
                height="auto",
                show_label=False,
                elem_id="recommendation-gallery"
            )

        submit_button.click(
            fn=lambda: (
                gr.update(value="<h3 style='text-align:center; color: #B0B8C0;'>Loading...</h3>", visible=True),
                gr.update(visible=False),
                gr.update(value=[])
            ),
            outputs=[status_display, recommendations_container, output_gallery]
        ).then(
            fn=recommend_books,
            inputs=[user_query, category_dropdown, tone_dropdown],
            outputs=[output_gallery, recommendations_container, status_display]
        )

if __name__ == "__main__":
    dashboard.launch()