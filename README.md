# RestaurantAgent: Conversational Ordering Chatbot

A multi-lingual, task-oriented chatbot designed for restaurant food ordering. RestaurantAgent leverages a Retrieval-Augmented Generation (RAG) pipeline to provide accurate, menu-grounded responses and integrates with Stripe for secure payment processing.

## 🌟 Features

- **Conversational Ordering**: Full-featured chat interface for browsing the menu, adding/removing items, and completing orders
- **RAG Pipeline**: Uses vector database (Chroma) and Mistral-7B to ensure responses are grounded in provided menu data, reducing hallucinations
- **Multilingual Support**: Automatically detects user language (supports English, Croatian, French, Italian) and translates both input and output
- **Stateful Conversation**: Manages order state, delivery details, and payment information throughout the session using Pydantic models and Google Firestore for persistence
- **Dynamic Entity Extraction**: Uses alias mapping, regular expressions, and fuzzy matching (rapidfuzz) to robustly parse order items, addresses, and payment methods from natural language
- **Secure Payment Integration**: Integrates with Stripe to generate secure checkout links only after all order preconditions are met

## 🛠 Tech Stack

- **Backend**: Python 3.9+
- **AI/LLM Framework**: LangChain
- **Language Model**: open-mistral-7b
- **Embeddings**: mistral-embed
- **Vector Database**: ChromaDB
- **Web Framework**: Streamlit
- **Data Persistence**: Google Cloud Firestore
- **Payment Processing**: Stripe
- **Dependency Management**: Poetry

## 📁 Project Structure

```
.
├── .env                              # Environment variables (API keys)
├── .gitignore                        # Specifies files for Git to ignore
├── poetry.lock                       # Poetry lock file for deterministic installs
├── pyproject.toml                    # Project metadata and dependencies for Poetry
├── README.md                         # This README file
└── restaurant/
    ├── database/
    │   └── podroom_restaurant.txt    # Raw menu data
    ├── db/
    │   └── chroma_db/               # Persisted Chroma vector store
    ├── reports/                     # Generated analytics reports and charts
    ├── download_from_firestore.py   # Script to export Firestore data
    ├── firebase-service-key.json    # (Untracked) GCP service account key
    ├── live_analytics.py            # Script to generate live analytics
    ├── menu.py                      # Main application script
    ├── product_price_id_mapping.json # Mapping of items to Stripe Price IDs
    └── rag_agent.py                 # Core RAG agent logic
```

## 🚀 Setup and Installation

### 1. Prerequisites

- Python 3.9+
- Poetry for dependency management
- A Google Cloud project with Firestore enabled
- A Stripe account with API keys

### 2. Clone the Repository

```bash
git clone https://github.com/markogajic13/restaurant-agent-chatbot.git
cd restaurant-agent-chatbot
```

### 3. Install Dependencies

This project uses Poetry to manage dependencies:

```bash
poetry install
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory and add the following keys:

```bash
# Mistral AI API Key
MISTRAL_API_KEY="your_mistral_api_key"

# Stripe API Keys and Configuration
STRIPE_API_KEY="sk_test_..."
STRIPE_CURRENCY="eur"  # or usd, etc.

# Google Cloud Project ID
GCP_PROJECT="your-gcp-project-id"
```

**Additional Setup Requirements:**
- Set up Google Cloud authentication (e.g., via `gcloud auth application-default login`)
- Place your `firebase-service-key.json` inside the `restaurant/` directory

### 5. Prepare the Knowledge Base

- Add your restaurant's menu as one or more `.txt` files inside the `restaurant/database/` directory
- (Optional) If you are using Stripe prices directly, populate `restaurant/product_price_id_mapping.json` with your product names and their corresponding Stripe Price IDs

### 6. Run the Application

The first time you run the application, it will build the vector database:

```bash
streamlit run restaurant/menu.py
```

> **Note**: Adjust `menu.py` if your main Streamlit script has a different name

The application will now be accessible in your web browser, typically at `http://localhost:8501`.

## ⚙️ How It Works

### 1. Vector Store Creation
On first run, the application reads all `.txt` files from the database folder, splits them into chunks, creates embeddings using Mistral, and stores them in a local Chroma vector database.

### 2. User Interaction
The Streamlit UI captures user input.

### 3. Language Detection & Translation
The user's language is detected, and the input is translated to a pivot language for processing.

### 4. RAG Pipeline
LangChain's `create_retrieval_chain` is used:
- A history-aware retriever first reformulates the user's query to be a standalone question
- The retriever fetches relevant menu information from ChromaDB
- The LLM generates a response grounded in the retrieved context

### 5. Dialogue & State Management
The `process_user_input` function is the core orchestrator:
- Uses helper functions to passively extract entities
- Classifies the user's intent
- Updates the ConversationMemory Pydantic model
- Changes are saved to Firestore

### 6. Payment
When all preconditions are met, the `build_checkout` function calls the Stripe API to create a secure payment session.

### 7. Response
The generated response is translated back into the user's original language and displayed in the UI.

