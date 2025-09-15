# RestaurantAgent: Conversational Ordering Chatbot

RestaurantAgent is a multi-lingual, task-oriented chatbot designed for restaurant food ordering. It leverages a Retrieval-Augmented Generation (RAG) pipeline to provide accurate, menu-grounded responses and integrates with Stripe for secure payment processing. The application is built with Python, using LangChain for the core AI logic and Streamlit for the user interface.



## Features

- **Conversational Ordering**: A full-featured chat interface for browsing the menu, adding/removing items, and completing an order.
- **RAG Pipeline**: Uses a vector database (Chroma) and `Mistral-7B` to ensure responses are grounded in the provided menu data, reducing hallucinations.
- **Multilingual Support**: Automatically detects user language (supports English, Croatian, French, Italian) and translates both input and output.
- **Stateful Conversation**: Manages order state, delivery details, and payment information throughout the session using a Pydantic model and Google Firestore for persistence.
- **Dynamic Entity Extraction**: Uses a combination of alias mapping, regular expressions, and fuzzy matching (`rapidfuzz`) to robustly parse order items, addresses, and payment methods from natural language.
- **Secure Payment Integration**: Integrates with **Stripe** to generate secure checkout links only after all order preconditions (items in cart, valid address) are met.

## Tech Stack

- **Backend**: Python 3.9+
- **AI/LLM Framework**: LangChain
- **Language Model**: `open-mistral-7b`
- **Embeddings**: `mistral-embed`
- **Vector Database**: ChromaDB
- **Web Framework**: Streamlit
- **Data Persistence**: Google Cloud Firestore
- **Payment Processing**: Stripe

## Project Structure

```
.
├── database/               # Raw menu data (.txt files)
├── db/                     # Persisted Chroma vector store
├── .env                    # Environment variables (API keys, etc.)
├── main.py                 # Main application script
├── menu_prices.json        # (Optional) JSON file with menu item prices
├── product_price_id_mapping.json # (Optional) Mapping of item names to Stripe Price IDs
├── requirements.txt        # Python dependencies
└── README.md
```

## Setup and Installation

### 1. Prerequisites

- Python 3.9+
- A Google Cloud project with Firestore enabled.
- A Stripe account with API keys.

### 2. Clone the Repository

```bash
git clone [https://github.com/markogajic13/restaurant-agent.git](https://github.com/markogajic13/restaurant-agent.git)
cd restaurant-agent
```

### 3. Install Dependencies

It is recommended to use a virtual environment.

```bash
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory and add the following keys. You will also need to set up Google Cloud authentication (e.g., via `gcloud auth application-default login`).

```env
# Mistral AI API Key
MISTRAL_API_KEY="your_mistral_api_key"

# Stripe API Keys and Configuration
STRIPE_API_KEY="sk_test_..."
STRIPE_CURRENCY="eur" # or usd, etc.

# Google Cloud Project ID
GCP_PROJECT="your-gcp-project-id"
```

### 5. Prepare the Knowledge Base

1.  Add your restaurant's menu as one or more `.txt` files inside the `database/` directory.
2.  (Optional) If you are using Stripe prices directly, populate `product_price_id_mapping.json` with your product names and their corresponding Stripe Price IDs.
3.  (Optional) If you are not using Stripe for prices, populate `menu_prices.json` with product names and their prices.

### 6. Run the Application

The first time you run the application, it will build the vector database from the files in the `database/` directory. This may take a moment.

```bash
streamlit run main.py
```

The application will now be accessible in your web browser, typically at `http://localhost:8501`.

## How It Works

1.  **Vector Store Creation**: On first run, `build_vector_store()` reads all `.txt` files from the `database` folder, splits them into chunks, creates embeddings using Mistral, and stores them in a local Chroma vector database.
2.  **User Interaction**: The Streamlit UI captures user input.
3.  **Language Detection & Translation**: The user's language is detected, and the input is translated to a pivot language (English or Croatian) for processing.
4.  **RAG Pipeline**: LangChain's `create_retrieval_chain` is used.
    - A **history-aware retriever** first reformulates the user's query to be a standalone question.
    - The retriever fetches relevant menu information from the ChromaDB.
    - The LLM generates a response grounded in the retrieved context.
5.  **Dialogue & State Management**: The `process_user_input` function is the core orchestrator. It uses helper functions to passively extract entities (address, payment), classifies the user's **intent**, and then updates the `ConversationMemory` Pydantic model. All changes are saved to Firestore.
6.  **Payment**: When the user is ready to check out and all preconditions are met, the `build_checkout` function calls the Stripe API to create a secure payment session and link.
7.  **Response**: The generated response is translated back into the user's original language and displayed in the UI.