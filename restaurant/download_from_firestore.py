import argparse
import base64
import json
import os
from datetime import datetime

from google.cloud import firestore
from google.oauth2 import service_account

def serialize_value(value):
    """
    Recursively serializes Firestore document values into JSON-compatible formats.
    """
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, bytes):
        return {
            "__type__": "bytes",
            "base64": base64.b64encode(value).decode('utf-8')
        }
    if isinstance(value, dict):
        return {k: serialize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [serialize_value(v) for v in value]
    return value

def fetch_collection(client: firestore.Client, collection_name: str) -> list:
    """Fetches all documents from a specified collection and serializes them."""
    print(f"⬇️  Fetching documents from '{collection_name}' collection...")
    all_docs = []
    collection_ref = client.collection(collection_name)
    
    for doc in collection_ref.stream():
        doc_data = doc.to_dict()
        if not doc_data:
            continue
            
        doc_data['id'] = doc.id
        serialized_doc = serialize_value(doc_data)
        all_docs.append(serialized_doc)
        
    print(f"✅  Found and processed {len(all_docs)} documents in '{collection_name}'.")
    return all_docs

def main():
    """Main function to run the Firestore export."""
    parser = argparse.ArgumentParser(
        description="Download collections from Google Firestore using a service account key and save as a single JSON file."
    )
    parser.add_argument(
        "--key-file",
        required=True,
        help="Path to your Google Cloud service account key JSON file."
    )
    parser.add_argument(
        "--collections",
        nargs='+',
        default=["orders", "metrics", "chat_history"],
        help="A list of collection names to download (space-separated)."
    )
    parser.add_argument(
        "--out-file",
        default="firestore_export.json",
        help="The name of the output JSON file."
    )
    args = parser.parse_args()

    # --- Initialize Firestore Client using the Service Account Key ---
    try:
        print(f"Authenticating using service account key: {args.key_file}...")
        credentials = service_account.Credentials.from_service_account_file(args.key_file)
        project_id = credentials.project_id
        db = firestore.Client(project=project_id, credentials=credentials)
        print(f"Successfully connected to Firestore project: {project_id}")

    except Exception as e:
        print(f"❌ Error: Could not connect to Firestore using the provided key file.")
        print(f"   Please ensure the path is correct and the key file is valid.")
        print(f"   Original error: {e}")
        return

    # --- Fetch Data from Collections ---
    export_data = {}
    for collection in args.collections:
        documents = fetch_collection(db, collection)
        export_data[collection] = documents

    # --- Save Data to JSON File ---
    try:
        with open(args.out_file, "w", encoding="utf-8") as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        print(f"\n🎉 Success! All data has been saved to '{os.path.abspath(args.out_file)}'")
    except Exception as e:
        print(f"❌ Error: Could not write to file '{args.out_file}'.")
        print(f"   Original error: {e}")

if __name__ == "__main__":
    main()