import argparse
import base64
import json
import os
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
import matplotlib.pyplot as plt
from google.cloud import firestore
from google.oauth2 import service_account

def ensure_out_dir(out_dir: str):
    """Ensures the output directory exists."""
    os.makedirs(out_dir, exist_ok=True)

def flatten_items(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Flattens the items array within each order into individual rows."""
    rows = []
    for _, r in orders_df.iterrows():
        oid = r.get("order_id") or r.get("id")
        created_at = r.get("created_at")
        status = r.get("status")
        address_city = r.get("address_city")
        total = r.get("total")
        items = r.get("items", []) or []
        for it in items:
            rows.append({
                "order_id": oid,
                "created_at": created_at,
                "status": status,
                "address_city": address_city,
                "item_name": it.get("name"),
                "quantity": it.get("quantity", 0),
                "price_per_item": it.get("price_per_item", 0.0),
                "line_total": (it.get("quantity", 0) or 0) * (it.get("price_per_item", 0.0) or 0.0),
                "order_total": total,
            })
    return pd.DataFrame(rows)

def decode_chat_messages(chat_history: List[Dict[str, Any]]) -> pd.DataFrame:
    """Decodes base64-encoded chat messages."""
    rows = []
    for doc in chat_history:
        # The structure is slightly different when coming live from Firestore
        doc_id = doc.get('id', 'unknown_session')
        for msg_bytes in doc.get("messages", []):
            try:
                # Firestore bytes are decoded directly
                raw = msg_bytes.decode("utf-8", errors="ignore")
                try:
                    obj = json.loads(raw)
                    mtype = obj.get("type", "unknown")
                    content = obj.get("content", "")
                except json.JSONDecodeError:
                    mtype = "unknown_format"
                    content = raw
                rows.append({"session_id": doc_id, "type": mtype, "content": content, "n_chars": len(content)})
            except Exception:
                continue
    return pd.DataFrame(rows)

def percentile(series: pd.Series, q: float) -> float:
    """Calculates the specified percentile of a Series."""
    if series.empty:
        return float("nan")
    return float(series.quantile(q))

def plot_time_series(df: pd.DataFrame, time_col: str, value_col: str, agg_func: str, period: str, out_path: str, title: str, ylabel: str):
    """Plots a time series chart from a DataFrame."""
    if time_col not in df.columns or (value_col is not None and value_col not in df.columns and agg_func != 'size'):
        print(f"Skipping plot: Missing required columns '{time_col}' or '{value_col}'.")
        return

    df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
    df_indexed = df.set_index(time_col)
    
    if agg_func == 'size':
        series = df_indexed.resample(period).size()
    elif agg_func == 'sum':
        series = df_indexed[value_col].resample(period).sum()
    else:
        return

    plt.figure()
    series.plot(kind='line', marker='o', linestyle='-')
    plt.title(title)
    plt.xlabel(f"Time ({period}ly)")
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"📊 Chart saved: {out_path}")

# New functions to fetch data directly from Firestore

def fetch_collection(client: firestore.Client, collection_name: str) -> list:
    """Fetches all documents from a specified collection."""
    print(f"⬇️  Fetching documents from '{collection_name}' collection...")
    all_docs = []
    collection_ref = client.collection(collection_name)
    
    for doc in collection_ref.stream():
        doc_data = doc.to_dict()
        if not doc_data:
            continue
        doc_data['id'] = doc.id
        all_docs.append(doc_data)
        
    print(f"✅  Found and processed {len(all_docs)} documents in '{collection_name}'.")
    return all_docs

def main():
    parser = argparse.ArgumentParser(description="Live analytics dashboard for Firestore data.")
    parser.add_argument(
        "--key-file",
        required=True,
        help="Path to your Google Cloud service account key JSON file."
    )
    parser.add_argument(
        "--out-dir",
        default="reports",
        help="Directory for saving CSVs and PNG charts."
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Top-N items for charts."
    )
    args = parser.parse_args()

    ensure_out_dir(args.out_dir)

    # --- Initialize Firestore Client ---
    try:
        print(f"Authenticating using service account key: {args.key_file}...")
        credentials = service_account.Credentials.from_service_account_file(args.key_file)
        db = firestore.Client(project=credentials.project_id, credentials=credentials)
        print(f"Successfully connected to Firestore project: {credentials.project_id}")
    except Exception as e:
        print(f"❌ Error connecting to Firestore: {e}")
        return

    # --- Fetch and Process Data ---
    collections_to_fetch = ["orders", "metrics", "chat_history"]
    data = {name: fetch_collection(db, name) for name in collections_to_fetch}

    # ---------- ORDERS ANALYSIS ----------
    orders_data = data.get("orders", [])
    if orders_data:
        orders = pd.DataFrame(orders_data)
        for c in ("created_at", "updated_at"):
            if c in orders.columns:
                orders[c] = pd.to_datetime(orders[c], errors="coerce")
        
        orders["item_count"] = orders["items"].apply(lambda x: len(x) if isinstance(x, list) else 0)
        orders["has_payment_link"] = orders["payment_link"].astype(str).str.len().gt(0)
        orders["address_valid"] = orders.get("address_valid", False).fillna(False).astype(bool)

        n_orders = len(orders)
        gmv = float(orders.get("total", pd.Series([0.0] * n_orders)).sum())
        aov = gmv / n_orders if n_orders else 0.0

        print("\n=== 📈 ORDERS / SALES ===")
        print(f"Number of orders: {n_orders}")
        print(f"GMV (sum of total): {gmv:.2f}")
        print(f"AOV (average order value): {aov:.2f}")
        
        status_counts = orders["status"].value_counts(dropna=False)
        print("\nStatuses:")
        print(status_counts.to_string())

        items_df = flatten_items(orders)
        items_df.to_csv(os.path.join(args.out_dir, "items_flat.csv"), index=False, encoding="utf-8")
        
        if not items_df.empty:
            item_stats = (items_df
                          .groupby("item_name", dropna=False)
                          .agg(total_qty=("quantity", "sum"),
                               revenue=("line_total", "sum"),
                               orders=("order_id", "nunique"))
                          .sort_values(["revenue", "total_qty"], ascending=False))
            item_stats.to_csv(os.path.join(args.out_dir, "item_popularity.csv"), encoding="utf-8")
            print("\nTop items by revenue:")
            print(item_stats.head(args.top_n).to_string())

            # --- Generate Order Charts ---
            plot_time_series(orders, "created_at", None, "size", "D", os.path.join(args.out_dir, "orders_over_time_daily.png"), "Number of Orders Over Time (Daily)", "Number of Orders")
            plot_time_series(orders, "created_at", "total", "sum", "D", os.path.join(args.out_dir, "revenue_over_time_daily.png"), "Total Revenue Over Time (Daily)", "Revenue")
            
            topn_revenue = item_stats.head(args.top_n).sort_values("revenue", ascending=True)
            plt.figure(figsize=(10, 8))
            plt.barh(topn_revenue.index, topn_revenue["revenue"])
            plt.title(f"Top {args.top_n} Items by Revenue")
            plt.xlabel("Revenue")
            plt.ylabel("Item")
            plt.tight_layout()
            plt.savefig(os.path.join(args.out_dir, "top_items_by_revenue.png"))
            plt.close()
            print(f"📊 Chart saved: {os.path.join(args.out_dir, 'top_items_by_revenue.png')}")

    # ---------- LATENCY ANALYSIS ----------
    metrics_data = data.get("metrics", [])
    if metrics_data:
        lat_all = [lat for m in metrics_data for lat in m.get("latency", [])]
        latency_series = pd.Series(lat_all, dtype=float)
        
        if not latency_series.empty:
            print("\n=== ⏱️ LATENCY ===")
            print(f"Mean: {latency_series.mean():.3f}s | p50: {percentile(latency_series, 0.50):.3f}s | p90: {percentile(latency_series, 0.90):.3f}s")
            
            plt.figure(figsize=(10, 5))
            plt.hist(latency_series, bins=30, edgecolor='black')
            plt.title("Latency Histogram")
            plt.xlabel("Seconds")
            plt.ylabel("Frequency")
            plt.tight_layout()
            plt.savefig(os.path.join(args.out_dir, "latency_hist.png"))
            plt.close()
            print(f"📊 Chart saved: {os.path.join(args.out_dir, 'latency_hist.png')}")

    # ---------- CHAT HISTORY ANALYSIS ----------
    chat_data = data.get("chat_history", [])
    if chat_data:
        ch_df = decode_chat_messages(chat_data)
        if not ch_df.empty:
            print("\n=== 💬 CHAT ===")
            print(f"Total messages analyzed: {len(ch_df)}")
            print(f"Average message length (characters): {ch_df['n_chars'].mean():.1f}")
            
            by_type = ch_df["type"].value_counts()
            plt.figure()
            by_type.plot(kind="pie", autopct="%1.1f%%", startangle=90)
            plt.title("Message Type Share (AI vs. Human)")
            plt.ylabel("")
            plt.tight_layout()
            plt.savefig(os.path.join(args.out_dir, "chat_types_pie.png"))
            plt.close()
            print(f"📊 Chart saved: {os.path.join(args.out_dir, 'chat_types_pie.png')}")

    print(f"\n🎉 Done. All reports and charts are in: {os.path.abspath(args.out_dir)}")

if __name__ == "__main__":
    main()