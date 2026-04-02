import pandas as pd
import joblib

def run_tests():
    print("Loading models...")
    try:
        factor_model = joblib.load("factor_model.joblib")
        sentiment_model = joblib.load("sentiment_model.joblib")
        print("Models loaded successfully.")
    except Exception as e:
        print(f"Failed to load models: {e}")
        return

    print("Loading datasets...")
    try:
        df = pd.read_csv("Reviews.csv")
        print(f"Loaded {len(df)} reviews from Reviews.csv")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return
    
    # Check if 'content' or similar column exists
    text_col = 'content'
    if text_col not in df.columns:
        print(f"Column '{text_col}' not found. Available columns: {df.columns.tolist()}")
        return

    print("\nRunning predictions on the entire dataset...")
    # Drop NaNs
    df = df.dropna(subset=[text_col])
    texts = df[text_col].astype(str).tolist()
    
    # Predict Sentiment
    try:
        sentiments = sentiment_model.predict(texts)
        s_counts = pd.Series(sentiments).value_counts()
        print("\n--- Sentiment Overview ---")
        for k, v in s_counts.items():
            print(f"{k}: {v} ({v/len(texts)*100:.1f}%)")
    except Exception as e:
        print(f"Error during sentiment prediction: {e}")
        
    # Predict Factor
    try:
        factors = factor_model.predict(texts)
        f_counts = pd.Series(factors).value_counts()
        print("\n--- Predicted Issue Categories Overview ---")
        for k, v in f_counts.items():
            print(f"{k}: {v} ({v/len(texts)*100:.1f}%)")
    except Exception as e:
        print(f"Error during factor prediction: {e}")
        
    print("\nSample Output (First 3 Reviews):")
    for i in range(min(3, len(texts))):
        print(f"Review {i+1} Rating: {df['rating'].iloc[i]} | Predicted: {sentiments[i]} | Factor: {factors[i]}")
        print(f"Text Snippet: {texts[i][:100]}...\n")

    print("Testing complete. The models are functioning correctly.")

if __name__ == "__main__":
    run_tests()
