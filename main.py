import pandas as pd
import numpy as np
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import yfinance as yf

# Download VADER lexicon (needed for sentiment analysis)
nltk.download('vader_lexicon', quiet=True)

# 1. Data Acquisition and Preparation
def fetch_stock_data(ticker, start_date, end_date):
    """Fetches stock data from Yahoo Finance."""
    try:
        data = yf.download(ticker, start=start_date, end=date)
        return data
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None

def create_synthetic_news(dates):
    """Creates synthetic news headlines with associated sentiment scores."""
    news_data = []
    for date in dates:
        # Simulate news headlines and sentiment
        if date.day % 2 == 0:
            headline = "Positive news about the company's growth."
            sentiment_score = 0.6
        else:
            headline = "Concerns raised about potential market slowdown."
            sentiment_score = -0.4
        news_data.append({'Date': date, 'Headline': headline, 'Sentiment': sentiment_score})
    return pd.DataFrame(news_data)

# 2. Sentiment Analysis
def analyze_sentiment(news_df):
    """Analyzes sentiment of news headlines using VADER."""
    sid = SentimentIntensityAnalyzer()
    sentiment_scores = []
    for headline in news_df['Headline']:
        scores = sid.polarity_scores(headline)
        sentiment_scores.append(scores['compound'])
    news_df['Sentiment'] = sentiment_scores
    return news_df

# 3. Data Preprocessing
def preprocess_data(stock_data, news_data):
    """Merges stock and news data, scales features."""
    # Ensure 'Date' column in news_data is datetime
    news_data['Date'] = pd.to_datetime(news_data['Date'])
    stock_data['Date'] = stock_data.index
    stock_data = stock_data.reset_index(drop=True)
    stock_data['Date'] = pd.to_datetime(stock_data['Date'])

    # Merge dataframes on 'Date'
    merged_data = pd.merge(stock_data, news_data, on='Date', how='left')
    merged_data['Sentiment'] = merged_data['Sentiment'].fillna(0) # Fill NaN sentiment with 0

    # Select relevant features
    data = merged_data[['Close', 'Sentiment']]

    # Scale the data
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)
    return scaled_data, scaler

# 4. LSTM Model Building
def create_lstm_model(input_shape):
    """Creates an LSTM model."""
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

# 5. Model Training and Evaluation
def train_and_evaluate_model(scaled_data, look_back=60, test_size=0.2):
    """Trains and evaluates the LSTM model."""
    # Prepare data for LSTM
    X, y = [], []
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i-look_back:i])
        y.append(scaled_data[i, 0])  # Predict 'Close' price

    X, y = np.array(X), np.array(y)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, shuffle=False)

    # Build the LSTM model
    model = create_lstm_model(input_shape=(X_train.shape[1], X_train.shape[2]))

    # Train the model
    model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

    # Evaluate the model
    loss = model.evaluate(X_test, y_test, verbose=0)
    print(f"Mean Squared Error on Test Set: {loss}")

    return model, X_test, y_test

# 6. Main Execution
if __name__ == "__main__":
    # Define parameters
    ticker = "AAPL"
    start_date = "2023-01-01"
    end_date = "2023-03-31"

    # Fetch stock data
    stock_data = fetch_stock_data(ticker, start_date, end_date)

    if stock_data is not None:
        # Create synthetic news data
        dates = pd.date_range(start=start_date, end=end_date)
        news_data = create_synthetic_news(dates)

        # Analyze sentiment
        #news_data = analyze_sentiment(news_data) #Using synthetic sentiment, so skipping this step

        # Preprocess data
        scaled_data, scaler = preprocess_data(stock_data, news_data)

        # Train and evaluate the model
        model, X_test, y_test = train_and_evaluate_model(scaled_data)

        # Make predictions (example)
        # predictions = model.predict(X_test)
        # print("Predictions shape:", predictions.shape)
    else:
        print("Failed to retrieve stock data. Exiting.")