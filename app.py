import streamlit as st
import yfinance as yf

from news import get_news
from rag import create_embeddings, create_faiss_index, search_faiss
from llm import analyze_news


st.set_page_config(
    page_title="StockScope | AI Sentiment Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 15% 0%, rgba(45, 91, 150, 0.18), transparent 32%), #0b1020;
        color: #edf2ff;
    }
    .block-container { max-width: 1250px; padding-top: 2rem; padding-bottom: 2.5rem; }
    .hero {
        padding: 1.4rem 1.6rem;
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 20px;
        background: linear-gradient(120deg, rgba(24, 39, 70, 0.95), rgba(15, 23, 42, 0.82));
        margin-bottom: 1.25rem;
    }
    .hero-kicker { color: #93c5fd; font-size: 0.78rem; font-weight: 700; letter-spacing: 0.16em; text-transform: uppercase; margin-bottom: 0.45rem; }
    .hero h1 { color: #f8fafc; font-size: clamp(1.8rem, 4vw, 2.7rem); line-height: 1.12; margin: 0; }
    .hero p { color: #cbd5e1; margin: 0.7rem 0 0 0; font-size: 1rem; }
    .section-card { background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(148, 163, 184, 0.18); border-radius: 16px; padding: 1rem 1.1rem; margin-bottom: 1rem; }
    .signal-card { border-radius: 16px; padding: 1.15rem 1.25rem; border: 1px solid rgba(148, 163, 184, 0.25); background: rgba(15, 23, 42, 0.78); margin: 0.5rem 0 1rem 0; }
    .signal-label { font-size: 0.75rem; letter-spacing: 0.13em; color: #94a3b8; text-transform: uppercase; font-weight: 700; }
    .signal-value { font-size: 1.8rem; font-weight: 800; margin-top: 0.25rem; }
    .news-item { background: rgba(30, 41, 59, 0.55); border: 1px solid rgba(148, 163, 184, 0.16); border-radius: 12px; padding: 0.85rem 1rem; margin-bottom: 0.65rem; color: #e2e8f0; }
    .small-note { color: #94a3b8; font-size: 0.83rem; }
    div.stButton > button[kind="primary"] { border: 0; border-radius: 10px; font-weight: 700; min-height: 2.8rem; }
    [data-testid="stMetric"] { background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(148, 163, 184, 0.18); padding: 1rem; border-radius: 14px; }
    hr { border-color: rgba(148, 163, 184, 0.18); }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">AI-powered market intelligence</div>
        <h1>StockScope</h1>
        <p>Explore recent price movements and turn financial headlines into a concise, retrieval-augmented AI sentiment overview.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

input_col, button_col = st.columns([4, 1])
with input_col:
    ticker_input = st.text_input(
        "Stock ticker",
        value="AAPL",
        placeholder="Example: AAPL, MSFT, NVDA",
        help="Enter a valid Yahoo Finance ticker symbol.",
    )

ticker_symbol = ticker_input.strip().upper()

with button_col:
    st.write("")
    st.write("")
    analyze_clicked = st.button("Analyze stock", type="primary", use_container_width=True)

st.caption("Workflow: market data → financial news → text embeddings → FAISS retrieval → LLM analysis")

if analyze_clicked:
    if not ticker_symbol:
        st.warning("Enter a stock ticker to begin.")
        st.stop()

    with st.spinner(f"Loading market data for {ticker_symbol}..."):
        try:
            stock = yf.Ticker(ticker_symbol)
            data = stock.history(period="1mo")
        except Exception as exc:
            st.error(f"Could not retrieve stock data. Please try again. Details: {exc}")
            st.stop()

    if data.empty or "Close" not in data.columns:
        st.error(f"No price data was found for **{ticker_symbol}**. Check the ticker symbol and try again.")
        st.stop()

    data = data.dropna(subset=["Close"])
    if data.empty:
        st.error("Price data was returned, but no closing prices were available.")
        st.stop()

    current_price = float(data["Close"].iloc[-1])
    first_price = float(data["Close"].iloc[0])
    price_change = current_price - first_price
    percentage_change = (price_change / first_price) * 100 if first_price else 0.0

    st.markdown("---")
    st.subheader(f"{ticker_symbol} · Market snapshot")

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Latest close", f"${current_price:,.2f}")
    metric2.metric("1-month change", f"{percentage_change:+.2f}%", delta=f"${price_change:+,.2f}")
    metric3.metric("Period high", f"${float(data['Close'].max()):,.2f}")
    metric4.metric("Period low", f"${float(data['Close'].min()):,.2f}")

    chart_col, info_col = st.columns([2.2, 1])
    with chart_col:
        st.markdown("#### Closing price trend")
        st.line_chart(data["Close"], use_container_width=True)
        st.caption("Historical closing prices for the most recent month of available data.")

    with info_col:
        st.markdown("#### About this analysis")
        st.markdown(
            """
            <div class="section-card">
                <p><strong>Market data</strong><br>Yahoo Finance via yfinance</p>
                <p><strong>Retrieval</strong><br>Text embeddings and FAISS similarity search</p>
                <p><strong>Interpretation</strong><br>LLM-generated news sentiment</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Historical price movement is not a forecast.")

    with st.spinner("Finding recent financial news..."):
        try:
            headlines = get_news(ticker_symbol)
        except Exception as exc:
            st.error(f"News retrieval failed. Please try again. Details: {exc}")
            st.stop()

    if not headlines:
        st.warning(f"No news headlines were returned for **{ticker_symbol}**. Price data loaded successfully, but AI sentiment analysis cannot continue.")
        st.stop()

    cleaned_headlines = []
    seen_headlines = set()
    for headline in headlines:
        if not isinstance(headline, str):
            continue
        headline = headline.strip()
        key = headline.casefold()
        if headline and key not in seen_headlines:
            cleaned_headlines.append(headline)
            seen_headlines.add(key)

    if not cleaned_headlines:
        st.warning("News was returned, but no usable headline text was available.")
        st.stop()

    with st.spinner("Building embeddings and retrieving relevant headlines..."):
        try:
            embeddings = create_embeddings(cleaned_headlines)
            index = create_faiss_index(embeddings)
            query = f"{ticker_symbol} financial performance and stock outlook"
            results = search_faiss(query, index, cleaned_headlines, top_k=min(3, len(cleaned_headlines)))
            relevant_headlines = [result[0] for result in results if result and result[0]]
        except Exception as exc:
            st.error(f"The news retrieval pipeline could not complete. Check the embedding and FAISS setup. Details: {exc}")
            st.stop()

    if not relevant_headlines:
        st.warning("No relevant headlines were found by the retrieval step.")
        st.stop()

    with st.spinner("Generating AI sentiment analysis..."):
        try:
            analysis = analyze_news(relevant_headlines)
        except Exception as exc:
            st.error(f"The AI analysis failed. Check your LLM configuration and API key. Details: {exc}")
            st.stop()

    if not isinstance(analysis, str) or not analysis.strip():
        st.error("The AI model returned an empty analysis. Please try again.")
        st.stop()

    sentiment = "Unknown"
    reason = "No reason was provided by the model."
    signal_text = "Neutral"

    for line in analysis.splitlines():
        line = line.strip()
        lower_line = line.lower()
        if lower_line.startswith("sentiment:"):
            sentiment = line.split(":", 1)[1].strip() or sentiment
        elif lower_line.startswith("reason:"):
            reason = line.split(":", 1)[1].strip() or reason
        elif lower_line.startswith("signal:"):
            signal_text = line.split(":", 1)[1].strip() or signal_text

    if signal_text.lower() == "neutral":
        if "signal: bullish" in analysis.lower():
            signal_text = "Bullish"
        elif "signal: bearish" in analysis.lower():
            signal_text = "Bearish"

    if signal_text.lower().startswith("bullish"):
        signal_label, signal_color, signal_icon = "BULLISH", "#22c55e", "↗"
    elif signal_text.lower().startswith("bearish"):
        signal_label, signal_color, signal_icon = "BEARISH", "#f87171", "↘"
    else:
        signal_label, signal_color, signal_icon = "NEUTRAL", "#cbd5e1", "→"

    st.markdown("---")
    st.subheader("AI sentiment insights")

    signal_col, sentiment_col = st.columns([1.15, 2])
    with signal_col:
        st.markdown(
            f"""
            <div class="signal-card" style="border-top: 4px solid {signal_color};">
                <div class="signal-label">News-based signal</div>
                <div class="signal-value" style="color: {signal_color};">{signal_icon} {signal_label}</div>
                <p class="small-note">Generated from retrieved news headlines</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with sentiment_col:
        st.markdown("#### Overall sentiment")
        st.write(sentiment)
        st.markdown("#### AI-generated reasoning")
        st.write(reason)

    news_col, raw_col = st.columns([1.3, 1])
    with news_col:
        st.markdown("#### Retrieved news")
        st.caption(f"{len(relevant_headlines)} relevant headline(s) selected by FAISS.")
        for number, headline in enumerate(relevant_headlines, start=1):
            st.markdown(
                f'<div class="news-item"><strong>{number}.</strong> {headline}</div>',
                unsafe_allow_html=True,
            )

    with raw_col:
        st.markdown("#### Full model response")
        with st.expander("View raw AI output"):
            st.write(analysis)

    st.markdown("---")
    st.caption("Pipeline: financial headlines are embedded, indexed with FAISS, retrieved by semantic similarity, and analyzed by an LLM.")
    st.caption("Disclaimer: This project is for educational and informational purposes only. AI-generated sentiment may be inaccurate and is not financial advice.")

else:
    st.info("Enter a ticker symbol and select **Analyze stock** to run the dashboard.")
    st.markdown(
        """
        **What this dashboard does**
        - Displays recent closing-price data.
        - Retrieves financial news headlines.
        - Uses embeddings and FAISS to find relevant headlines.
        - Sends the retrieved headlines to an LLM for a sentiment summary.
        """
    )
