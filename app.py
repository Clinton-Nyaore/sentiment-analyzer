from transformers import pipeline
import gradio as gr

# Load the sentiment analysis model
sentiment_model = pipeline(
    task="sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

# Function to analyze sentiment
def analyze_sentiment(text):
    if not text.strip():
        return "Input text is empty."
    result = sentiment_model(text)[0]
    label = result['label']
    score = result['score']
    result = f"This is a {str(label).lower()} sentiment with a confidence of {score:.4f}."
    return result

# Create Gradio interface
interface = gr.Interface(
    fn=analyze_sentiment,
    inputs=gr.Textbox(lines=5, placeholder="Type a sentence here..."),
    outputs="text",
    title="Sentiment Analyzer",
    description="Enter text below to analyze its sentiment (positive or negative)"
)

# Launch the app
if __name__ == "__main__":
    interface.launch()