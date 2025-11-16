import re
import time

import gradio as gr
from textblob import TextBlob


def hybrid_sentiment_analysis(feedback, rating):
    """
    Advanced hybrid sentiment analysis combining multiple signals
    for maximum accuracy in detecting negative customer feedback
    """
    if not feedback.strip():
        return False, "No feedback provided", 0.0, {}

    # Initialize scoring system
    signals = {}

    # 1. RATING-BASED SIGNAL (Strongest indicator)
    rating_negative = rating <= 2
    rating_score = 2.0 if rating <= 1 else 1.5 if rating <= 2 else 0
    signals[
        'rating'] = f"Rating {rating}/5: {'Strong negative' if rating <= 1 else 'Negative' if rating <= 2 else 'Neutral+'}"

    # 2. NEGATIVE KEYWORDS DETECTION
    strong_negative_keywords = [
        'terrible', 'awful', 'horrible', 'hate', 'worst', 'disgusting',
        'pathetic', 'useless', 'garbage', 'trash', 'nightmare'
    ]

    moderate_negative_keywords = [
        'unpleasant', 'disappointing', 'frustrated', 'angry', 'annoyed',
        'upset', 'dissatisfied', 'unhappy', 'poor', 'bad'
    ]

    text_lower = feedback.lower()
    strong_keywords_found = [word for word in strong_negative_keywords if word in text_lower]
    moderate_keywords_found = [word for word in moderate_negative_keywords if word in text_lower]

    keyword_score = len(strong_keywords_found) * 1.5 + len(moderate_keywords_found) * 1.0
    signals['keywords'] = f"Found: {strong_keywords_found + moderate_keywords_found}" if (
            strong_keywords_found or moderate_keywords_found) else "No negative keywords"

    # 3. NEGATIVE PHRASES DETECTION (Handles negations better)
    negative_phrases = [
        "wasn't pleasant", "wasn't good", "wasn't great", "wasn't nice",
        "not pleasant", "not good", "not great", "not nice", "not satisfied",
        "didn't like", "don't like", "didn't enjoy", "don't enjoy",
        "not happy", "not impressed", "not recommend", "won't recommend",
        "waste of", "money wasted", "time wasted", "never again",
        "not worth", "poorly done", "badly handled"
    ]

    phrases_found = [phrase for phrase in negative_phrases if phrase in text_lower]
    phrase_score = len(phrases_found) * 1.5
    signals['phrases'] = f"Found: {phrases_found}" if phrases_found else "No negative phrases detected"

    # 4. ML SENTIMENT ANALYSIS (Supporting evidence)
    try:
        blob = TextBlob(feedback)
        polarity = blob.sentiment.polarity
        ml_negative = polarity < 0.1  # More sensitive threshold
        ml_score = 1.0 if polarity < -0.3 else 0.5 if polarity < 0.1 else 0
        signals[
            'ml_sentiment'] = f"TextBlob polarity: {polarity:.3f} ({'Negative' if ml_negative else 'Positive/Neutral'})"
    except:
        polarity = 0.0
        ml_score = 0
        signals['ml_sentiment'] = "ML analysis failed"

    # 5. CONTEXT CLUES (Advanced pattern matching)
    context_patterns = [
        r"could\s+(not|n't)\s+be\s+worse",
        r"never\s+been\s+(so|more)\s+\w*",
        r"completely\s+(disappointed|unsatisfied)",
        r"total\s+(disaster|failure)",
        r"worst\s+\w+\s+(ever|experience)"
    ]

    context_matches = []
    for pattern in context_patterns:
        if re.search(pattern, text_lower):
            context_matches.append(pattern)

    context_score = len(context_matches) * 1.0
    signals['context'] = f"Pattern matches: {len(context_matches)}" if context_matches else "No concerning patterns"

    # 6. CALCULATE FINAL SCORE
    total_negative_score = rating_score + keyword_score + phrase_score + ml_score + context_score

    # Dynamic threshold based on rating
    if rating <= 1:
        threshold = 1.0  # Very low threshold for 1-star ratings
    elif rating <= 2:
        threshold = 1.5  # Low threshold for 2-star ratings
    elif rating <= 3:
        threshold = 2.5  # Higher threshold for 3-star ratings
    else:
        threshold = 3.0  # High threshold for 4-5 star ratings

    is_negative = total_negative_score >= threshold
    confidence = min(total_negative_score / 4.0, 1.0) if is_negative else max(0.1, 1.0 - (total_negative_score / 4.0))

    sentiment_label = "Negative" if is_negative else "Positive" if total_negative_score < 0.5 else "Neutral"

    return is_negative, sentiment_label, confidence, signals


def handle_feedback_submission(rating, feedback):
    """
    Process customer feedback using hybrid sentiment analysis
    """
    is_negative, sentiment_label, confidence, analysis_signals = hybrid_sentiment_analysis(feedback, rating)

    # Create detailed analysis breakdown
    analysis_breakdown = "### 🔍 AI Analysis Breakdown:\n"
    for signal_type, signal_info in analysis_signals.items():
        analysis_breakdown += f"- **{signal_type.title()}**: {signal_info}\n"

    analysis_text = f"**Final Decision:** {sentiment_label} sentiment (Confidence: {confidence:.2f})\n\n{analysis_breakdown}"

    if is_negative:
        return (
            gr.update(visible=True),  # Show support section
            f"## 🚨 We Want to Help!\n\nOur AI detected concerns in your feedback.\n\n{analysis_text}",
            gr.update(visible=True)  # Show analysis
        )
    else:
        return (
            gr.update(visible=False),  # Hide support section
            f"## ✅ Thank You!\n\nWe appreciate your feedback!\n\n{analysis_text}",
            gr.update(visible=True)  # Show analysis
        )


def live_sentiment_preview(feedback, rating):
    """
    Provide real-time sentiment analysis preview
    """
    if not feedback.strip():
        return "Enter feedback to see AI analysis..."

    is_negative, sentiment_label, confidence, signals = hybrid_sentiment_analysis(feedback, rating)

    # Create compact preview
    preview = f"🤖 **{sentiment_label}** (Confidence: {confidence:.2f})\n"
    preview += f"📊 Signals detected: {len([s for s in signals.values() if 'Found:' in s or 'Negative' in s])}/5"

    return preview


def handle_support_submission(name, email, issue, original_feedback, rating):
    """
    Handle support form submission with context
    """
    if not all([name.strip(), email.strip(), issue.strip()]):
        return "⚠️ Please fill in all fields before submitting."

    # Simulate sending to support system
    ticket_id = f"SUP-{int(time.time())}"

    confirmation = f"""
    ✅ **Support Ticket Created Successfully!**

    **Ticket ID:** {ticket_id}
    **Priority:** High (AI-detected negative sentiment)
    **Expected Response:** Within 2 hours

    **Context Provided to Support Team:**
    - Original Rating: {rating}/5
    - Original Feedback: "{original_feedback}"
    - Specific Issue: "{issue}"

    Our priority support team has been notified and will contact you at {email} shortly.
    """

    return confirmation


# Create the main Gradio application
with gr.Blocks(
        title="AI-Powered Customer Feedback System",
        theme=gr.themes.Soft(),
        css="""
    .support-section {
        background: linear-gradient(135deg, #ff6b6b, #ffa500);
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
    }
    .analysis-section {
        background: #f8f9fa;
        border-left: 4px solid #007bff;
        padding: 15px;
        margin: 10px 0;
    }
    """
) as demo:
    # Header
    gr.Markdown("# 🤖 AI-Powered Customer Feedback System")
    gr.Markdown("### Advanced hybrid AI analyzes your feedback using multiple signals for accurate sentiment detection")

    # Input Section
    with gr.Row():
        with gr.Column(scale=1):
            rating_slider = gr.Slider(
                minimum=0,
                maximum=5,
                step=1,
                value=3,
                label="📊 Your Rating (0-5)",
                info="How would you rate your overall experience?"
            )

        with gr.Column(scale=2):
            feedback_textbox = gr.Textbox(
                label="💬 Tell us about your experience",
                placeholder="Please share detailed feedback about your experience...",
                lines=4,
                info="Our AI will analyze sentiment, context, and tone"
            )

    # Action Buttons
    with gr.Row():
        submit_button = gr.Button("🚀 Submit Feedback", variant="primary", size="lg")
        preview_button = gr.Button("👀 Preview AI Analysis", variant="secondary")

    # Live Preview Section
    with gr.Row():
        sentiment_preview = gr.Textbox(
            label="🔮 Live Sentiment Analysis",
            value="Enter feedback to see AI analysis...",
            interactive=False,
            lines=3
        )

    # Results Section
    feedback_analysis = gr.Markdown(visible=False, elem_classes=["analysis-section"])

    # Support Section (Hidden by default)
    with gr.Group(visible=False, elem_classes=["support-section"]) as support_section:
        gr.Markdown("## 🛠️ Priority Customer Support")
        gr.Markdown("**Our AI detected concerns in your feedback. Let's make this right!**")

        with gr.Row():
            gr.Markdown("📧 **Priority Email:** priority@company.com")
            gr.Markdown("📞 **Direct Line:** 1-800-URGENT")
            gr.Markdown("💬 **Live Chat:** Available 24/7")

        gr.Markdown("### 🎯 Quick Resolution Form")
        gr.Markdown("*This form is automatically prioritized due to AI-detected negative sentiment*")

        with gr.Row():
            support_name = gr.Textbox(label="Your Name", placeholder="Full name")
            support_email = gr.Textbox(label="Email Address", placeholder="your@email.com")

        support_issue = gr.Textbox(
            label="What specifically went wrong?",
            placeholder="Please describe the specific issue you encountered...",
            lines=3
        )

        contact_submit = gr.Button("📨 Send to Priority Support", variant="primary")
        support_confirmation = gr.Markdown(visible=False)

    # Event Handlers

    # Main feedback submission
    submit_button.click(
        fn=handle_feedback_submission,
        inputs=[rating_slider, feedback_textbox],
        outputs=[support_section, feedback_analysis, feedback_analysis]
    )

    # Live sentiment preview
    preview_button.click(
        fn=live_sentiment_preview,
        inputs=[feedback_textbox, rating_slider],
        outputs=sentiment_preview
    )

    # Auto-update preview as user types (optional - can be removed if too intensive)
    feedback_textbox.change(
        fn=live_sentiment_preview,
        inputs=[feedback_textbox, rating_slider],
        outputs=sentiment_preview
    )

    # Support form submission
    contact_submit.click(
        fn=handle_support_submission,
        inputs=[support_name, support_email, support_issue, feedback_textbox, rating_slider],
        outputs=support_confirmation
    ).then(
        lambda: gr.update(visible=True),
        outputs=support_confirmation
    )

    # Examples for testing
    gr.Markdown("## 🧪 Test Examples")
    gr.Examples(
        examples=[
            [1, "This wasn't very pleasant at all"],
            [2, "Service was terrible and staff was rude"],
            [1, "Completely disappointed with the quality"],
            [4, "Great experience overall, loved it!"],
            [3, "It was okay, nothing special but not bad"],
            [1, "Worst experience ever, never coming back"]
        ],
        inputs=[rating_slider, feedback_textbox],
        label="Try these examples to test the AI"
    )

# Launch the application
if __name__ == "__main__":
    demo.launch(
        share=True,
        debug=True,
        server_name="0.0.0.0",
        show_error=True
    )
