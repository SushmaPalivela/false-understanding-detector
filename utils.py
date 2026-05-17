import string

# Basic stopwords list
stop_words = {
    "is", "a", "an", "the", "and", "or", "of",
    "to", "in", "on", "for", "with", "that",
    "this", "it", "as", "are", "was"
}

def preprocess_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    # Split into words
    tokens = text.split()

    # Remove stopwords
    filtered_tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    # Join cleaned words
    cleaned_text = " ".join(filtered_tokens)

    return cleaned_text