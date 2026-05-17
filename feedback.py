from utils import preprocess_text

def generate_feedback(correct_answers, student_answer, similarity):

    # Combine all accepted answers
    combined_answers = " ".join(correct_answers)

    # Preprocess text
    correct_processed = preprocess_text(combined_answers)
    student_processed = preprocess_text(student_answer)

    # Convert into word sets
    correct_words = set(correct_processed.split())
    student_words = set(student_processed.split())

    # Missing important words
    missing_words = correct_words - student_words

    # Common words
    matched_words = correct_words.intersection(student_words)

    # ----------------------------------------
    # FEEDBACK LOGIC
    # ----------------------------------------

    if similarity > 0.80:

        feedback = (
            "Excellent understanding. "
            "Your explanation matches the core concept well."
        )

    elif similarity > 0.60:

        feedback = (
            "Good understanding, but some important concepts are missing."
        )

    else:

        feedback = (
            "The answer shows weak conceptual understanding."
        )

    # Add missing concepts
    if len(missing_words) > 0:

        important_missing = list(missing_words)[:5]

        feedback += (
            "\n\nMissing concepts: "
            + ", ".join(important_missing)
        )

    # Add strengths
    if len(matched_words) > 0:

        important_matched = list(matched_words)[:5]

        feedback += (
            "\n\nCorrect concepts identified: "
            + ", ".join(important_matched)
        )

    return feedback