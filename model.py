from sentence_transformers import SentenceTransformer, util
from utils import preprocess_text
import pandas as pd

# Load transformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load misconceptions dataset
mis_df = pd.read_csv("misconceptions.csv")

def evaluate_answer(correct_answers, student_answer, question):

    # Preprocess student answer
    student_processed = preprocess_text(student_answer)

    # Student embedding
    student_embedding = model.encode(
        student_processed,
        convert_to_tensor=True
    )

    similarities = []

    # Compare with all correct answers
    for answer in correct_answers:

        processed_answer = preprocess_text(answer)

        answer_embedding = model.encode(
            processed_answer,
            convert_to_tensor=True
        )

        similarity = util.cos_sim(
            answer_embedding,
            student_embedding
        ).item()

        similarities.append(similarity)

    # Best correct similarity
    best_similarity = max(similarities)

    # -----------------------------
    # MISCONCEPTION DETECTION
    # -----------------------------

    misconception_detected = False
    correction_message = ""

    filtered_mis = mis_df[
        mis_df["question"] == question
    ]

    for _, row in filtered_mis.iterrows():

        wrong_concept = row["wrong_concept"]

        wrong_embedding = model.encode(
            preprocess_text(wrong_concept),
            convert_to_tensor=True
        )

        wrong_similarity = util.cos_sim(
            wrong_embedding,
            student_embedding
        ).item()

        # If student answer resembles misconception
        if wrong_similarity > 0.65:

            misconception_detected = True
            correction_message = row["correction"]
            break

    # -----------------------------
    # FEEDBACK LOGIC
    # -----------------------------

    if misconception_detected:

        feedback = "Misconception Detected"

    else:

        if best_similarity > 0.75:
            feedback = "Correct Understanding"

        elif best_similarity > 0.50:
            feedback = "Partially Correct Understanding"

        else:
            feedback = "Possible False Understanding Detected"

    return (
        best_similarity,
        feedback,
        misconception_detected,
        correction_message
    )