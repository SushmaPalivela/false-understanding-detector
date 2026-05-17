import streamlit as st
import pandas as pd
import os

from model import evaluate_answer
from feedback import generate_feedback

# ---------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------

st.set_page_config(
    page_title="False Understanding Detector",
    page_icon="🧠",
    layout="centered"
)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.title("🧠 AI System for Detecting False Understanding")

st.markdown("""
This system analyzes whether a student's explanation
shows proper conceptual understanding using NLP and AI.
""")

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

df = pd.read_csv("dataset.csv")

# ---------------------------------------------------
# QUESTION SELECTION
# ---------------------------------------------------

questions = df["question"].unique()

question = st.selectbox(
    "📘 Select Question",
    questions
)

# ---------------------------------------------------
# GET ACCEPTED ANSWERS
# ---------------------------------------------------

correct_answers = df[
    df["question"] == question
]["correct_answer"].tolist()

# ---------------------------------------------------
# STUDENT ANSWER INPUT
# ---------------------------------------------------

student_answer = st.text_area(
    "✍ Enter Student Answer",
    height=150
)

# ---------------------------------------------------
# ANALYZE BUTTON
# ---------------------------------------------------

if st.button("🔍 Analyze Understanding"):

    # Empty input validation
    if student_answer.strip() == "":

        st.warning("Please enter a student answer.")

    else:

        # ---------------------------------------------------
        # AI EVALUATION
        # ---------------------------------------------------

        similarity, feedback, misconception_detected, correction_message = evaluate_answer(
            correct_answers,
            student_answer,
            question
        )

        # ---------------------------------------------------
        # PERSONALIZED FEEDBACK
        # ---------------------------------------------------

        personalized_feedback = generate_feedback(
            correct_answers,
            student_answer,
            similarity
        )

        # ---------------------------------------------------
        # SAVE HISTORY
        # ---------------------------------------------------

        topic = df[
            df["question"] == question
        ]["topic"].values[0]

        history_data = pd.DataFrame({
            "question": [question],
            "topic": [topic],
            "similarity": [round(similarity, 2)],
            "feedback": [feedback]
        })

        # Create file if not exists
        if not os.path.exists("history.csv"):

            history_data.to_csv(
                "history.csv",
                index=False
            )

        else:

            history_data.to_csv(
                "history.csv",
                mode="a",
                header=False,
                index=False
            )

        # ---------------------------------------------------
        # SIMILARITY SCORE
        # ---------------------------------------------------

        st.subheader("📊 Similarity Score")

        percentage = similarity * 100

        st.progress(min(int(percentage), 100))

        st.write(f"Confidence Score: {percentage:.2f}%")

        # ---------------------------------------------------
        # EVALUATION RESULT
        # ---------------------------------------------------

        st.subheader("🧠 Evaluation Result")

        if misconception_detected:

            st.error(feedback)

            st.subheader("⚠ Conceptual Correction")

            st.warning(correction_message)

        else:

            if similarity > 0.75:
                st.success(feedback)

            elif similarity > 0.50:
                st.warning(feedback)

            else:
                st.error(feedback)

        # ---------------------------------------------------
        # PERSONALIZED FEEDBACK DISPLAY
        # ---------------------------------------------------

        st.subheader("📝 Personalized Feedback")

        st.info(personalized_feedback)

        # ---------------------------------------------------
        # ACCEPTED ANSWERS
        # ---------------------------------------------------

        st.subheader("✅ Accepted Conceptual Answers")

        for ans in correct_answers:
            st.info(ans)

# ---------------------------------------------------
# ANALYTICS DASHBOARD
# ---------------------------------------------------

st.divider()

st.header("📈 Student Performance Analytics")

# Load history
if os.path.exists("history.csv"):

    history_df = pd.read_csv("history.csv")

    if not history_df.empty:

        # ---------------------------------------------------
        # AVERAGE SCORE
        # ---------------------------------------------------

        avg_score = history_df["similarity"].mean() * 100

        st.subheader("📊 Average Understanding Score")

        st.metric(
            label="Average Score",
            value=f"{avg_score:.2f}%"
        )

        # ---------------------------------------------------
        # TOPIC-WISE PERFORMANCE
        # ---------------------------------------------------

        st.subheader("📚 Topic-wise Performance")

        topic_scores = history_df.groupby(
            "topic"
        )["similarity"].mean()

        st.bar_chart(topic_scores)

        # ---------------------------------------------------
        # FEEDBACK DISTRIBUTION
        # ---------------------------------------------------

        st.subheader("🧠 Evaluation Distribution")

        feedback_counts = history_df[
            "feedback"
        ].value_counts()

        st.bar_chart(feedback_counts)

        # ---------------------------------------------------
        # RECENT EVALUATIONS
        # ---------------------------------------------------

        st.subheader("📝 Recent Evaluations")

        st.dataframe(
            history_df.tail(10),
            use_container_width=True
        )