import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

faq = pd.read_csv("faq.csv")

questions = faq['question']
answers = faq['answer']

cv = CountVectorizer()
question_vectors = cv.fit_transform(questions)

st.title("FAQ Chatbot")

user_question = st.text_input("Ask a Question")

if st.button("Get Answer"):

    user_vector = cv.transform([user_question])

    similarity = cosine_similarity(user_vector, question_vectors)

    index = similarity.argmax()

    st.success(answers[index])