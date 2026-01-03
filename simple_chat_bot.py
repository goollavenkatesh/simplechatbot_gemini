# Simple chatbot application using LangChain and Google Gemini API
# Features: Streamlit UI for interactive chatbot interaction
# Dependencies: streamlit, langchain, python-dotenv, langchain-google-genai

import streamlit as st
from dotenv import load_dotenv
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

# Load environment variables from .env file
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# Initialize LLM model with Google Gemini
# Using gemini-1.5-flash for faster inference and lower cost
# temperature=0 ensures deterministic/consistent responses
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",  # "gemini-2.5-flash" may not be available yet
    temperature=0,
    max_tokens=None,
    google_api_key=api_key,
)

# Define the conversation prompt template
# system: sets the chatbot's behavior/role
# human: expects a 'question' variable to be injected at runtime
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful chatbot."),
        ("human", "Question: {question}")
    ]
)

# Streamlit UI - Create the main interface
st.title("💬 LangChain Demo with Gemini")

# Input field for user questions
input_text = st.text_input("Enter your question here:")

# Create parser to convert LLM output to string format
parser = StrOutputParser()

# Build the LLM chain: prompt -> model -> output parser
# This creates a pipeline that processes: user input -> formatted prompt -> LLM -> string response
chain = prompt | llm | parser

# Process user input and display response
if input_text:
    with st.spinner("Generating response..."):
        # Invoke the chain with the user's question
        response = chain.invoke({'question': input_text})
        st.markdown("### 🤖 Response:")
        st.write(response)
