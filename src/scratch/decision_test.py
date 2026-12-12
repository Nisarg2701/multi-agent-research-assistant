import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"), http_options={"api_version": "v1beta"})

DOCS = "Project brief PDF, Prompt injection test PDF, RAG reference note PDF"

questions = {
    "needs_documents": {
        "type": "noul",
        "instructions": f"Is this question about the content of these uploaded documents: {DOCS}?",
    },
    "needs_web": {
        "type": "noul",
        "instructions": "Does answering this question need current events, recent publications, or facts not likely in the documents?",
    },
}

tests = [
    "What is 4 + 4?",
    "Who won the most recent Nobel Prize in Physics?",
    "What is the role of the router agent in the project brief?",
    "According to the uploaded paper, what's the method, and has anyone published a follow-up since?",
]
for q in tests:
    result = client.decisions.create(model="gemini-decision-1", input=q, questions=questions)
    print(q)
    for key, ans in result.answers.items():
        print(f"   {key}: P(yes)={ans.noul:.2f} confidence={ans.confidence:.2f}")