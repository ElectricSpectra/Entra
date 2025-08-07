import os
import io
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl
from typing import List
from dotenv import load_dotenv
import google.generativeai as genai
from google.cloud import vision
from google.api_core.client_options import ClientOptions # <--- CHANGE: Required for API Key auth

# --- Environment and API Configuration ---
load_dotenv()

# Configure the Gemini API key from environment variables
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("Gemini API key (GOOGLE_API_KEY) not found in .env file.")
genai.configure(api_key=GEMINI_API_KEY)

# --- Pydantic Models for Request Validation ---
class HackRxRequest(BaseModel):
    image_url: HttpUrl
    questions: List[str]

# --- FastAPI App Initialization ---
app = FastAPI(
    title="HackRx Document Q&A API",
    description="An API to answer questions about a document image using Google Cloud Vision OCR (with API Key) and Gemini LLM.",
    version="2.1.0"
)

# --- Helper Functions ---

def extract_text_from_image(image_content: bytes) -> str:
    """
    Uses the Google Cloud Vision API with an API Key to perform OCR.
    NOTE: This authentication method is not recommended for server-side applications.
    """
    try:
        # <--- CHANGE: Get the Vision-specific API key from environment variables
        vision_api_key = os.getenv("GOOGLE_VISION_API_KEY")
        if not vision_api_key:
            raise ValueError("GOOGLE_VISION_API_KEY environment variable not set in .env file.")

        # <--- CHANGE: Initialize the client using ClientOptions with the API Key
        client_options = ClientOptions(api_key=vision_api_key)
        client = vision.ImageAnnotatorClient(client_options=client_options)

        # Create an image object from the byte content
        image = vision.Image(content=image_content)

        # Perform text detection on the image
        print("Sending image to Google Cloud Vision API for OCR (using API Key)...")
        response = client.text_detection(image=image)
        
        if response.error.message:
            raise Exception(f"Cloud Vision API Error: {response.error.message}")

        if response.text_annotations:
            print("Successfully extracted text using Cloud Vision API.")
            return response.text_annotations[0].description
        else:
            print("No text was found in the image by the Cloud Vision API.")
            return ""

    except Exception as e:
        print(f"An error occurred while calling the Cloud Vision API: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to perform OCR via Google Cloud Vision: {e}")


def ask_gemini(context: str, questions: list) -> list:
    """
    Sends the extracted text (context) and questions to the Gemini 1.5 Flash model.
    Returns a list of answers, one per question.
    """
    model = genai.GenerativeModel('gemini-1.5-flash')
    answers = []
    for i, q in enumerate(questions):
        prompt = (
            "You are an expert policy document analyst.\n"
            "Your task is to answer the following question based *exclusively* on the text provided below.\n"
            "Do not use any external knowledge or make assumptions. If the answer cannot be found in the text, you must state 'The answer is not found in the provided document text.'\n"
            "\n--- DOCUMENT TEXT START ---\n"
            f"{context}\n"
            "--- DOCUMENT TEXT END ---\n"
            f"\nQuestion: {q}\n"
            "Answer:"
        )
        try:
            response = model.generate_content(prompt)
            answers.append(response.text.strip())
        except Exception as e:
            answers.append(f"Error: {e}")
    return answers


# --- API Endpoint ---
@app.post("/api/v1/hackrx/run")
async def process_image_and_answer_questions(payload: HackRxRequest):
    print(f"Received request for image URL: {payload.image_url}")
    try:
        response = requests.get(str(payload.image_url))
        response.raise_for_status()
        image_bytes = response.content
        print("Image downloaded successfully.")
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=400, detail=f"Failed to download image from URL: {e}")

    document_text = extract_text_from_image(image_bytes)

    if not document_text.strip():
        raise HTTPException(status_code=422, detail="No text could be extracted from the provided image.")

    answers = ask_gemini(context=document_text, questions=payload.questions)

    return {"answers": answers}

# --- To run the app ---
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("image:app", host="0.0.0.0", port=port, reload=True)