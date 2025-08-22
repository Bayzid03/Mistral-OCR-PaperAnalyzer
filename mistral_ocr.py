"""
Streamlit Research Paper Analyzer
---------------------------------
- Input: research paper URL (PDF)
- Output: OCR text, extracted images, plain-English summary
"""

import os
import pathlib
import datauri
import streamlit as st
from dotenv import load_dotenv
from mistralai import Mistral

# ========== Setup ==========
load_dotenv()
api_key = os.getenv("MISTRAL_API_KEY")
if not api_key:
    st.error("MISTRAL_API_KEY not found in your .env file")
    st.stop()

client = Mistral(api_key=api_key)

OUTPUT_DIR = pathlib.Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
IMAGES_DIR = OUTPUT_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)

def save_image(image):
    """Save OCR image to disk and return path."""
    parsed = datauri.parse(image.image_base64)
    out_path = IMAGES_DIR / f"{image.id}.png"
    with open(out_path, "wb") as file:
        file.write(parsed.data)
    return out_path


def run_ocr(paper_url: str, include_images=True):
    """Run OCR on paper URL and return OCR response."""
    ocr_response = client.ocr.process(
        model="mistral-ocr-latest",
        document={"type": "document_url", "document_url": paper_url},
        include_image_base64=include_images,
    )
    return ocr_response


def summarize_paper(paper_url: str):
    """Get plain-English summary of the paper via Mistral chat."""
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Explain this article in simple terms for a non-technical audience. Summarize key methods and findings.",
                },
                {"type": "document_url", "document_url": paper_url},
            ],
        }
    ]
    chat_response = client.chat.complete(
        model="mistral-small-latest", messages=messages
    )
    return chat_response.choices[0].message.content
