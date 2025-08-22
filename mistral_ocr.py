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

st.title("📑 Research Paper Analyzer")
st.write("Extracts text, images, and generates a summary from research papers.")

paper_url = st.text_input("Enter Research Paper URL (PDF):", 
                          value="https://arxiv.org/pdf/2310.06825")

if st.button("Analyze Paper"):
    with st.spinner("Running OCR... This may take a moment."):
        ocr_result = run_ocr(paper_url)

    st.success(f"Processed {len(ocr_result.pages)} pages")

    # Show first page preview
    st.subheader("OCR Text Preview (Page 1)")
    st.text_area("Extracted Text:", ocr_result.pages[0].markdown[:2000], height=300)

    # Save & display images
    st.subheader("Extracted Figures")
    for page in ocr_result.pages:
        for img in page.images:
            img_path = save_image(img)
            st.image(str(img_path))

    # Generate summary
    with st.spinner("Generating summary..."):
        summary = summarize_paper(paper_url)

    st.subheader("Plain-English Summary")
    st.write(summary)
