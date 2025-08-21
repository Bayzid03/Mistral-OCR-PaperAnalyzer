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
