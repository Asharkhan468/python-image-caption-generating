from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()

# EXACTLY like HF docs
pipe = pipeline(
    "image-to-text",
    model="Salesforce/blip-image-captioning-base"
)

class ImageRequest(BaseModel):
    image_url: str

@app.post("/image-to-text")
def image_to_text(data: ImageRequest):
    result = pipe(data.image_url)
    return {
        "caption": result[0]["generated_text"]
    }
