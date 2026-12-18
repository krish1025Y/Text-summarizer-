from pathlib import Path

from fastapi import FastAPI, Request
from pydantic import BaseModel
import re
from transformers import T5ForConditionalGeneration, T5TokenizerFast
import torch
from fastapi.templating import Jinja2Templates
from fastapi.responses import FileResponse, HTMLResponse
#initilize the app

BASE_DIR = Path(__file__).resolve().parent
app = FastAPI(title="Text Summarization API", description="An API for text summarization using T5 model", version="1.0.0")
model = T5ForConditionalGeneration.from_pretrained(BASE_DIR / "saved_summary_model")
# The saved config stores extra_special_tokens as a list; this version expects a mapping.
tokenizer = T5TokenizerFast.from_pretrained(
    BASE_DIR / "saved_summary_model",
    extra_special_tokens={},
)
#device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
#template
templates = Jinja2Templates(directory=str(BASE_DIR))

#input
class DialogueInput(BaseModel):
    dialogue: str


def clean_data(text):
    text=re.sub(r"\r\n", " ", text)
    text=re.sub(r"\s+", " ", text)
    text=re.sub(r"<.*?>", " ", text)
    text=text.strip().lower()
    return text

def summarize_dialogue(dialogue:str)-> str:
    dialogue=clean_data(dialogue)
    #tokenize
    inputs=tokenizer(dialogue,padding="max_length",max_length=512,truncation=True,return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    #token ids after generation
    targets=model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=150,
        num_beams=4,
        early_stopping=True
    )
    #token to english(decode)
    summary=tokenizer.decode(targets[0],skip_special_tokens=True)
    return summary
#Api endpoint
@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return summary

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.get("/style.css")
async def read_stylesheet():
    return FileResponse(BASE_DIR / "style.css", media_type="text/css")