import os

os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["HTTP_PROXY"] = ""
os.environ["HTTPS_PROXY"] = ""
os.environ["http_proxy"] = ""
os.environ["https_proxy"] = ""
os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

DATA_DIR = "./data"
INDEX_DIR = "./index"
QUESTIONS_CSV = f"{DATA_DIR}/Questions.csv"
ANSWERS_CSV = f"{DATA_DIR}/Answers.csv"
TAGS_CSV = f"{DATA_DIR}/Tags.csv"

OLLAMA_URL = "http://127.0.0.1:11434"
LLM_MODEL = "mistral"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_BATCH_SIZE = 256

TOP_K = 3
MIN_ANSWER_SCORE = 1
MAX_ROWS = None