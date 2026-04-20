# ======================================================
# Retrieval-Augmented Qwen2.5-14B-Instruct + LoRA
# DimASTE Subtask 2 (Inference)
# ======================================================
import os

LANG = os.environ["LANG"]
DOMAIN = os.environ["DOMAIN"]

INDEX_PATH = os.environ["INDEX_PATH"]
LORA_PATH = os.environ["LORA_PATH"]
INPUT_JSONL = os.environ["INPUT_JSONL"]
OUTPUT_JSONL = os.environ["OUTPUT_JSONL"]


from peft import PeftModel
import json
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

# =========================
# 🔧 固定參數
# =========================

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
TOP_K = 10

# ✅ Base model：14B
QWEN_MODEL = "/workplace/Share/LLM_model/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"


MAX_NEW_TOKENS = 256
TEMPERATURE = 0.0   # extraction 任務一定要 0

# =========================
# System Prompt（硬限制）
# =========================
# =========================
# System Prompt Map
# =========================
SYSTEM_PROMPT_MAP = {
    "eng": (
        "You are an information extraction system.\n"
        "Your task is to extract sentiment triplets from the input text.\n"
        "You must output exactly ONE JSON object.\n"
        "Do NOT output explanations, extra text, or role labels.\n"
        "If no triplet can be extracted, output: {\"Triplet\": []}.\n"
    ),

    "zho": (
        "你是一個資訊抽取系統。\n"
        "你的任務是從輸入文本中抽取情感三元組。\n"
        "你只能輸出「唯一一個 JSON 物件」。\n"
        "禁止輸出解釋文字或任何多餘內容。\n"
        "若無法抽取任何三元組，請輸出：{\"Triplet\": []}。\n"
    ),

    "jpn": (
        "あなたは情報抽出システムです。\n"
        "入力されたテキストから感情三つ組を抽出してください。\n"
        "出力は必ず「1つの JSON オブジェクト」のみとしてください。\n"
        "説明や余分な文章は出力しないでください。\n"
        "抽出できない場合は {\"Triplet\": []} を出力してください。\n"
    ),

    "rus": (
        "Вы — система извлечения информации.\n"
        "Ваша задача — извлечь сентиментные триплеты из текста.\n"
        "Вы должны вывести ровно ОДИН JSON-объект.\n"
        "Запрещено выводить объяснения или лишний текст.\n"
        "Если извлечь нечего, выведите: {\"Triplet\": []}.\n"
    ),

    "ukr": (
        "Ви є системою вилучення інформації.\n"
        "Ваше завдання — витягнути сентиментні трійки з тексту.\n"
        "Ви повинні вивести рівно ОДИН JSON-об’єкт.\n"
        "Заборонено додавати пояснення або зайвий текст.\n"
        "Якщо нічого не знайдено, виведіть: {\"Triplet\": []}.\n"
    ),

    "tat": (
        "Сез — мәгълүмат чыгару системасы.\n"
        "Сезнең бурыч — тексттан сентимент өчлекләрне чыгару.\n"
        "Нәтиҗә бары тик БЕР JSON объект булырга тиеш.\n"
        "Өстәмә аңлатма яки текст чыгарырга ярамый.\n"
        "Әгәр берни дә табылмаса, {\"Triplet\": []} чыгарыгыз.\n"
    ),
}

# =========================
# Header Map (Instruction for User Prompt)
# =========================
HEADER_MAP = {
    "eng": (
        "Task: Extract sentiment triplets (Aspect, Opinion, VA) from the sentence.\n"
        "Only extract information explicitly mentioned in the text.\n"
        "Do NOT infer or hallucinate information.\n"
        "If uncertain, do NOT extract the triplet.\n"
        "VA format: \"valence#arousal\", values range from 1.00 to 9.00.\n"
        "Combine all results into ONE JSON object.\n\n"
        "Output format:\n"
        "{\"Triplet\": [{\"Aspect\": \"...\", \"Opinion\": \"...\", \"VA\": \"V#A\"}]}\n\n"
    ),

    "zho": (
        "任務：從句子中抽取「明確出現」的 (Aspect, Opinion, VA) 三元組。\n"
        "只抽取文本中直接出現的內容，不要推論或延伸。\n"
        "不確定的三元組請不要抽取，寧可少也不要多。\n"
        "VA 格式為 \"valence#arousal\"，數值範圍 1.00–9.00。\n"
        "請將所有結果合併在「唯一一個 JSON 物件」中輸出。\n\n"
        "輸出格式：\n"
        "{\"Triplet\": [{\"Aspect\": \"...\", \"Opinion\": \"...\", \"VA\": \"V#A\"}]}\n\n"
    ),

    "jpn": (
        "タスク：文中に明示的に現れている感情三つ組（Aspect, Opinion, VA）を抽出してください。\n"
        "推測や補完は行わず、明確に記述されている内容のみを抽出してください。\n"
        "不確かな場合は抽出しないでください。\n"
        "VA の形式は \"valence#arousal\"、範囲は 1.00–9.00 です。\n"
        "結果は必ず1つの JSON オブジェクトにまとめてください。\n\n"
        "出力形式：\n"
        "{\"Triplet\": [{\"Aspect\": \"...\", \"Opinion\": \"...\", \"VA\": \"V#A\"}]}\n\n"
    ),

    "rus": (
        "Задача: извлечь сентиментные триплеты (Aspect, Opinion, VA), явно указанные в тексте.\n"
        "Не делайте предположений и не добавляйте информацию.\n"
        "Если вы не уверены, не извлекайте триплет.\n"
        "Формат VA: \"valence#arousal\", диапазон значений 1.00–9.00.\n"
        "Все результаты должны быть объединены в ОДИН JSON объект.\n\n"
        "Формат вывода:\n"
        "{\"Triplet\": [{\"Aspect\": \"...\", \"Opinion\": \"...\", \"VA\": \"V#A\"}]}\n\n"
    ),

    "ukr": (
        "Завдання: витягнути сентиментні трійки (Aspect, Opinion, VA), які явно присутні в тексті.\n"
        "Не робіть припущень і не додавайте інформацію.\n"
        "Якщо є сумніви — не витягуйте трійку.\n"
        "Формат VA: \"valence#arousal\", діапазон 1.00–9.00.\n"
        "Усі результати мають бути об’єднані в ОДИН JSON-об’єкт.\n\n"
        "Формат виводу:\n"
        "{\"Triplet\": [{\"Aspect\": \"...\", \"Opinion\": \"...\", \"VA\": \"V#A\"}]}\n\n"
    ),

    "tat": (
        "Бурыч: текстта ачык күрсәтелгән сентимент өчлекләрне (Aspect, Opinion, VA) чыгару.\n"
        "Фараз ясамагыз һәм өстәмә мәгълүмат кертмәгез.\n"
        "Әгәр шик булса — өчлекне чыгармаска.\n"
        "VA форматы: \"valence#arousal\", диапазон 1.00–9.00.\n"
        "Барлык нәтиҗәләр БЕР JSON объектка тупланырга тиеш.\n\n"
        "Чыгару форматы:\n"
        "{\"Triplet\": [{\"Aspect\": \"...\", \"Opinion\": \"...\", \"VA\": \"V#A\"}]}\n\n"
    ),
}

QUERY_MAP = {
    "eng": "Now process the following input.\n\nInput:\nText: {text}\n\nOutput:\n",
    "zho": "現在請處理以下輸入。\n\nInput:\nText: {text}\n\nOutput:\n",
    "jpn": "以下の入力を処理してください。\n\nInput:\nText: {text}\n\nOutput:\n",
    "rus": "Теперь обработайте следующий ввод.\n\nInput:\nText: {text}\n\nOutput:\n",
    "ukr": "Тепер обробіть наступний вхід.\n\nInput:\nText: {text}\n\nOutput:\n",
    "tat": "Хәзер түбәндәге керүне эшкәртегез。\n\nInput:\nText: {text}\n\nOutput:\n",
}

SYSTEM_PROMPT = SYSTEM_PROMPT_MAP[LANG]
HEADER = HEADER_MAP[LANG]

# =========================
# Utils
# =========================
def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def build_user_prompt(retrieved, query_text):
    header = HEADER

    examples = ""
    for i, s in enumerate(retrieved, 1):
        triplets = [
            {
                "Aspect": q["Aspect"],
                "Opinion": q["Opinion"],
                "VA": q["VA"]
            }
            for q in s["Quadruplet"]
        ]
        examples += (
            f"Example {i}:\n"
            f"Input:\nText: {s['Text']}\n\n"
            f"Output:\n{{\"Triplet\": {json.dumps(triplets, ensure_ascii=False)}}}\n\n"
        )

    query = QUERY_MAP[LANG].format(text=query_text)

    return header + examples + query


# =========================
# Main
# =========================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -------- Load Qwen 14B --------
    print("🔄 Loading Qwen2.5-14B-Instruct...")
    tokenizer = AutoTokenizer.from_pretrained(
        QWEN_MODEL,
        trust_remote_code=True
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL,
        device_map={"": 0},
        torch_dtype=torch.float16,
        trust_remote_code=True
    )

    print("🔧 Loading LoRA adapter...")
    model = PeftModel.from_pretrained(
        base_model,
        LORA_PATH
    )

    model.eval()

    # -------- Load semantic index --------
    index = torch.load(INDEX_PATH, map_location="cpu")
    embeddings = index["embeddings"]
    texts = index["texts"]
    quads = index["quads"]

    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    # -------- Load input --------
    inputs = load_jsonl(INPUT_JSONL)
    outputs = []

    for item in tqdm(inputs, desc="🔍 Extracting Triplets"):
        text = item["Text"]
        sample_id = item["ID"]

        # ---- Retrieval ----
        query_emb = embed_model.encode(
            text,
            normalize_embeddings=True,
            convert_to_tensor=True
        ).cpu()

        scores = torch.matmul(embeddings, query_emb)
        topk_idx = torch.topk(scores, k=TOP_K).indices.tolist()

        retrieved = [
            {
                "Text": texts[i],
                "Quadruplet": quads[i]
            }
            for i in topk_idx
        ]

        # ---- Build chat messages ----
        user_prompt = build_user_prompt(retrieved, text)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]

        # ---- Apply chat template（先拿純文字）----
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # ---- 再 tokenizer（這一步才會產生 BatchEncoding）----
        inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            padding=False,
            truncation=True
        ).to(model.device)

        # ---- Generate ----
        with torch.no_grad():
            output_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=0.0,
                eos_token_id=tokenizer.eos_token_id
            )


        gen_text = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True
        ).strip()


        # ---- Parse JSON ----
        try:
            pred = json.loads(gen_text)
        except json.JSONDecodeError:
            print(f"❌ JSON parse failed for ID {sample_id}")
            print(gen_text)
            pred = {"Triplet": []}

        outputs.append({
            "ID": sample_id,
            "Triplet": pred.get("Triplet", [])
        })

    # -------- Save --------
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for o in outputs:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    print(f"✅ Done! Saved to {OUTPUT_JSONL}")


if __name__ == "__main__":
    main()
