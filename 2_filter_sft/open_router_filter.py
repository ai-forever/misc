#%%
import json
import os
import time
import asyncio
import aiohttp
from pathlib import Path
from typing import Optional, List
from dataclasses import dataclass, field

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL_NAME = "google/gemini-3-pro-preview"
# MODEL_NAME = "google/gemini-2.5-flash"


MAX_CONCURRENT_REQUESTS = 6
REQUESTS_PER_MINUTE = 60
RETRY_ATTEMPTS = 3
RETRY_DELAY_BASE = 2

INPUT_JSON_FILE = "./samples.json"

OUTPUT_TXT_FILE = Path(INPUT_JSON_FILE).with_suffix(".txt")
PROGRESS_FILE = Path(INPUT_JSON_FILE).with_suffix(".progress.json")

#%%
def load_conversations(input_file: str) -> List[dict]:
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    conversations = []
    for i, conv in enumerate(data):
        merged_text = ""
        for msg in conv:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role in ("user", "assistant") and content:
                merged_text += f"{content}\n\n"
        
        conversations.append({
            "index": i,
            "text": merged_text.strip()
        })
    
    return conversations

conversations = load_conversations(INPUT_JSON_FILE)
#%%
# System instruction for classification
SYSTEM_INSTRUCTION = """You are a binary classifier for SFT instructions.

Label:
- Output "1" if answering needs up-to-date/live info: current prices/availability, schedules/timetables, weather/traffic, live scores, markets/exchange rates, news/trends, "open now/near me", policies/visa/taxes without a date, who-holds-office without a date, device/user state, or future/ongoing forecasts.
- Output "0" if evergreen knowledge or facts anchored to an explicit past date (e.g., "in 2018", "on 2020-05-01"), or purely hypothetical/synthetic tasks, general advice, definitions, explanations, creative writing.

Rules: any relative-time cue ("now/today/this week/recent/latest/current") ⇒ 1. If uncertain ⇒ 1.

Output EXACTLY one character: "1" or "0"."""


@dataclass
class RateLimiter:
    requests_per_minute: int
    last_request_times: list = field(default_factory=list)
    
    async def acquire(self):
        now = time.time()
        self.last_request_times = [t for t in self.last_request_times if now - t < 60]
        
        if len(self.last_request_times) >= self.requests_per_minute:
            wait_time = 60 - (now - self.last_request_times[0]) + 0.1
            if wait_time > 0:
                print(f"Rate limit reached. Waiting {wait_time:.1f}s...")
                await asyncio.sleep(wait_time)
        
        self.last_request_times.append(time.time())


async def make_request(
    session: aiohttp.ClientSession,
    index: int,
    text: str,
    rate_limiter: RateLimiter,
    semaphore: asyncio.Semaphore
) -> dict:
    async with semaphore:
        await rate_limiter.acquire()
        
        prompt = f"Classify the following conversation as time-sensitive (1) or not time-sensitive (0):\n\n{text}"
        
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/time-sensitive-filter",
            "X-Title": "SFT Time Filter",
        }
        
        payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.0,
            "max_tokens": 10,
        }
        
        for attempt in range(RETRY_ATTEMPTS):
            try:
                async with session.post(OPENROUTER_BASE_URL, headers=headers, json=payload) as response:
                    if response.status == 200:
                        result = await response.json()
                        content = result.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
                        normalized = content.strip().strip('"').strip("'")
                        label = "1" if normalized == "1" else "0"
                        return {"key": str(index), "label": label, "raw": content}
                    
                    elif response.status == 429:
                        retry_after = int(response.headers.get("Retry-After", RETRY_DELAY_BASE * (2 ** attempt)))
                        print(f"Rate limited on request {index}. Waiting {retry_after}s (attempt {attempt + 1}/{RETRY_ATTEMPTS})")
                        await asyncio.sleep(retry_after)
                        continue
                    
                    else:
                        error_text = await response.text()
                        print(f"Error on request {index}: {response.status} - {error_text}")
                        if attempt < RETRY_ATTEMPTS - 1:
                            await asyncio.sleep(RETRY_DELAY_BASE * (2 ** attempt))
                            continue
                        return {"key": str(index), "label": "0", "error": error_text}
                        
            except Exception as e:
                print(f"Exception on request {index}: {e}")
                if attempt < RETRY_ATTEMPTS - 1:
                    await asyncio.sleep(RETRY_DELAY_BASE * (2 ** attempt))
                    continue
                return {"key": str(index), "label": "0", "error": str(e)}
        
        return {"key": str(index), "label": "0", "error": "Max retries exceeded"}


def load_progress() -> dict:
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return {
                "completed": set(data.get("completed", [])),
                "results": data.get("results", {})
            }
    return {"completed": set(), "results": {}}


def save_progress(completed: set, results: dict):
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "completed": list(completed),
            "results": results
        }, f, ensure_ascii=False)


def save_final_results(results: dict, total_count: int, output_file: str):
    labels = []
    for i in range(total_count):
        label = results.get(str(i), "0")  # Default to "0" if missing
        labels.append(label)
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(labels))
    
    print(f"Results saved to {output_file}")
    print(f"Total: {len(labels)}, Time-sensitive (1): {labels.count('1')}, Not time-sensitive (0): {labels.count('0')}")


async def process_batch(conversations: list, progress: dict) -> dict:
    rate_limiter = RateLimiter(requests_per_minute=REQUESTS_PER_MINUTE)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    
    completed = progress["completed"]
    results = progress["results"]
    
    pending = [(conv["index"], conv["text"]) for conv in conversations if conv["index"] not in completed]
    
    if not pending:
        print("All requests already completed!")
        return results
    
    print(f"Processing {len(pending)} remaining requests (out of {len(conversations)} total)...")
    
    async with aiohttp.ClientSession() as session:
        tasks = [
            make_request(session, idx, text, rate_limiter, semaphore)
            for idx, text in pending
        ]
        for i, coro in enumerate(asyncio.as_completed(tasks)):
            result = await coro
            idx = int(result["key"])
            label = result["label"]
            results[str(idx)] = label
            completed.add(idx)
            if (i + 1) % 10 == 0:
                save_progress(completed, results)
                print(f"Progress: {i + 1}/{len(pending)} requests completed")
    
    save_progress(completed, results)
    return results


#%%
async def main():
    convs = load_conversations(INPUT_JSON_FILE)
    print(f"Loaded {len(convs)} conversations")
    
    progress = load_progress()
    print(f"Found {len(progress['completed'])} previously completed requests")
    
    start_time = time.time()
    
    results = await process_batch(convs, progress)
    
    elapsed = time.time() - start_time
    print(f"\nCompleted processing in {elapsed:.1f}s")
    
    save_final_results(results, len(convs), str(OUTPUT_TXT_FILE))

# asyncio.run(main())
await main()
