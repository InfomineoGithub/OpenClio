import os
import concurrent.futures
from google import genai
from google.genai import types
from transformers import AutoTokenizer  
import time

class MockCompletionOutput:
    def __init__(self, text):
        # Force the output to ALWAYS be a string. 
        # If Gemini returns None (e.g., due to a safety block), it defaults to a safe, empty string.
        self.text = text if text is not None else ""

class MockRequestOutput:
    def __init__(self, text):
        self.outputs = [MockCompletionOutput(text)]

class GeminiVLLMWrapper:
    def __init__(self, model_name="gemini-2.5-flash", max_workers=1): 
        # We NO LONGER create the client here. We just save the key.
        self.api_key = os.environ.get("GEMINI_API_KEY") 
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
        self.max_workers = max_workers

    def get_tokenizer(self):
        return self.tokenizer

    def _generate_single(self, prompt_data):
        prompt, sampling_params = prompt_data
        
        # Every thread gets its own independent connection pool
        client = genai.Client(
            api_key=self.api_key,
        )
        # Strip out Qwen tokens
        prompt = prompt.replace("<|im_start|>system\n", "System: ")
        prompt = prompt.replace("<|im_start|>user\n", "User: ")
        prompt = prompt.replace("<|im_start|>assistant\n", "Assistant: ")
        prompt = prompt.replace("<|im_end|>\n", "\n").replace("<|im_end|>", "")
        
        # Force Gemini to drop the markdown formatting
        prompt += "\n\nCRITICAL: Output EXACTLY the requested XML tags. Do NOT wrap your response in markdown blocks (e.g., no ```xml). Output ONLY the tags and their contents. No conversational filler."

        config_kwargs = {}
        if sampling_params:
            if "temperature" in sampling_params:
                config_kwargs["temperature"] = sampling_params["temperature"]
            if "top_p" in sampling_params:
                config_kwargs["top_p"] = sampling_params["top_p"]
            if "max_tokens" in sampling_params:
                config_kwargs["max_output_tokens"] = sampling_params["max_tokens"]
                
        config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None

        max_retries = 5
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config
                )
                
                print("\033[92m.\033[0m", end="", flush=True) 
                return MockRequestOutput(response.text)
            
            except Exception as e:
                error_msg = str(e).lower()
                sleep_time = 5 * (2 ** attempt)
                
                # 1. Rate Limits & Quotas 
                if "429" in error_msg or "quota" in error_msg:
                    print(f"\033[93m[Rate Limit: Pause {sleep_time}s]\033[0m", end="", flush=True)
                    time.sleep(sleep_time)
                    
                # 2. Server Issues (Google's API having a temporary hiccup)
                elif "503" in error_msg or "500" in error_msg or "unavailable" in error_msg:
                    print(f"\033[93m[API Hiccup: Pause {sleep_time}s]\033[0m", end="", flush=True)
                    time.sleep(sleep_time)
                    
                # 3. Network Drops (Docker or local network losing the packet)
                elif "disconnected" in error_msg or "errno" in error_msg or "timeout" in error_msg or "ssl" in error_msg or "read" in error_msg:
                    print(f"\033[93m[Net Drop: Pause {sleep_time}s]\033[0m", end="", flush=True)
                    time.sleep(sleep_time)
                    
                # 4. Unhandled/Fatal Errors (Give up and return empty)
                else:
                    print(f"\nGemini API Fatal Error: {e}")
                    return MockRequestOutput("")
        
        # If it fails 5 times in a row
        print("\n[Error] Failed to generate after 5 retries.")
        return MockRequestOutput("")

    def generate(self, prompts, sampling_params=None, use_tqdm=True):
        results = []
        prompt_data_pairs = [(prompt, sampling_params) for prompt in prompts]
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            results = list(executor.map(self._generate_single, prompt_data_pairs))
            
        return results