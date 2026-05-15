import os
import concurrent.futures
from google import genai
from google.genai import types
from transformers import AutoTokenizer  
import time
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from .logger import logger    
import threading

class MockCompletionOutput:
    def __init__(self, text):
        self.text = text if text is not None else ""

class MockRequestOutput:
    def __init__(self, text):
        self.outputs = [MockCompletionOutput(text)]

class GeminiVLLMWrapper:
    def __init__(self, config_path="config.toml"): 
        # Load the config file
        with open(config_path, "rb") as f:
            config = tomllib.load(f)
            
        # load everything from the config file
        self.model_name = config["model"]["name"]
        self.tokenizer = AutoTokenizer.from_pretrained(config["model"]["tokenizer"])
        
        self.max_workers = config["execution"]["max_workers"]
        self.max_retries = config["execution"]["max_retries"]
        self.retry_base_sleep = config["execution"]["retry_base_sleep"]
        
        env_var_name = config["api"]["key_env_var"]
        self.api_key = os.environ.get(env_var_name)
        self.sampling_params = config.get("sampling_params", {})
         
        self.token_budget = config["api"].get("token_budget", 0)
        self.tokens_used = 0
        self.budget_lock = threading.Lock() # Prevents math errors when threads finish simultaneously
        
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
        if "temperature" in self.sampling_params:
            config_kwargs["temperature"] = self.sampling_params["temperature"]
        if "top_p" in self.sampling_params:
            config_kwargs["top_p"] = self.sampling_params["top_p"]
        if "max_tokens" in self.sampling_params:
            config_kwargs["max_output_tokens"] = self.sampling_params["max_tokens"]
                
        config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None

        max_retries = self.max_retries
        for attempt in range(max_retries):
            # 1. PRE-CHECK: Are we already over budget?
            if self.token_budget > 0 and self.tokens_used >= self.token_budget:
                logger.error("Token budget exceeded! Aborting API call.")
                return MockRequestOutput("")

            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config
                )

                # 2. EXTRACT USAGE: Bulletproof token extraction
                usage = getattr(response, "usage_metadata", getattr(response, "usageMetadata", None))
                request_tokens = 0
                
                if usage:
                    if hasattr(usage, "total_token_count"):
                        request_tokens = usage.total_token_count
                    elif hasattr(usage, "totalTokenCount"):
                        request_tokens = usage.totalTokenCount
                    elif isinstance(usage, dict):
                        request_tokens = usage.get("total_token_count", usage.get("totalTokenCount", 0))

                # 3. THREAD-SAFE UPDATE
                if request_tokens > 0:
                    with self.budget_lock:
                        self.tokens_used += request_tokens
                        # Alert if we just crossed the budget threshold
                        if self.token_budget > 0 and self.tokens_used >= self.token_budget:
                            logger.warning(f"CRITICAL: Token budget of {self.token_budget} reached! Halting future calls.")
                else:
                    logger.debug("Response succeeded, but Google's SDK did not return token counts.")

                return MockRequestOutput(response.text)
            
            except Exception as e:
                error_msg = str(e).lower()
                sleep_time = 5 * (2 ** attempt)
                
                # 1. Rate Limits & Quotas 
                if "429" in error_msg or "quota" in error_msg:
                    logger.warning(f"Rate Limit hit. Pausing {sleep_time}s...")
                    time.sleep(sleep_time)
                    
                # 2. Server Issues
                elif "503" in error_msg or "500" in error_msg or "unavailable" in error_msg:
                    logger.warning(f"API Hiccup. Pausing {sleep_time}s...")
                    time.sleep(sleep_time)
                    
                # 3. Network Drops
                elif "disconnected" in error_msg or "errno" in error_msg or "timeout" in error_msg or "ssl" in error_msg or "read" in error_msg:
                    logger.warning(f"Network Drop. Pausing {sleep_time}s...")
                    time.sleep(sleep_time)
                    
                # 4. Unhandled/Fatal Errors
                else:
                    # exc_info=True automatically logs the full traceback trace for you!
                    logger.error(f"Gemini API Fatal Error: {e}", exc_info=True)
                    return MockRequestOutput("")
        
        # If it fails 5 times in a row
        logger.error(f"Failed to generate after {max_retries} retries.")
        return MockRequestOutput("")

    def generate(self, prompts, sampling_params=None, use_tqdm=True):
        results = [None] * len(prompts)
        prompt_data_pairs = [(prompt, sampling_params) for prompt in prompts]
        
        total = len(prompts)
        completed = 0
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # We use as_completed so we can count them the exact second they finish
            future_to_index = {
                executor.submit(self._generate_single, pair): i 
                for i, pair in enumerate(prompt_data_pairs)
            }
            
            for future in concurrent.futures.as_completed(future_to_index):
                index = future_to_index[future]
                results[index] = future.result()
                completed += 1
                
                # Log a milestone every 10 items (or when fully finished)
                if completed % 10 == 0 or completed == total:
                    logger.info(f"Gemini API Progress: {completed}/{total} prompts generated.")

        logger.info(f"Gemini API Finished. Total tokens consumed this run: {self.tokens_used}")        
        
        return results