import ollama

class LLMProvider:
    def __init__(self, model_name: str = "qwen3:8b"): 
        self.model_name = model_name    

    async def generate(self, system_promt: str, user_prompt: str) -> str:
        response = ollama.chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_promt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response["message"]["content"].strip()