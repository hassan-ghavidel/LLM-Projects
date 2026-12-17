import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from .config import LLM_MODEL_NAME


class ResearchLLM:
    def __init__(self):
        print("Loading language model:", LLM_MODEL_NAME)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Using device:", self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)

        model_dtype = (
            torch.float16 if self.device == "cuda" else torch.float32
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL_NAME,
            torch_dtype=model_dtype
        )

        self.model.to(self.device)
        self.model.eval()

        print("Language model loaded successfully!")

    def generate(self, prompt, max_new_tokens=500, temperature=0.3):
        messages = [
            {"role": "user", "content": prompt}
        ]

        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0),
                temperature=temperature,
                pad_token_id=self.tokenizer.eos_token_id
            )

        input_length = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][input_length:]

        answer = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )

        return answer.strip()
