import unittest
from unittest.mock import patch
from pydantic import ValidationError
from inference import nova_scratch_server as server

class ScratchServingContractTests(unittest.TestCase):
    def test_chat_request_requires_user_message(self):
        with self.assertRaises(ValidationError):
            server.ChatRequest(model="nova-scratch", messages=[
                {"role": "assistant", "content": "Hello"}
            ])

    def test_chat_request_enforces_combined_character_limit(self):
        original = server.MAX_REQUEST_CHARS
        try:
            server.MAX_REQUEST_CHARS = 1000
            with self.assertRaises(ValidationError):
                server.ChatRequest(model="nova-scratch", messages=[
                    {"role": "user", "content": "x" * 1001}
                ])
        finally:
            server.MAX_REQUEST_CHARS = original

    def test_chat_request_rejects_unknown_role(self):
        with self.assertRaises(ValidationError):
            server.ChatRequest(model="nova-scratch", messages=[
                {"role": "developer", "content": "not allowed"}
            ])

    def test_auth_requires_exact_bearer_scheme_and_secret(self):
        original = server.API_KEY
        try:
            server.API_KEY = "a" * 32
            server.require_auth("Bearer " + "a" * 32)
            with self.assertRaises(server.HTTPException) as error:
                server.require_auth("bearer " + "a" * 32)
            self.assertEqual(error.exception.status_code, 401)
        finally:
            server.API_KEY = original

    def test_prompt_preserves_message_roles(self):
        messages = [
            server.Message(role="system", content="Follow policy"),
            server.Message(role="user", content="Hi"),
        ]
        prompt = server.make_prompt(messages)
        self.assertIn("<|system|>", prompt)
        self.assertIn("<|user|>", prompt)
        self.assertTrue(prompt.endswith("<|assistant|>\n"))

    def test_chat_response_matches_openai_compatible_shape(self):
        class FakeTokenizer:
            def encode(self, text):
                return list(text)

        original = (server.API_KEY, server.model, server.tokenizer, server.checkpoint_sha256)
        try:
            server.API_KEY = "b" * 32
            server.model = object()
            server.tokenizer = FakeTokenizer()
            server.checkpoint_sha256 = "c" * 64
            payload = server.ChatRequest(
                model="nova-scratch",
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=8,
                temperature=0,
            )
            with patch.object(server, "generate", return_value="Hello from NOVA"):
                result = server.chat(payload, "Bearer " + "b" * 32)
            self.assertEqual(result["object"], "chat.completion")
            self.assertEqual(result["model"], "nova-scratch")
            self.assertEqual(result["choices"][0]["message"], {
                "role": "assistant", "content": "Hello from NOVA"
            })
            self.assertEqual(result["x_nova_checkpoint_sha256"], "c" * 64)
        finally:
            server.API_KEY, server.model, server.tokenizer, server.checkpoint_sha256 = original

    def test_chat_rejects_unserved_model_id(self):
        original = (server.API_KEY, server.model, server.tokenizer)
        try:
            server.API_KEY = "b" * 32
            server.model = object()
            server.tokenizer = object()
            payload = server.ChatRequest(
                model="different-model",
                messages=[{"role": "user", "content": "hello"}],
            )
            with self.assertRaises(server.HTTPException) as error:
                server.chat(payload, "Bearer " + "b" * 32)
            self.assertEqual(error.exception.status_code, 404)
        finally:
            server.API_KEY, server.model, server.tokenizer = original


class GenerationControlTokenTests(unittest.TestCase):
    def test_server_generation_masks_control_tokens_and_keeps_eos(self):
        class FakeTokenizer:
            def token_to_id(self, token):
                return {
                    "<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2, "<|unk|>": 3,
                    "<|system|>": 4, "<|user|>": 5, "<|assistant|>": 6,
                }.get(token)

            def encode(self, text):
                return [9]

            def decode(self, ids):
                return "".join("OK" if token_id == 8 else "<control>" for token_id in ids)

        class FakeModel:
            def __init__(self):
                self.calls = 0

            def __call__(self, input_ids):
                import torch
                self.calls += 1
                logits = torch.zeros((1, input_ids.shape[1], 10))
                if self.calls == 1:
                    logits[0, -1, 5] = 100.0
                    logits[0, -1, 8] = 10.0
                else:
                    logits[0, -1, 2] = 100.0
                return logits

        original = (server.tokenizer, server.model, server.config, server.eos_id, server.DEVICE, server.MIN_GENERATION_TOKENS)
        try:
            import torch
            server.tokenizer = FakeTokenizer()
            server.model = FakeModel()
            server.config = type("Config", (), {"context_length": 16})()
            server.eos_id = 2
            server.DEVICE = torch.device("cpu")
            server.MIN_GENERATION_TOKENS = 1
            answer = server.generate("hello", 8, 0.0, 1.0)
            self.assertEqual(answer, "OK")
            self.assertEqual(server.model.calls, 2)
        finally:
            (server.tokenizer, server.model, server.config, server.eos_id, server.DEVICE, server.MIN_GENERATION_TOKENS) = original

    def test_server_generation_does_not_return_empty_on_immediate_eos_bias(self):
        class FakeTokenizer:
            def token_to_id(self, token):
                return {"<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2, "<|unk|>": 3, "<|system|>": 4, "<|user|>": 5, "<|assistant|>": 6}.get(token)
            def encode(self, text):
                return [9]
            def decode(self, ids):
                return " ".join("word" for _ in ids)
        class EosBiasedModel:
            def __call__(self, input_ids):
                import torch
                logits = torch.zeros((1, input_ids.shape[1], 10))
                logits[0, -1, 2] = 100.0
                logits[0, -1, 8] = 10.0
                return logits
        original = (server.tokenizer, server.model, server.config, server.eos_id, server.DEVICE, server.MIN_GENERATION_TOKENS)
        try:
            import torch
            server.tokenizer = FakeTokenizer()
            server.model = EosBiasedModel()
            server.config = type("Config", (), {"context_length": 16})()
            server.eos_id = 2
            server.DEVICE = torch.device("cpu")
            server.MIN_GENERATION_TOKENS = 4
            answer = server.generate("hello", 8, 0.0, 1.0)
            self.assertEqual(answer, "word word word word")
        finally:
            (server.tokenizer, server.model, server.config, server.eos_id, server.DEVICE, server.MIN_GENERATION_TOKENS) = original


if __name__ == "__main__":
    unittest.main()
