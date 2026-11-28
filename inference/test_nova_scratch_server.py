import unittest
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

if __name__ == "__main__":
    unittest.main()
