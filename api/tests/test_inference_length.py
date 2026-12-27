"""Use a real local tokenizer and a tiny model double, with no network or data access."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException
import torch
from transformers import BertTokenizerFast


class IntentLengthTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        test_env = dict(DB_HOST="unused", DB_NAME="unused", DB_USER="unused",
                        DB_PASSWORD="unused", API_KEY="test-api-only", HF_HUB_OFFLINE="1")
        self.enterContext(patch.dict(os.environ, test_env, clear=True))
        self.enterContext(patch("dotenv.load_dotenv", return_value=False))
        self.enterContext(patch("torch.cuda.is_available", return_value=False))
        from app.services import model_loader
        from app.routes import inference
        from app.data_models import InferenceRequest

        self.invoke = inference.infer_endpoint
        self.payload = InferenceRequest
        vocab = Path(self.enterContext(tempfile.TemporaryDirectory())) / "vocab.txt"
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nview\nonly\n##ing\n")
        self.tokenizer = BertTokenizerFast(vocab_file=str(vocab))
        self.model = Mock(return_value=SimpleNamespace(logits=torch.tensor([[3., 1.]])))
        self.model.config.max_position_embeddings = 512
        state = self.model, self.tokenizer, {0: "jira_context", 1: "jira_action"}
        self.enterContext(patch.object(model_loader, "get_model", return_value=state))

    async def test_exact_limit_includes_special_tokens(self):
        answer = await self.invoke(self.payload(text="view " * 510, top_k=1))
        self.assertEqual(self.model.call_args.kwargs["input_ids"].shape, (1, 512))
        self.assertEqual(answer.prediction, "jira_context")
        self.assertEqual(len(answer.scores), 1)

    async def test_rejects_overflow_without_classifying_or_echoing_input(self):
        for value in ("view " * 511, "view " * 2000 + "only", "viewing " * 256):
            with self.subTest(length=len(value)), self.assertRaises(HTTPException) as result:
                await self.invoke(self.payload(text=value))
            self.assertEqual(result.exception.status_code, 422)
            self.assertEqual(result.exception.detail, "intent input exceeds model token limit")
        self.model.assert_not_called()

    async def test_follows_checkpoint_limit(self):
        self.model.config.max_position_embeddings = 8
        with self.assertRaises(HTTPException) as result:
            await self.invoke(self.payload(text="view " * 7))
        self.assertEqual(result.exception.status_code, 422)
        self.model.assert_not_called()

    async def test_unrelated_errors_do_not_become_length_errors(self):
        self.model.side_effect = ValueError("model error")
        with self.assertRaisesRegex(ValueError, "model error"):
            await self.invoke(self.payload(text="view"))
