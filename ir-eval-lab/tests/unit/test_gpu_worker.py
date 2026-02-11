"""Unit tests for gpu_worker.server components that don't require a GPU."""

import asyncio
import json
import os
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi import HTTPException

pytestmark = pytest.mark.unit


# ═══════════════════════════════════════════════════════════
# AUTH / REQUEST PARSING
# ═══════════════════════════════════════════════════════════


class TestParseRequestId:
    def test_parse_request_id_valid(self):
        from gpu_worker.server import parse_request_id_or_400

        test_uuid = str(uuid.uuid4())
        result = parse_request_id_or_400(test_uuid)
        assert result == test_uuid

    def test_parse_request_id_invalid(self):
        from gpu_worker.server import parse_request_id_or_400

        with pytest.raises(HTTPException) as exc_info:
            parse_request_id_or_400("not-a-uuid")
        assert exc_info.value.status_code == 400
        assert "valid UUID" in str(exc_info.value.detail)


class TestVerifyToken:
    def test_verify_token_valid(self):
        from gpu_worker.server import verify_token

        with patch.dict(os.environ, {"IR_EVAL_TOKEN": "test-secret"}):
            # Re-import to pick up the new env value
            import gpu_worker.server as srv

            original = srv.EXPECTED_TOKEN
            srv.EXPECTED_TOKEN = "test-secret"
            try:
                # Should not raise
                verify_token("Bearer test-secret")
            finally:
                srv.EXPECTED_TOKEN = original

    def test_verify_token_missing(self):
        from gpu_worker.server import verify_token

        import gpu_worker.server as srv

        original = srv.EXPECTED_TOKEN
        srv.EXPECTED_TOKEN = "test-secret"
        try:
            with pytest.raises(HTTPException) as exc_info:
                verify_token("Bearer wrong-token")
            assert exc_info.value.status_code == 401
        finally:
            srv.EXPECTED_TOKEN = original


# ═══════════════════════════════════════════════════════════
# EMBEDDING ADAPTERS
# ═══════════════════════════════════════════════════════════


class TestEmbeddingAdapters:
    def test_embedding_adapter_for_known_model(self):
        from gpu_worker.server import _adapter_for

        adapter = _adapter_for("Alibaba-NLP/qwen3-embedding-8b")
        assert adapter.query_prefix == "query: "
        assert adapter.doc_prefix == "passage: "
        assert adapter.pooling == "mean"
        assert adapter.max_length == 512

    def test_embedding_adapter_default(self):
        from gpu_worker.server import EmbeddingAdapter, _adapter_for

        adapter = _adapter_for("some-unknown/model")
        assert adapter == EmbeddingAdapter()
        assert adapter.query_prefix == ""
        assert adapter.doc_prefix == ""


class TestPrepareTexts:
    def test_prepare_texts_query(self):
        from gpu_worker.server import EmbeddingAdapter, _prepare_texts

        adapter = EmbeddingAdapter(query_prefix="query: ", doc_prefix="passage: ")
        result = _prepare_texts(["hello", "world"], "query", adapter)
        assert result == ["query: hello", "query: world"]

    def test_prepare_texts_document(self):
        from gpu_worker.server import EmbeddingAdapter, _prepare_texts

        adapter = EmbeddingAdapter(query_prefix="query: ", doc_prefix="passage: ")
        result = _prepare_texts(["hello", "world"], "document", adapter)
        assert result == ["passage: hello", "passage: world"]


# ═══════════════════════════════════════════════════════════
# SHUTDOWN STATE
# ═══════════════════════════════════════════════════════════


class TestShutdownState:
    def test_shutdown_state_enter_exit(self):
        from gpu_worker.server import ShutdownState

        state = ShutdownState()

        async def _run():
            ok = await state.enter_request()
            assert ok is True
            assert state.active_requests == 1
            await state.exit_request()
            assert state.active_requests == 0

        asyncio.get_event_loop().run_until_complete(_run())

    def test_shutdown_state_draining(self):
        from gpu_worker.server import ShutdownState

        state = ShutdownState()
        state.draining = True

        async def _run():
            ok = await state.enter_request()
            assert ok is False

        asyncio.get_event_loop().run_until_complete(_run())


# ═══════════════════════════════════════════════════════════
# PERSISTENCE
# ═══════════════════════════════════════════════════════════


class TestPersistence:
    def test_persist_result_atomic(self, tmp_dir):
        from gpu_worker.server import persist_result

        req_id = str(uuid.uuid4())
        data = {"request_id": req_id, "model": "test", "count": 5}

        path = persist_result(tmp_dir, req_id, data)
        assert os.path.exists(path)

        with open(path) as f:
            loaded = json.load(f)
        assert loaded["request_id"] == req_id
        assert loaded["count"] == 5

    def test_persist_embeddings_atomic(self, tmp_dir):
        from gpu_worker.server import persist_embeddings

        req_id = str(uuid.uuid4())
        embeddings = np.random.randn(3, 4).astype(np.float16)

        path = persist_embeddings(tmp_dir, req_id, embeddings)
        assert os.path.exists(path)

        loaded = np.fromfile(path, dtype=np.float16).reshape(3, 4)
        np.testing.assert_array_equal(loaded, embeddings)


class TestFsyncDir:
    def test_fsync_dir_no_crash(self, tmp_dir):
        from gpu_worker.server import _fsync_dir

        # Should not raise even on a valid directory
        _fsync_dir(tmp_dir)

        # Should not raise on a non-existent path (exception is caught)
        _fsync_dir(Path("/nonexistent/path/that/does/not/exist"))


# ═══════════════════════════════════════════════════════════
# WALL TIME
# ═══════════════════════════════════════════════════════════


class TestWallSeconds:
    def test_wall_seconds_from_env(self):
        from gpu_worker.server import get_wall_seconds_remaining

        import time

        future = int(time.time()) + 3600
        with patch.dict(os.environ, {"SLURM_JOB_END_TIME": str(future)}, clear=False):
            remaining = get_wall_seconds_remaining()
            assert 3590 <= remaining <= 3610  # allow small drift

    def test_wall_seconds_fallback(self):
        from gpu_worker.server import get_wall_seconds_remaining

        env = {k: v for k, v in os.environ.items()}
        env.pop("SLURM_JOB_END_TIME", None)
        env.pop("SLURM_JOB_ID", None)
        with patch.dict(os.environ, env, clear=True):
            remaining = get_wall_seconds_remaining()
            assert remaining == 7 * 3600  # 7h fallback
