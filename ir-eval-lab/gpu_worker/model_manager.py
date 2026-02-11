"""Model manager: load/unload GPU models with concurrency-safe locking."""

import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


class ModelManager:
    """Manages model loading/unloading on GPU with double-check locking."""

    def __init__(self, vscratch_path: str, scratch_path: str):
        self.vscratch = Path(vscratch_path)
        self.scratch = Path(scratch_path)
        self.loaded_models: dict[str, dict] = {}
        self.device_count = torch.cuda.device_count()
        self._load_lock = threading.Lock()

    def get_or_load(self, model_name: str, model_type: str = "embedding"):
        """Load a model if not already loaded (double-check locking)."""
        if model_name in self.loaded_models:
            self.loaded_models[model_name]["last_used"] = time.time()
            return self.loaded_models[model_name]

        with self._load_lock:
            # Double-check after acquiring lock
            if model_name in self.loaded_models:
                self.loaded_models[model_name]["last_used"] = time.time()
                return self.loaded_models[model_name]
            if model_type == "embedding":
                return self._load_embedding(model_name)
            elif model_type == "reranker":
                return self._load_reranker(model_name)

    def _load_embedding(self, model_name: str):
        from shared.model_registry import get_model

        spec = get_model(model_name)

        if spec.num_gpus >= 2:
            # Explicit accelerate device_map for 7B+ models
            from transformers import AutoModel, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            model = AutoModel.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True,
            )
            model.eval()
            entry = {
                "model": model,
                "tokenizer": tokenizer,
                "type": "embedding_hf",
                "spec": spec,
                "last_used": time.time(),
            }
        else:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, device="cuda:0")
            entry = {
                "model": model,
                "type": "embedding_st",
                "spec": spec,
                "last_used": time.time(),
            }

        self.loaded_models[model_name] = entry
        return entry

    def _load_reranker(self, model_name: str):
        from sentence_transformers import CrossEncoder
        from shared.model_registry import get_model

        spec = get_model(model_name)
        model = CrossEncoder(
            model_name,
            device="cuda:0",
            max_length=512,
            trust_remote_code=True,
        )
        entry = {
            "model": model,
            "type": "reranker",
            "spec": spec,
            "last_used": time.time(),
        }
        self.loaded_models[model_name] = entry
        return entry

    def unload(self, model_name: str):
        """Unload a model and free GPU memory."""
        with self._load_lock:
            if model_name in self.loaded_models:
                del self.loaded_models[model_name]
                torch.cuda.empty_cache()
                return True
            return False

    def gpu_status(self):
        """Per-device GPU info."""
        return [
            {
                "device": i,
                "name": torch.cuda.get_device_name(i),
                "total_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1),
                "used_gb": round(torch.cuda.memory_allocated(i) / 1e9, 1),
            }
            for i in range(self.device_count)
        ]

    def loaded_model_info(self):
        """Model details with last_used timestamp."""
        return [
            {
                "model": name,
                "dtype": entry["spec"].dtype,
                "memory_gb": entry["spec"].gpu_memory_gb,
                "last_used": datetime.fromtimestamp(entry["last_used"], tz=timezone.utc)
                .isoformat(timespec="seconds")
                .replace("+00:00", "Z"),
            }
            for name, entry in self.loaded_models.items()
        ]
