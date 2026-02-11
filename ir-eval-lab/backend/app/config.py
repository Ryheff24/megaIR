"""Application configuration via Pydantic Settings."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "IR Eval Lab"
    database_url: str = "postgresql://ir_eval:ir_eval_dev@localhost:5432/ir_eval_lab"
    redis_url: str = "redis://localhost:6379/0"
    elasticsearch_url: str = "http://localhost:9200"
    qdrant_url: str = "http://localhost:6333"
    hpc_worker_url: str = "http://localhost:9000"
    hpc_auth_token: str = ""
    hpc_ssh_user: str = ""
    hpc_ssh_host: str = "vortex.ccr.buffalo.edu"
    hpc_vscratch_remote: str = ""
    debug: bool = False

    class Config:
        env_prefix = "IR_EVAL_"


settings = Settings()
