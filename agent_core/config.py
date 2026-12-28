"""Settings for the data-science agent."""

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# Seconds to reserve before the harness deadline.
SAFETY_MARGIN_S = 3

# Maximum number of tokens generated per model reply.
MAX_NEW_TOKENS = 512

# Maximum number of conversations per model batch.
LLM_BATCH_SIZE = 15

# Maximum number of generated programs running at the same time.
MAX_WORKERS = 3

EXECUTION_RESERVE_S = 12.0

# One targeted retry per failed program, within the original batch deadline.
MAX_RETRIES_PER_BATCH = 3
MIN_RETRY_BUDGET_S = 5.0
RETRY_EXECUTION_RESERVE_S = 2.5
RETRY_TOKEN_LIMIT = 256

# Maximum time in seconds for one generated program.
PROGRAM_TIMEOUT_S = 8.0
