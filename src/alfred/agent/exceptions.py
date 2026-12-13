class AgentStepsExceededError(Exception):
    """Exception raised when the agent loop reached a maximum number of steps."""

    def __init__(self, max_steps: int):
        self.max_steps = max_steps

    def __str__(self):
        return f"Maximum number of steps reached: {self.max_steps}"
