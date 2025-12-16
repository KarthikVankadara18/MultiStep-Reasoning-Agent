from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class CheckItem(BaseModel):
    check_name: str
    passed: bool
    details: str


class ExecutionPlan(BaseModel):
    reasoning: str
    steps: List[str]


class ExecutionResult(BaseModel):
    answer: str
    reasoning: str
    intermediate_steps: List[Dict[str, Any]] = Field(default_factory=list)


class VerificationResult(BaseModel):
    is_valid: bool
    feedback: str = ""
    checks: List[CheckItem] = Field(default_factory=list)


class AgentResponse(BaseModel):
    answer: str
    status: str  # "success" or "failed"
    reasoning_visible_to_user: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


# Type aliases for better code readability
Plan = ExecutionPlan
Result = ExecutionResult
Verification = VerificationResult
Response = AgentResponse