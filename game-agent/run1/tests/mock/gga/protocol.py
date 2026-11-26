from dataclasses import dataclass, field
@dataclass
class Action:
    tool: str
    params: dict = field(default_factory=dict)

Observation = object
ToolSpec = object
