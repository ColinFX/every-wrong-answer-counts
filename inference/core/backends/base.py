"""Backend interface and the per-(model, item) response record."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field


@dataclass
class Response:
    """One model's answer to one item.

    ``option_logprobs`` are full-vocabulary log-softmax values (not logits, not renormalized over
    the options), so they are comparable across items and models; the response bank renormalizes
    them within each item.
    """

    option_logprobs: list[float]      # [K] log P(option letter); -inf if the letter is unresolvable
    answer: str                       # the keyed option letter, e.g. "B"
    correct: bool                     # argmax(option_logprobs) is the key
    letter_mass: float                # sum of exp(option_logprobs), in [0, 1]
    top1_is_option: bool              # the most likely next token is one of the option letters
    availability: str                 # "full" | "topk"
    top5: list = field(default_factory=list)        # [[token, logprob]] of the 5 most likely tokens
    unresolved: list = field(default_factory=list)  # option indices with no letter token

    def to_dict(self) -> dict:
        d = asdict(self)
        if not d["unresolved"]:
            d.pop("unresolved")
        return d


class Backend(ABC):
    """Produces a Response per item. Subclasses set ``name`` (model slug) and ``meta``."""

    name: str
    meta: dict

    @abstractmethod
    def extract(self, item) -> Response | None:
        """The Response, or None if the item cannot be observed for this model (e.g. the prompt
        exceeds the context window); the cell is then left missing."""
        ...

    def extract_many(self, items) -> list:
        """Aligned with ``items``. Backends with a batched forward override this."""
        return [self.extract(it) for it in items]

    def close(self) -> None:
        pass
