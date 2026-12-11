from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
import logging
import time
from typing import Any, Optional
import uuid

log = logging.getLogger("tracer")


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_id: Optional[str] = None
    start_time: float = field(default_factory=time.perf_counter)
    end_time: Optional[float] = None
    attributes: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    status: str = "ok"  # "ok" | "error"

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return round((self.end_time - self.start_time) * 1000, 2)

    def set(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def event(self, name: str, **attrs) -> None:
        self.events.append({"name": name, "ts": round(time.perf_counter(), 4), **attrs})

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
            "events": self.events,
        }


class Tracer:
    def __init__(self):
        self._spans: list[Span] = []

    @contextmanager
    def span(
        self,
        name: str,
        trace_id: Optional[str] = None,
        parent_id: Optional[str] = None,
        **attrs,
    ):
        tid = trace_id or str(uuid.uuid4())[:8]
        sp = Span(name=name, trace_id=tid, parent_id=parent_id, attributes=dict(attrs))
        try:
            yield sp
        except Exception as e:
            sp.status = "error"
            sp.set("error.message", str(e))
            raise
        finally:
            sp.end_time = time.perf_counter()
            self._spans.append(sp)
            log.info("Span completed", extra={"span_name" if k == "name" else k: v for k, v in sp.to_dict().items()})

    @asynccontextmanager
    async def aspan(
        self,
        name: str,
        trace_id: Optional[str] = None,
        parent_id: Optional[str] = None,
        **attrs,
    ):
        tid = trace_id or str(uuid.uuid4())[:8]
        sp = Span(name=name, trace_id=tid, parent_id=parent_id, attributes=dict(attrs))
        try:
            yield sp
        except Exception as e:
            sp.status = "error"
            sp.set("error.message", str(e))
            raise
        finally:
            sp.end_time = time.perf_counter()
            self._spans.append(sp)
            log.info("Span completed", extra={"span_name" if k == "name" else k: v for k, v in sp.to_dict().items()})

    def get_trace(self, trace_id: str) -> list[Span]:
        return [s for s in self._spans if s.trace_id == trace_id]


tracer = Tracer()  # module-level singleton
