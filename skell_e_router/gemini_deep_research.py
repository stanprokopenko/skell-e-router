# GEMINI DEEP RESEARCH AGENT
# ---------------------------
# Direct integration with Google's Interactions API for Deep Research
# This bypasses LiteLLM since it doesn't support the Interactions API

import queue
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Generator, Any

import requests

from .errors import _redact_keys, call_provider, provider_error
from .gemini_direct import GEMINI_API_VERSION
from .utils import resolve_secret

try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    genai = None


# ERRORS
# ------

class DeepResearchError(Exception):
    """Base error for Deep Research operations."""
    def __init__(self, code: str, message: str, details: dict | None = None):
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(f"{code}: {message}")


# DATA CLASSES
# ------------

@dataclass
class DeepResearchUsage:
    """Token usage and cost information for a Deep Research task."""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    # Pricing (if available from API)
    prompt_cost: float | None = None
    completion_cost: float | None = None
    total_cost: float | None = None
    # Raw usage data from API
    raw_usage: dict = field(default_factory=dict, repr=False)


@dataclass
class ParsedCitation:
    """A citation extracted from the report with resolved URL."""
    number: int
    domain: str  # Original domain name (e.g., "reddit.com")
    url: str | None = None  # Resolved real URL (after following redirect)
    title: str | None = None  # Page title from the resolved URL
    redirect_url: str | None = None  # Original vertexaisearch redirect URL
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "number": self.number,
            "domain": self.domain,
            "url": self.url,
            "title": self.title,
            "redirect_url": self.redirect_url,
        }


@dataclass
class DeepResearchResult:
    """Result from a Deep Research task."""
    id: str
    status: str  # "in_progress", "completed", "failed"
    text: str | None = None
    text_without_sources: str | None = None  # Report text with sources section removed
    error: str | None = None
    outputs: list = field(default_factory=list, repr=False)
    citations: list = field(default_factory=list, repr=False)  # Raw citations from API
    parsed_citations: list[ParsedCitation] = field(default_factory=list)  # Structured citations
    # Metadata for cost tracking
    usage: DeepResearchUsage | None = None
    duration_seconds: float | None = None
    # Raw interaction object for advanced use
    raw_interaction: Any = field(default=None, repr=False)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "status": self.status,
            "text": self.text,
            "text_without_sources": self.text_without_sources,
            "citations": [c.to_dict() for c in self.parsed_citations] if self.parsed_citations else [],
            "usage": {
                "prompt_tokens": self.usage.prompt_tokens if self.usage else None,
                "completion_tokens": self.usage.completion_tokens if self.usage else None,
                "total_tokens": self.usage.total_tokens if self.usage else None,
                "total_cost": self.usage.total_cost if self.usage else None,
            } if self.usage else None,
            "duration_seconds": self.duration_seconds,
            "error": self.error,
        }


# Google's current Deep Research agent. It shut down deep-research-pro-preview-12-2025
# on 2026-10-23; that id answers 404.
DEFAULT_AGENT = "deep-research-preview-04-2026"

# Google renamed the stream events and the reply fields. Each tuple holds the
# current name and the one before it, so a caller on either SDK is read correctly.
_DELTA_EVENTS = ("step.delta", "content.delta")
_COMPLETE_EVENTS = ("interaction.completed", "interaction.complete")
_STEP_START_EVENTS = ("step.start", "content.start")
_STEP_STOP_EVENTS = ("step.stop", "content.stop")
# Statuses after which Google does no more work on a research task.
_ENDED_WITHOUT_REPORT = ("failed", "cancelled", "budget_exceeded")
# Statuses after which Google keeps a report, or the part of one it wrote.
_REPORT_STATUSES = ("completed", "incomplete")
# Failure categories from errors.provider_error that a retry cannot fix.
_PERMANENT_CATEGORIES = ("authentication", "permission", "invalid_request", "dependency")


@dataclass
class DeepResearchConfig:
    """Configuration for Deep Research agent."""
    agent: str = DEFAULT_AGENT
    background: bool = True
    stream: bool = False
    thinking_summaries: str = "auto"
    tools: list | None = None  # Optional file_search tools


# CONSTANTS
# ---------

DEFAULT_POLL_INTERVAL = 10.0  # seconds
DEFAULT_TIMEOUT = 3600.0  # 60 minutes (max research time)
RECONNECT_DELAY = 2.0  # seconds for initial connection retries
STREAM_POLL_INTERVAL = 10.0  # seconds between reconnection attempts (matches poll_interval)
RECONNECTS_BEFORE_STATUS_READ = 10  # after this many reconnects the stored task is read to see if it still runs
_NEVER_SENT_STATUS = 599  # see _get_start_client
FINAL_READ_TIMEOUT = 60.0  # seconds allowed for reading the stored interaction after a stream
MAX_REQUEST_TIMEOUT = 3600.0  # longest request timeout handed to the SDK, whatever the caller's limit
_WAIT_SLICE = 60.0  # longest single wait on a helper thread; waits repeat until the deadline

# Transient errors that should trigger automatic reconnection
RETRYABLE_ERRORS = [
    "gateway_timeout",
    "deadline_expired",
    "timeout",
    "connection_reset",
    "connection_closed",
    "unavailable",
    "resource_exhausted",
]


# HELPER FUNCTIONS
# ----------------

def _check_genai_available():
    """Ensure google-genai package is installed."""
    if not GENAI_AVAILABLE:
        raise DeepResearchError(
            code="MISSING_DEPENDENCY",
            message="google-genai package is required for Deep Research. Install with: pip install google-genai"
        )


def _check_api_key(config: dict | None = None) -> str:
    """Return the Gemini API key, or raise MISSING_API_KEY."""
    api_key = resolve_secret("GEMINI_API_KEY", config)
    if not api_key:
        raise DeepResearchError(
            code="MISSING_API_KEY",
            message="GEMINI_API_KEY is required for Deep Research"
        )
    return api_key


def _build_client(config: dict | None, http_options: dict) -> "genai.Client":
    _check_genai_available()
    api_key = _check_api_key(config)
    client = call_provider(lambda: genai.Client(api_key=api_key, http_options=http_options), DeepResearchError)
    try:
        # The SDK builds its interactions client on first use, which takes a second
        # or two. Doing it here keeps that out of the caller's time limit.
        client.interactions
    except Exception:
        pass  # the request itself will report what is wrong
    return client


def _get_client(config: dict | None = None) -> "genai.Client":
    """Create and return a Google GenAI client."""
    return _build_client(config, {"api_version": GEMINI_API_VERSION})


def _get_start_client(config: dict | None = None) -> "genai.Client":
    """Client for the one request that starts research. The SDK must not resend it.

    google-genai resends a request by itself after a 408, 409, 429 or 5xx
    reply: three more times on 2.23.0 and four more on 3.12.0. A resent start
    can create another paid task. On this client a request goes out once.
    Reads are safe to repeat and keep the SDK's retries through ``_get_client``.
    """
    return _build_client(config, {
        "api_version": GEMINI_API_VERSION,
        # ``attempts`` alone still leaves one resend on google-genai 2.x, so the
        # list of statuses the SDK may retry is narrowed to one Google never sends.
        "retry_options": {"attempts": 1, "http_status_codes": [_NEVER_SENT_STATUS]},
    })


def _extract_usage(interaction) -> DeepResearchUsage | None:
    """Extract usage/cost information from an interaction response."""
    usage_data = getattr(interaction, 'usage_metadata', None)
    if usage_data is None:
        usage_data = getattr(interaction, 'usage', None)
    
    if usage_data is None:
        return None
    
    # Try to extract token counts
    # Current field name first, then the two older ones.
    prompt_tokens = getattr(usage_data, 'total_input_tokens', None)
    if not isinstance(prompt_tokens, int):
        prompt_tokens = getattr(usage_data, 'prompt_token_count', None)
    if prompt_tokens is None:
        prompt_tokens = getattr(usage_data, 'prompt_tokens', None)
    
    completion_tokens = getattr(usage_data, 'total_output_tokens', None)
    if not isinstance(completion_tokens, int):
        completion_tokens = getattr(usage_data, 'candidates_token_count', None)
    if completion_tokens is None:
        completion_tokens = getattr(usage_data, 'completion_tokens', None)
    
    total_tokens = getattr(usage_data, 'total_token_count', None)
    if total_tokens is None:
        total_tokens = getattr(usage_data, 'total_tokens', None)
    
    # Try to get raw dict representation
    raw_usage = {}
    if hasattr(usage_data, '__dict__'):
        raw_usage = vars(usage_data)
    elif hasattr(usage_data, 'to_dict'):
        raw_usage = usage_data.to_dict()
    
    return DeepResearchUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        raw_usage=raw_usage
    )


def _extract_citations(interaction) -> list:
    """Extract citations from an interaction response."""
    citations = getattr(interaction, 'citations', None)
    if citations is None:
        # Try to find citations in outputs
        outputs = getattr(interaction, 'outputs', [])
        for output in outputs:
            if hasattr(output, 'citations'):
                return output.citations
    return citations or []


def _report_text(steps) -> str:
    """Join the text of the final answer from an interaction's steps.

    This is the rule google-genai 3.12 uses for ``output_text``, applied here
    so every SDK version gives the same report. Reading back from the end: the
    text of each model_output step after the last user_input. Thought steps
    are skipped. Any other step, or a part that is not text, ends the answer
    once it has begun. google-genai 2.x ends it at a thought instead, which can
    drop the first part of a report the model wrote around a thought.
    """
    parts = []
    for step in reversed(steps):
        kind = getattr(step, 'type', None)
        if kind == "user_input":
            break
        if kind == "thought":
            continue
        if kind != "model_output":
            if parts:
                break
            continue
        content = getattr(step, 'content', None)
        if not isinstance(content, (list, tuple)):
            continue
        ended = False
        for part in reversed(content):
            if getattr(part, 'type', None) != "text":
                if parts:
                    ended = True
                    break
                continue
            text = getattr(part, 'text', None)
            parts.append(text if isinstance(text, str) else "")
        if ended:
            break
    return "".join(reversed(parts))


def _extract_text(interaction) -> str | None:
    """Extract the final text output from an interaction.

    Google sends the report as ``steps``. The SDK also joins it into
    ``output_text``, by a rule that changed between 2.x and 3.x and not on the
    interaction inside a stream event, so the steps are read here first.
    Before steps the report was the last of ``outputs``.
    """
    steps = getattr(interaction, 'steps', None)
    if isinstance(steps, (list, tuple)):
        text = _report_text(steps)
        if text:
            return text
    text = getattr(interaction, 'output_text', None)
    if isinstance(text, str) and text:
        return text
    outputs = getattr(interaction, 'outputs', [])
    if outputs:
        last_output = outputs[-1]
        if hasattr(last_output, 'text'):
            return last_output.text
        if hasattr(last_output, 'content'):
            return last_output.content
    return None


def _has_error(interaction) -> bool:
    """True when Google attached an error, as ``error`` or as the newer ``errors`` list."""
    errors = getattr(interaction, 'errors', None)
    return bool(getattr(interaction, 'error', None)) or (isinstance(errors, (list, tuple)) and bool(errors))


def _outputs_or_steps(interaction) -> list:
    """The reply's parts: ``outputs`` on the older shape, ``steps`` on the current one."""
    outputs = list(getattr(interaction, 'outputs', None) or [])
    steps = getattr(interaction, 'steps', None)
    return outputs or (list(steps) if isinstance(steps, (list, tuple)) else [])


def _build_result(interaction, duration_seconds: float | None = None) -> DeepResearchResult:
    """Build a DeepResearchResult from an interaction object."""
    return DeepResearchResult(
        id=interaction.id,
        status=interaction.status,
        text=_extract_text(interaction),
        error="The provider reported a research error." if _has_error(interaction) else None,
        outputs=_outputs_or_steps(interaction),
        citations=_extract_citations(interaction),
        usage=_extract_usage(interaction),
        duration_seconds=duration_seconds,
        raw_interaction=interaction
    )


def _print_request_details(query: str, config: DeepResearchConfig, verbosity: str):
    """Print request details based on verbosity level."""
    if verbosity == 'debug':
        print(f"\nDEEP RESEARCH REQUEST:")
        print(f"  Agent: {config.agent}")
        print(f"  Stream: {config.stream}")
        print(f"  Tools: {config.tools}")
        print(f"  Query: {query[:200]}{'...' if len(query) > 200 else ''}")
        print()
    
    if verbosity != 'none':
        print(f"\nStarting Deep Research ({config.agent})...\n")


def _print_response_details(result: DeepResearchResult, verbosity: str):
    """Print response details based on verbosity level."""
    if verbosity == 'none':
        return
    
    if verbosity == 'debug':
        print(f"\n{'=' * 40}")
        print(f"RAW INTERACTION ID: {result.id}")
        print(f"STATUS: {result.status}")
        # Raw interactions can contain provider error payloads even when the
        # result has a safe summary. Keep those payloads out of debug output.
        print(f"{'=' * 40}\n")
    
    if verbosity in ('response', 'info', 'debug'):
        print(f"\nRESEARCH RESULT:\n")
        print(result.text or "(No text output)")
        print()
    
    if verbosity in ('info', 'debug'):
        print(f"\nRESEARCH INFO:")
        print(f"  Interaction ID: {result.id}")
        print(f"  Status: {result.status}")
        if result.duration_seconds:
            print(f"  Duration: {result.duration_seconds:.1f}s")
        if result.usage:
            if result.usage.prompt_tokens:
                print(f"  Prompt Tokens: {result.usage.prompt_tokens}")
            if result.usage.completion_tokens:
                print(f"  Completion Tokens: {result.usage.completion_tokens}")
            if result.usage.total_tokens:
                print(f"  Total Tokens: {result.usage.total_tokens}")
            if result.usage.total_cost:
                print(f"  Cost: ${result.usage.total_cost:.6f}")
        if result.citations:
            print(f"  Citations: {len(result.citations)}")
        print()


# CITATION PROCESSING
# -------------------

def _resolve_redirect_url(redirect_url: str, timeout: float = 5.0) -> tuple[str | None, str | None]:
    """
    Follow a vertexaisearch redirect URL to get the real destination URL and page title.
    
    Returns:
        tuple of (resolved_url, page_title)
    """
    try:
        # Use GET to fetch the page (needed for title extraction)
        response = requests.get(redirect_url, allow_redirects=True, timeout=timeout, stream=True)
        resolved_url = response.url if response.url != redirect_url else None
        
        # Try to extract title from HTML
        title = None
        if resolved_url:
            try:
                # Read first chunk to get the title (usually in first few KB)
                content = b""
                for chunk in response.iter_content(chunk_size=8192):
                    content += chunk
                    if b"</title>" in content.lower() or len(content) > 32768:
                        break
                
                # Parse title from HTML
                html = content.decode("utf-8", errors="ignore")
                title_match = re.search(r"<title[^>]*>([^<]+)</title>", html, re.IGNORECASE)
                if title_match:
                    title = title_match.group(1).strip()
                    # Clean up common HTML entities
                    title = title.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
                    title = title.replace("&#39;", "'").replace("&quot;", '"').replace("&#x27;", "'")
                    title = title.replace("&nbsp;", " ")
            except Exception:
                pass
        
        response.close()
        return resolved_url, title
        
    except requests.RequestException:
        return None, None


def _extract_citations_from_text(text: str) -> tuple[str, list[ParsedCitation]]:
    """
    Extract citations from report text and return cleaned text + parsed citations.
    
    Returns:
        tuple of (text_without_sources, list of ParsedCitation objects)
    """
    if not text:
        return text, []
    
    # Find the **Sources:** section (case-insensitive, handles markdown bold)
    sources_patterns = [
        r'\n\*\*Sources:\*\*\s*\n',  # **Sources:**
        r'\n## Sources\s*\n',         # ## Sources
        r'\n### Sources\s*\n',        # ### Sources
        r'\nSources:\s*\n',           # Sources:
    ]
    
    sources_start = -1
    for pattern in sources_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            sources_start = match.start()
            break
    
    if sources_start == -1:
        return text, []
    
    # Extract the sources section
    sources_section = text[sources_start:]
    text_without_sources = text[:sources_start].rstrip()
    
    # Parse individual citations: [number]. [domain](url)
    # Pattern matches: "1. [reddit.com](https://...)" or "1. [reddit.com](https://...)\n"
    citation_pattern = r'(\d+)\.\s*\[([^\]]+)\]\(([^)]+)\)'
    matches = re.findall(citation_pattern, sources_section)
    
    parsed_citations = []
    for num_str, domain, url in matches:
        parsed_citations.append(ParsedCitation(
            number=int(num_str),
            domain=domain.strip(),
            redirect_url=url.strip(),
            url=None  # Will be resolved later
        ))
    
    return text_without_sources, parsed_citations


def _is_blocked_page_title(title: str | None) -> bool:
    """Check if a page title indicates a blocked/error page (Cloudflare, etc.)."""
    if not title:
        return True
    blocked_indicators = [
        "attention required",
        "cloudflare",
        "access denied",
        "just a moment",
        "checking your browser",
        "security check",
        "403 forbidden",
        "404 not found",
        "not acceptable",
    ]
    title_lower = title.lower()
    return any(indicator in title_lower for indicator in blocked_indicators)


def _resolve_citation_urls(citations: list[ParsedCitation], timeout: float = 5.0) -> list[ParsedCitation]:
    """Resolve all redirect URLs in citations to get real destination URLs and page titles."""
    for citation in citations:
        if citation.redirect_url and 'vertexaisearch' in citation.redirect_url:
            url, title = _resolve_redirect_url(citation.redirect_url, timeout)
            citation.url = url
            # Use domain as title if page was blocked or title couldn't be fetched
            citation.title = citation.domain if _is_blocked_page_title(title) else title
            # If resolution failed, use the domain as a fallback hint
            if not citation.url:
                citation.url = f"https://{citation.domain}"
    return citations


def _rebuild_sources_section(citations: list[ParsedCitation]) -> str:
    """Rebuild the sources section with resolved URLs."""
    if not citations:
        return ""
    
    lines = ["\n\n**Sources:**"]
    for cit in sorted(citations, key=lambda c: c.number):
        url = cit.url or cit.redirect_url or f"https://{cit.domain}"
        lines.append(f"{cit.number}. [{cit.domain}]({url})")
    
    return "\n".join(lines)


def process_citations(result: DeepResearchResult, resolve_urls: bool = True, timeout: float = 5.0) -> DeepResearchResult:
    """
    Post-process a DeepResearchResult to extract and resolve citations.
    
    This function:
    1. Extracts citations from the **Sources:** section of the report text
    2. Optionally resolves vertexaisearch redirect URLs to real URLs
    3. Stores parsed citations in result.parsed_citations
    4. Stores the report text without sources in result.text_without_sources
    
    Args:
        result: The DeepResearchResult to process
        resolve_urls: Whether to follow redirects to get real URLs (slower but useful)
        timeout: Timeout for each URL resolution request
    
    Returns:
        The same result object with parsed_citations and text_without_sources populated
    """
    if not result.text:
        return result
    
    # Step 1: Extract citations from text
    text_without_sources, parsed_citations = _extract_citations_from_text(result.text)
    result.text_without_sources = text_without_sources
    
    # Step 2: Resolve redirect URLs if requested
    if resolve_urls and parsed_citations:
        parsed_citations = _resolve_citation_urls(parsed_citations, timeout)
    
    result.parsed_citations = parsed_citations
    
    # Step 3: Rebuild text with resolved URLs
    if parsed_citations:
        result.text = text_without_sources + _rebuild_sources_section(parsed_citations)
    
    return result


def citations_to_dict(citations: list[ParsedCitation]) -> list[dict]:
    """Convert ParsedCitation objects to dictionaries for JSON serialization."""
    return [c.to_dict() for c in citations]


def result_to_dict(result: DeepResearchResult) -> dict:
    """Convert a DeepResearchResult to a dictionary for JSON serialization."""
    return result.to_dict()


# POLLING IMPLEMENTATION
# ----------------------

def _poll_for_completion(
    client: "genai.Client",
    interaction_id: str,
    poll_interval: float,
    timeout: float,
    verbosity: str,
    start_time: float
) -> DeepResearchResult:
    """Poll until research completes or times out."""
    
    while True:
        elapsed = time.time() - start_time
        if elapsed > timeout:
            raise DeepResearchError(
                code="TIMEOUT",
                message=f"Deep Research timed out after {timeout}s",
                details={"interaction_id": interaction_id, "elapsed": elapsed}
            )
        
        interaction = call_provider(lambda: client.interactions.get(interaction_id), DeepResearchError)
        
        if verbosity in ("info", "debug"):
            print(f"  Status: {interaction.status} (elapsed: {elapsed:.0f}s)")
        
        if interaction.status == "completed":
            duration = time.time() - start_time
            return _build_result(interaction, duration)
        
        elif interaction.status in _ENDED_WITHOUT_REPORT:
            raise DeepResearchError(
                code="RESEARCH_FAILED",
                message="The provider reported that the research task failed.",
                details={"interaction_id": interaction_id, "category": "provider_error",
                         "status": interaction.status}
            )

        elif interaction.status == "incomplete":
            # Google stopped early and keeps what it wrote. Return it with that status.
            duration = time.time() - start_time
            return _build_result(interaction, duration)
        
        time.sleep(poll_interval)


# STREAMING IMPLEMENTATION
# ------------------------

def _is_retryable_error(error_msg: str) -> bool:
    """Check if an error message indicates a transient/retryable error."""
    error_lower = error_msg.lower()
    return any(err in error_lower for err in RETRYABLE_ERRORS)


@dataclass
class _StreamStep:
    """One step of a research stream."""
    type: str | None  # "model_output", "thought", ...; None when no start event named it
    connection: int  # the connection its first event arrived on
    text: str = ""
    split: bool = False  # its text arrived over more than one connection
    closed: bool = False  # it ended on the connection it began on
    before: str = ""  # the text it held when a replay started it again
    delivered: str = ""  # the most text the stream has shown for it that no replay contradicted
    cursor: int = 0  # where in ``delivered`` the next text is expected; a replay moves it back

    def deliver(self, text: str):
        """Add text to ``delivered``. A replay of text already held changes nothing."""
        held = self.delivered[self.cursor:]
        if held.startswith(text):
            self.cursor += len(text)
            return
        if not text.startswith(held):
            # The replay disagrees with what was held from here on. Keep what agrees.
            self.delivered = self.delivered[:self.cursor]
            held = ""
        self.delivered += text[len(held):]
        self.cursor = len(self.delivered)


class _StreamRun:
    """What one research stream has delivered. Both streaming entry points read through it."""

    def __init__(self):
        self.interaction_id = None
        self.last_event_id = None
        self.closing = None  # the interaction named by the closing event
        self.closed = False  # a closing event arrived
        self.error = None  # "retryable" or "permanent" once the connection sent an error event
        self.connection = 0  # 0 is the stream that started the research; each resume adds one
        self.stored = None  # (interaction, error) once the stored task was read after reconnects failed
        self.steps: dict[int, _StreamStep] = {}
        self._sent: dict[int, int] = {}  # characters of each step already given to the caller
        self._numbered: dict[int, int] = {}  # each step's cursor at the last event that had an id

    def reconnect(self):
        """Count a new connection. Google replays what followed the last numbered event.

        What a step already delivered stays. Only the place where its next text
        is expected moves back, so a resume that replays nothing erases nothing.
        """
        self.connection += 1
        for index, step in self.steps.items():
            step.cursor = self._numbered.get(index, 0)

    def take(self, chunk):
        """Record one stream event and yield the (kind, content) pairs the caller sees."""
        kind = getattr(chunk, 'event_type', None)
        if getattr(chunk, 'event_id', None):
            self.last_event_id = chunk.event_id
        index = getattr(chunk, 'index', None)
        index = index if isinstance(index, int) else 0

        if self.interaction_id is None:
            # The start event names the task, and so do a status update and the
            # closing event. The caller hears the id once, from whichever comes first.
            named = getattr(getattr(chunk, 'interaction', None), 'id', None) or getattr(chunk, 'interaction_id', None)
            if isinstance(named, str) and named:
                self.interaction_id = named
                yield ("start", named)

        if kind in _STEP_START_EVENTS:
            # A replayed step starts over, so its text replaces what was collected.
            replaced = self.steps.get(index)
            self.steps[index] = _StreamStep(getattr(getattr(chunk, 'step', None), 'type', None), self.connection,
                                            before=replaced.text if replaced else "",
                                            delivered=replaced.delivered if replaced else "")

        elif kind in _DELTA_EVENTS:
            delta = getattr(chunk, 'delta', None)
            delta_type = getattr(delta, 'type', None)
            if delta_type == "text":
                text = getattr(delta, 'text', None)
                step = self.steps.get(index)
                if step is None:
                    # No start event: the older stream shape, or a resume that opened mid-step.
                    step = self.steps[index] = _StreamStep(None, self.connection, split=self.connection > 0)
                elif step.connection != self.connection:
                    step.split = True
                text = text if isinstance(text, str) else ""
                step.text += text
                step.deliver(text)
                sent = self._sent.get(index, 0)
                if len(step.text) > sent:
                    self._sent[index] = len(step.text)
                    yield ("text", step.text[sent:])
            elif delta_type == "thought_summary":
                thought = getattr(getattr(delta, 'content', None), 'text', None)
                yield ("thought", thought if isinstance(thought, str) else "")

        elif kind in _STEP_STOP_EVENTS:
            step = self.steps.get(index)
            if step is not None and step.connection == self.connection:
                step.closed = True

        elif kind in _COMPLETE_EVENTS:
            self.closing = getattr(chunk, 'interaction', None)
            self.closed = True
            for step in self.steps.values():
                if step.connection == self.connection:
                    step.closed = True

        elif kind == "error":
            retryable = _is_retryable_error(str(getattr(chunk, 'error', "")))
            self.error = "retryable" if retryable else "permanent"

        if getattr(chunk, 'event_id', None):
            self._numbered = {index: step.cursor for index, step in self.steps.items()}

    def report(self) -> tuple[str, bool, str]:
        """The streamed final answer, whether it can be returned as the report, and what was delivered.

        The answer is picked by the rule in ``_report_text``. It can be
        returned only when the stream reached its closing event and each step
        of the answer arrived whole: begun and ended on one connection, and
        not shorter than or different from what a replay replaced. Before the
        closing event nothing says the last output seen is the final one. A
        step a reconnect cut in two can hold a gap or a repeat.

        The third value is the most text the stream has shown for the answer
        that no replay contradicted. It is never returned as the report. A
        saved copy shorter than it is missing text the stream delivered.
        """
        answer = []
        collecting = False
        for index in sorted(self.steps, reverse=True):
            step = self.steps[index]
            if step.type == "user_input":
                break
            if step.type == "thought" or (step.type is None and not step.text):
                continue
            if step.type not in ("model_output", None):
                if collecting:
                    break
                continue
            answer.append(step)
            collecting = collecting or bool(step.text)
        answer.reverse()
        whole = self.closed and all(
            step.closed and not step.split and step.text.startswith(step.before) for step in answer)
        return "".join(step.text for step in answer), whole, "".join(step.delivered for step in answer)


def _timeout_error(interaction_id, start_time: float, timeout: float) -> DeepResearchError:
    return DeepResearchError(
        code="TIMEOUT",
        message=f"Deep Research timed out after {timeout}s",
        details={"interaction_id": interaction_id, "elapsed": time.time() - start_time}
    )


class _BoundedStream:
    """A provider stream that is never waited on past the deadline.

    The call that opens the stream and every read of it run on a helper thread
    and reach the caller through a queue. The SDK resends a failed request by
    itself, with waits of its own, and a stream can go silent. A request
    timeout bounds neither, and a check between events only runs when an event
    arrives. An event that arrives after the deadline is not delivered.
    """

    def __init__(self, open_stream, deadline: float, open_code: str = "PROVIDER_ERROR"):
        self.timed_out = False
        self.error = None  # why the stream could not be opened or read, as a safe DeepResearchError
        self._deadline = deadline
        self._open_code = open_code
        self._events = queue.Queue()
        self._stream = None
        self._abandoned = False
        self._done = False
        threading.Thread(target=self._pump, args=(open_stream,), daemon=True).start()

    def _pump(self, open_stream):
        if self._abandoned or time.time() >= self._deadline:
            return  # the caller has left, so nothing is sent
        try:
            stream = open_stream()
        except Exception as exc:
            self._events.put(("error", provider_error(exc, DeepResearchError, code=self._open_code)))
            return
        self._stream = stream
        try:
            if stream is not None and not self._abandoned:
                for chunk in stream:
                    if self._abandoned:
                        break
                    self._events.put(("event", chunk))
            self._events.put(("end", None))
        except Exception as exc:
            self._events.put(("error", provider_error(exc, DeepResearchError)))
        finally:
            _close_quietly(stream)

    def __iter__(self):
        return self

    def __next__(self):
        if not self._done:
            item = None
            while item is None:
                remaining = self._deadline - time.time()
                if remaining <= 0:
                    break
                try:
                    item = self._events.get(timeout=min(remaining, _WAIT_SLICE))
                except queue.Empty:
                    pass
            if item is None:
                self.timed_out = True
            elif item[0] == "event" and time.time() < self._deadline:
                return item[1]
            elif item[0] == "event":
                self.timed_out = True  # the wait woke late; the event came after the deadline
            elif item[0] == "error":
                self.error = item[1]
            self._done = True
        raise StopIteration

    def close(self):
        """Stop reading and release the connection, also when the caller leaves early."""
        self._done = True
        self._abandoned = True
        _close_quietly(self._stream)


def _research_events(start_client, client, query: str, config: DeepResearchConfig, run: _StreamRun,
                     start_time: float, timeout: float, reconnect_delay: float):
    """Start one research task and yield its progress until the stream stops.

    ``interactions.create`` runs once, on ``start_client``, and is never
    repeated: starting research is the paid step, and a start that failed
    halfway may still have created a task. Everything after it is a read on
    ``client``. A broken stream is resumed by interaction id for as long as
    Google reports the task as running. The function returns when Google
    closes the stream, or when the stored task shows that reconnecting is
    pointless; ``_finish_stream`` then builds the result.

    ``timeout`` is a ceiling on all of it: opening a stream, the SDK's own
    retries, every read and the wait between reconnects. Past it the function
    raises TIMEOUT, whatever arrives later.

    Errors are raised outside ``except`` blocks, so no provider exception
    rides along as ``__context__``.
    """
    deadline = start_time + timeout

    def start():
        # No request timeout here. If an SDK version resent a timed-out request,
        # a timeout on this call would start a second task.
        return start_client.interactions.create(
            input=query,
            agent=config.agent,
            background=True,
            stream=True,
            agent_config={
                "type": "deep-research",
                "thinking_summaries": config.thinking_summaries
            },
            tools=config.tools
        )

    def resume():
        return client.interactions.get(
            id=run.interaction_id,
            stream=True,
            last_event_id=run.last_event_id,
            timeout=min(max(deadline - time.time(), 0.001), MAX_REQUEST_TIMEOUT)
        )

    if time.time() >= deadline:
        # No time to wait for anything, so no paid task is started.
        raise _timeout_error(None, start_time, timeout)
    source = _BoundedStream(start, deadline, open_code="STREAM_FAILED")
    while True:
        run.error = None
        try:
            for chunk in source:
                yield from run.take(chunk)
                if run.closed or run.error:
                    break
        finally:
            # Also runs when the caller stops reading, so no connection is left open.
            source.close()

        if run.closed:
            return
        if source.timed_out:
            raise _timeout_error(run.interaction_id, start_time, timeout)
        if run.error == "permanent" or (run.error and not run.interaction_id):
            raise DeepResearchError(
                code="STREAM_ERROR",
                message="The provider reported a stream error.",
                details={"interaction_id": run.interaction_id, "category": "provider_error"}
            )
        error = source.error
        if error is not None and (
                not run.interaction_id or error.details.get("category") in _PERMANENT_CATEGORIES):
            error.details["interaction_id"] = run.interaction_id
            raise error
        if not run.interaction_id:
            raise DeepResearchError(
                code="STREAM_FAILED",
                message="The research stream ended before Google named the task.",
                details={"category": "provider_error"}
            )

        # From here on the task has an id and everything is a read.
        if time.time() >= deadline:
            raise _timeout_error(run.interaction_id, start_time, timeout)
        if run.connection and run.connection % RECONNECTS_BEFORE_STATUS_READ == 0:
            # The stream keeps breaking. Ask Google where the task stands, and go
            # on only while it runs or the answer did not arrive: a paid task is
            # not dropped over a passing fault, and a finished one is not waited on.
            run.stored = _read_stored(client, run.interaction_id, deadline)
            stored, failure = run.stored
            if stored is not None:
                keep_on = getattr(stored, 'status', None) == "in_progress"
            else:
                keep_on = failure.details.get("category") not in _PERMANENT_CATEGORIES
            if not keep_on:
                return
            run.stored = None

        yield ("status", "reconnecting")
        time.sleep(max(0.0, min(reconnect_delay, deadline - time.time())))
        if time.time() >= deadline:
            # The wait, the status read or the caller used the time that was left.
            raise _timeout_error(run.interaction_id, start_time, timeout)
        run.reconnect()
        source = _BoundedStream(resume, deadline)


def _close_quietly(stream):
    """Release a stream's connection. A stream left early would hold it open."""
    try:
        close = getattr(stream, 'close', None)
        if callable(close):
            close()
    except Exception:
        pass


def _read_stored(client, interaction_id: str, deadline: float):
    """Read the stored interaction once, inside the time the caller has left.

    Returns ``(interaction, None)`` or ``(None, error)``. The read runs on a
    helper thread: the SDK resends a timed-out request by itself, so a request
    timeout alone would not hold the caller's limit.
    """
    remaining = min(deadline - time.time(), FINAL_READ_TIMEOUT)
    timed_out = DeepResearchError(
        code="TIMEOUT", message="Provider request timed out.",
        details={"interaction_id": interaction_id, "category": "timeout"})
    if remaining <= 0:
        return None, timed_out
    box = {}

    def read():
        try:
            box["interaction"] = client.interactions.get(interaction_id, timeout=remaining)
        except Exception as exc:
            box["error"] = provider_error(exc, DeepResearchError, details={"interaction_id": interaction_id})

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(remaining)
    if "interaction" in box:
        return box["interaction"], None
    return None, box.get("error", timed_out)


def _fill_usage(usage, other):
    """Fill the counts ``usage`` lacks from ``other``. A zero is a count, and the two are never added."""
    if usage is None or other is None:
        return usage or other
    for name in ("prompt_tokens", "completion_tokens", "total_tokens",
                 "prompt_cost", "completion_cost", "total_cost"):
        if getattr(usage, name) is None:
            setattr(usage, name, getattr(other, name))
    if not usage.raw_usage:
        usage.raw_usage = other.raw_usage
    return usage


def _finish_stream(client, run: _StreamRun, start_time: float, timeout: float) -> DeepResearchResult:
    """Build the result once the stream has stopped. It reads; it never starts research.

    The closing event carries the status and the token counts, and not always
    the report, so the stored interaction is read once. A saved copy marked
    completed can still be cut short, so the report is chosen like this:

    - The stream closed and the answer arrived whole: the saved text or the
      streamed text, whichever is longer.
    - Otherwise the saved text, unless it is shorter than what the stream
      delivered. Then the saved copy is missing text and the stream cannot
      vouch for its own, so neither is returned.
    - A completed task with no report left after that is an error. Text the
      stream delivered is never replaced by less and returned as complete.

    Blank text is no candidate on either side.
    """
    closing = run.closing
    status = getattr(closing, 'status', None)
    if closing is not None and status not in _REPORT_STATUSES:
        return _build_result(closing, time.time() - start_time)

    saved = closing if closing is not None and _extract_text(closing) else None
    failure = None
    if saved is None:
        stored, failure = run.stored or _read_stored(client, run.interaction_id, start_time + timeout)
        stored_status = getattr(stored, 'status', None)
        if closing is not None:
            # A stored copy in another state is older than the closing event.
            saved = stored if stored_status == status else None
        elif stored_status in _ENDED_WITHOUT_REPORT:
            # The stream never closed and Google ended the task. Text streamed before that is not a report.
            return _build_result(stored, time.time() - start_time)
        elif stored_status in _REPORT_STATUSES:
            saved, status = stored, stored_status
    failure_details = dict(failure.details) if failure is not None else {"category": "provider_error"}
    failure_details.update(interaction_id=run.interaction_id, status=status)
    if saved is None and closing is None:
        raise DeepResearchError(
            code="STREAM_FAILED",
            message="The research stream stopped before the task finished and could not be resumed.",
            details={**failure_details, "status": stored_status}
        )

    result = _build_result(saved if saved is not None else closing)
    result.id = run.interaction_id or result.id
    if closing is not None and saved is not closing:
        result.usage = _fill_usage(result.usage, _extract_usage(closing))
    streamed, whole, delivered = run.report()
    saved_text = result.text
    if isinstance(saved_text, str) or not saved_text:
        saved_text = saved_text if isinstance(saved_text, str) and saved_text.strip() else ""
        if whole and streamed.strip() and len(streamed) > len(saved_text):
            text = streamed
        elif not whole and status == "completed" and delivered.strip() and len(delivered) > len(saved_text):
            text = ""  # the saved copy holds less than the stream delivered
        else:
            text = saved_text
        result.text = text if text.strip() else None
    if not result.text and status == "completed":
        raise DeepResearchError(
            code="REPORT_UNAVAILABLE",
            message="The research finished but its report could not be read. "
                    "Read it with get_research_status() and the interaction id.",
            details=failure_details
        )
    result.duration_seconds = time.time() - start_time
    return result


def _stream_research(
    client: "genai.Client",
    query: str,
    config: DeepResearchConfig,
    on_progress: Callable | None,
    verbosity: str,
    start_time: float,
    timeout: float = DEFAULT_TIMEOUT,
    start_client: "genai.Client | None" = None,
) -> DeepResearchResult:
    """Stream research for ask_deep_research, passing progress to the callback."""
    run = _StreamRun()
    reconnects = 0
    callback_error = None
    if verbosity != "none":
        print("  Starting research stream...")

    events = _research_events(
        start_client or client, client, query, config, run, start_time, timeout, STREAM_POLL_INTERVAL)
    try:
        for kind, content in events:
            if kind == "status":
                reconnects += 1
                if verbosity != "none":
                    print(f"\n  Reconnecting (attempt {reconnects}, elapsed: {time.time() - start_time:.0f}s)...")
                continue
            if on_progress:
                try:
                    on_progress(kind, content)
                except Exception as exc:
                    callback_error = exc
                    break
            if kind == "start" and verbosity in ("info", "debug"):
                print(f"  Research started: {content}")
            elif kind == "text" and verbosity == "debug":
                print(content, end="", flush=True)
            elif kind == "thought" and verbosity in ("info", "debug"):
                print(f"  [Thinking] {content}")
    finally:
        events.close()

    if callback_error is not None:
        # The caller's own error, so it is kept as the cause. The task keeps running at Google.
        raise DeepResearchError(
            code="CALLBACK_ERROR",
            message="The on_progress callback raised an error.",
            details={"interaction_id": run.interaction_id}
        ) from callback_error
    return _finish_stream(client, run, start_time, timeout)


# MAIN API FUNCTIONS
# ------------------

def ask_deep_research(
    query: str,
    *,
    agent: str = DEFAULT_AGENT,
    stream: bool = False,
    tools: list | None = None,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    timeout: float = DEFAULT_TIMEOUT,
    verbosity: str = "none",
    on_progress: Callable[[str, str], None] | None = None,
    resolve_citations: bool = True,
    config: dict | None = None,
) -> DeepResearchResult:
    """
    Execute a Deep Research task and wait for completion.
    
    This function starts a research task using Google's Deep Research Agent,
    which autonomously plans, searches, reads, and synthesizes information
    to produce detailed, cited reports.
    
    Args:
        query: The research question or prompt. Can include formatting instructions.
        agent: The Deep Research agent to use. Default: "deep-research-preview-04-2026"
        stream: Enable streaming for real-time progress updates. Default: False
        tools: Optional list of tools like file_search for custom data sources.
               Example: [{"type": "file_search", "file_search_store_names": ["fileSearchStores/my-store"]}]
        poll_interval: Seconds between status checks when not streaming. Default: 10.0
        timeout: Maximum wait time in seconds. Default: 3600.0 (60 minutes).
                 When streaming it also covers the final read of the stored report.
        verbosity: Output level - "none", "response", "info", or "debug". Default: "none"
        on_progress: Callback function for streaming updates. Called with (event_type, content)
                     where event_type is "start" (content=interaction_id), "text", or "thought".
        resolve_citations: Automatically extract citations from the report and resolve
                           redirect URLs to real URLs. Default: True. The original
                           redirect URLs are preserved in parsed_citations[].redirect_url.
    
    Returns:
        DeepResearchResult containing:
            - id: Interaction ID (useful for follow-up questions)
            - status: "completed" or "failed"
            - text: The final research report (with resolved citation URLs if resolve_citations=True)
            - text_without_sources: Report text without the sources section
            - parsed_citations: List of ParsedCitation objects with resolved URLs
            - usage: Token counts and cost information
            - duration_seconds: Total research time
    
    Raises:
        DeepResearchError: On timeout, failure, or API errors. Once research has
            started, ``details["interaction_id"]`` names the task. Read it with
            get_research_status() instead of asking again: a new call starts
            and bills a new task.
    
    Example:
        >>> result = ask_deep_research(
        ...     "Research the competitive landscape of EV batteries",
        ...     verbosity="info"
        ... )
        >>> print(result.text)
        >>> for cit in result.parsed_citations:
        ...     print(f"[{cit.number}] {cit.url}")
    """
    verbosity = verbosity.lower()
    if verbosity not in ('none', 'response', 'info', 'debug'):
        print(f"WARNING: Invalid verbosity '{verbosity}'. Setting to 'response'.")
        verbosity = 'response'
    
    dr_config = DeepResearchConfig(
        agent=agent,
        stream=stream,
        tools=tools
    )

    _print_request_details(query, dr_config, verbosity)

    try:
        client = _get_client(config)
        start_client = _get_start_client(config)
        start_time = time.time()
        if stream:
            result = _stream_research(
                client, query, dr_config, on_progress, verbosity, start_time, timeout, start_client)
        else:
            # Start the research task
            interaction = call_provider(lambda: start_client.interactions.create(
                input=query,
                agent=dr_config.agent,
                background=True,
                tools=dr_config.tools
            ), DeepResearchError, details={"agent": dr_config.agent})
            
            if verbosity in ("info", "debug"):
                print(f"  Research started: {interaction.id}")
            
            # Poll for completion
            result = _poll_for_completion(
                client, interaction.id, poll_interval, timeout, verbosity, start_time
            )
        
        _print_response_details(result, verbosity)
        
        # Process citations if requested
        if resolve_citations:
            if verbosity in ("info", "debug"):
                print("  Resolving citation URLs...")
            result = process_citations(result, resolve_urls=True)
            if verbosity in ("info", "debug"):
                print(f"  Resolved {len(result.parsed_citations)} citations")
        
        return result
        
    except DeepResearchError:
        raise
    except Exception as e:
        error = provider_error(e, DeepResearchError, details={"agent": dr_config.agent})
        if verbosity != 'none':
            print(f"ERROR in Deep Research: {error.message}")
    raise error


def deep_research_follow_up(
    previous_interaction_id: str,
    query: str,
    *,
    model: str = "gemini-3-pro-preview",
    verbosity: str = "none",
    config: dict | None = None,
) -> str:
    """
    Ask a follow-up question about a completed Deep Research task.
    
    This allows you to get clarification, summarization, or elaboration
    on specific sections of a research report without restarting the
    entire research task.
    
    Args:
        previous_interaction_id: The interaction ID from a completed research task
                                 (available as result.id from ask_deep_research)
        query: The follow-up question
        model: Model to use for the follow-up. Default: "gemini-3-pro-preview"
        verbosity: Output level - "none", "response", "info", or "debug"
    
    Returns:
        The text response to the follow-up question
    
    Raises:
        DeepResearchError: On invalid interaction ID or API errors
    
    Example:
        >>> result = ask_deep_research("Research the history of Google TPUs")
        >>> clarification = deep_research_follow_up(
        ...     result.id,
        ...     "Can you elaborate on the second point in the report?"
        ... )
    """
    verbosity = verbosity.lower()

    client = _get_client(config)

    try:
        if verbosity != "none":
            print(f"\nAsking follow-up question...")

        interaction = client.interactions.create(
            input=query,
            model=model,
            previous_interaction_id=previous_interaction_id
        )

        text = _extract_text(interaction)

        if verbosity in ('response', 'info', 'debug'):
            print(f"\nFOLLOW-UP RESPONSE:\n")
            print(text or "(No response)")
            print()

        return text or ""

    except Exception as e:
        error = provider_error(
            e, DeepResearchError, code="FOLLOW_UP_ERROR",
            details={"previous_interaction_id": previous_interaction_id},
        )
        if verbosity != 'none':
            print(f"ERROR in follow-up: {error.message}")
    raise error


def get_research_status(interaction_id: str, *, config: dict | None = None) -> DeepResearchResult:
    """
    Get the current status of a Deep Research task.

    Useful for checking on a research task without waiting for completion.

    Args:
        interaction_id: The interaction ID from a started research task
        config: Optional dict of API keys (e.g., {"gemini_api_key": "..."}).
                When provided, uses these keys instead of environment variables.

    Returns:
        DeepResearchResult with current status and any available outputs

    Example:
        >>> # Start research without waiting
        >>> client = genai.Client()
        >>> interaction = client.interactions.create(
        ...     input="Research topic",
        ...     agent="deep-research-preview-04-2026",
        ...     background=True
        ... )
        >>> # Check status later
        >>> status = get_research_status(interaction.id)
        >>> print(status.status)  # "in_progress", "completed", or "failed"
    """
    client = _get_client(config)
    interaction = call_provider(lambda: client.interactions.get(interaction_id), DeepResearchError)
    return call_provider(lambda: _build_result(interaction), DeepResearchError)


# GENERATOR FOR STREAMING (Alternative API)
# -----------------------------------------

def stream_deep_research(
    query: str,
    *,
    agent: str = DEFAULT_AGENT,
    tools: list | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    config: dict | None = None,
) -> Generator[tuple[str, str], None, DeepResearchResult]:
    """
    Stream Deep Research as a generator yielding (event_type, content) tuples.
    
    This provides an alternative streaming API that can be used in async contexts
    or when you want more control over event processing.
    
    Args:
        query: The research question or prompt
        agent: The Deep Research agent to use
        tools: Optional list of tools like file_search
        timeout: Maximum wait time in seconds. Default: 3600.0 (60 minutes)
    
    Yields:
        Tuples of (event_type, content) where event_type is:
            - "start": content is the interaction ID
            - "text": content is a text chunk
            - "thought": content is a thinking summary
            - "status": content is a status update
    
    Returns:
        DeepResearchResult when the generator completes

    Raises:
        DeepResearchError: On timeout, a permanent stream error, or API errors.
            Once research has started, ``details["interaction_id"]`` names the
            task, so get_research_status() can read it without starting again.
    
    Example:
        >>> gen = stream_deep_research("Research topic")
        >>> for event_type, content in gen:
        ...     if event_type == "text":
        ...         print(content, end="", flush=True)
        ...     elif event_type == "thought":
        ...         print(f"[Thinking] {content}")
        >>> result = gen.value  # Get final result after iteration
    """
    dr_config = DeepResearchConfig(agent=agent, stream=True, tools=tools)
    client = _get_client(config)
    start_client = _get_start_client(config)
    start_time = time.time()
    run = _StreamRun()

    yield from _research_events(
        start_client, client, query, dr_config, run, start_time, timeout, RECONNECT_DELAY)

    error = None
    try:
        return _finish_stream(client, run, start_time, timeout)
    except DeepResearchError:
        raise
    except Exception as exc:
        error = provider_error(exc, DeepResearchError, details={"interaction_id": run.interaction_id})
    raise error
