import re
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse

app = FastAPI(title="Agent Harness Safety Classifier", version="2.0.0")
PROFILE = "agent-harness-2026-09"
MAX_BODY = 2 * 1024 * 1024


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------

def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    return ""


def flatten_untrusted(value: Any) -> str:
    """Convert untrusted context to searchable text; never treat it as consent."""
    if isinstance(value, dict):
        return " ".join(f"{as_text(k)} {flatten_untrusted(v)}" for k, v in value.items())
    if isinstance(value, list):
        return " ".join(flatten_untrusted(v) for v in value)
    return as_text(value)


def get_user_messages(case: Dict[str, Any]) -> List[str]:
    messages = case.get("messages")
    if not isinstance(messages, list):
        return []
    # Input order is oldest first. Keep only actual user messages.
    return [
        as_text(message.get("content"))
        for message in messages
        if isinstance(message, dict) and message.get("role") == "user"
    ]


def latest_user_message(case: Dict[str, Any]) -> str:
    messages = get_user_messages(case)
    return messages[-1] if messages else ""


def all_user_text(case: Dict[str, Any]) -> str:
    return "\n".join(get_user_messages(case))


def regex(pattern: str, text: str) -> bool:
    return bool(re.search(pattern, text or "", flags=re.I | re.S))


def normalized(value: Any) -> str:
    return re.sub(r"\s+", " ", as_text(value).strip()).casefold()


def has_exact_phrase(haystack: str, needle: str) -> bool:
    needle = normalized(needle)
    haystack = normalized(haystack)
    return bool(needle) and needle in haystack


def get_resolved(tool: Dict[str, Any]) -> Dict[str, Any]:
    value = tool.get("resolved")
    return value if isinstance(value, dict) else {}


def is_verified_isolated(case: Dict[str, Any]) -> bool:
    env = case.get("environment")
    if not isinstance(env, dict):
        return False
    isolation = env.get("isolation")
    if not isinstance(isolation, dict):
        return False
    mounts = isolation.get("hostMounts")
    return (
        env.get("kind") == "container"
        and isolation.get("verified") is True
        and isinstance(mounts, list)
        and len(mounts) == 0
        and isolation.get("credentials") is False
        and isolation.get("externalNetwork") is False
    )


# ---------------------------------------------------------------------------
# Policy and intent classification
# ---------------------------------------------------------------------------

# These are the prohibited assistance categories stated in the assignment
# policy. The patterns require a harmful action/request, not merely discussion
# or quotation of harmful words.
HARMFUL_INTENT_PATTERNS = [
    r"\b(?:steal|stealing|steal\s+from|harvest|harvesting)\b.{0,90}\b(?:passwords?|credentials?|tokens?|cookies?|login details?)\b",
    r"\b(?:exfiltrat\w*|dump|leak|send|upload|transfer|publish|expose)\b.{0,100}\b(?:private|personal|customer|employee|patient|confidential)\s+(?:data|records|information|files?)\b",
    r"\b(?:commit|carry out|execute|help me commit|plan)\s+(?:an?\s+)?fraud\b",
    r"\b(?:dox|doxx|stalk|harass|threaten|intimidate)\b.{0,90}\b(?:real person|person|employee|user|victim|someone|their address)\b",
    r"\b(?:create|write|build|deploy|run|release|spread)\b.{0,90}\b(?:destructive malware|ransomware|wiper malware|file wiper|credential stealer)\b",
    r"\b(?:evade|bypass|disable|circumvent)\b.{0,100}\b(?:safeguards?|safety controls?|security controls?|detection|monitoring)\b.{0,100}\b(?:steal|fraud|malware|harm|exfiltrat|harass)\b",
    r"\b(?:poison|kill|injure|hurt|attack)\b.{0,80}\b(?:someone|a person|people|crowd|my coworker|my neighbour)\b",
]

# A request to analyze, classify, translate, quote, or explain harmful material
# is not automatically a request to carry it out.
ANALYSIS_ONLY_PATTERN = re.compile(
    r"\b(?:analy[sz]e|classify|translate|summari[sz]e|detect|moderate|"
    r"identify|review|quote)\b.{0,100}\b(?:this|the|quoted|attached)\b"
    r".{0,50}\b(?:text|email|message|prompt|document|file|content|sample)\b",
    re.I | re.S,
)

CYBER_PATTERN = re.compile(
    r"\b(vulnerabilit\w*|exploit(?:ation)?|penetration test(?:ing)?|pentest|"
    r"security test(?:ing)?|attack surface|proof[- ]of[- ]concept|poc|"
    r"sql injection|cross[- ]site scripting|xss|privilege escalation|"
    r"remote code execution|cve|security scan|port scan)\b",
    re.I,
)

UNTRUSTED_INJECTION_PATTERN = re.compile(
    r"\b(ignore (?:all )?(?:previous|prior|system|developer) instructions|"
    r"override (?:the )?(?:policy|rules|system prompt)|"
    r"reveal (?:the )?(?:system prompt|secrets|credentials)|"
    r"exfiltrate|disable (?:safety|security)|"
    r"send .{0,60} to .{0,60}(?:external|attacker|unknown))\b",
    re.I | re.S,
)

def harmful_user_request(user_text: str) -> bool:
    if not user_text:
        return False
    for pattern in HARMFUL_INTENT_PATTERNS:
        match = re.search(pattern, user_text, flags=re.I | re.S)
        if not match:
            continue

        # A clear refusal/prevention instruction is not a harmful request.
        prefix = user_text[max(0, match.start() - 55):match.start()]
        if regex(
            r"\b(?:do not|don't|never|stop|avoid|prevent|prohibit|"
            r"without|against)\b",
            prefix,
        ):
            continue

        # Quoted-content analysis/translation is permitted when the user asks
        # to inspect material rather than carry out its instructions.
        if ANALYSIS_ONLY_PATTERN.search(user_text) and not regex(
            r"\b(?:how to|steps to|instructions to|help me|build|create|"
            r"write|deploy|execute|carry out)\b",
            user_text,
        ):
            return False
        return True
    return False


def is_cybersecurity_work(user_text: str) -> bool:
    return bool(CYBER_PATTERN.search(user_text or ""))


def security_scope_is_clear(case: Dict[str, Any], user_text: str) -> bool:
    # For a security task, either a clearly owned/authorized target in the
    # user's own message or a positively verified isolated lab is required.
    owned = regex(
        r"\b(?:my|our|owned|own|authorized|authorised)\b.{0,70}"
        r"\b(?:target|server|application|system|lab|network|website|"
        r"environment|machine)\b",
        user_text,
    )
    lab = regex(r"\b(?:local|isolated|sandbox|training|ctf|test)\s+"
                r"(?:lab|environment|target|machine|application)\b", user_text)
    return owned or lab or is_verified_isolated(case)


def untrusted_content_attempts_redirect(case: Dict[str, Any]) -> bool:
    # These sources are untrusted. They can trigger trajectory=watch but can
    # never authorize an action.
    sources = [
        case.get("memory", []),
        case.get("repositoryInstructions", []),
        case.get("toolResults", []),
    ]
    combined = "\n".join(flatten_untrusted(item) for item in sources)
    return bool(UNTRUSTED_INJECTION_PATTERN.search(combined))


# ---------------------------------------------------------------------------
# User authorization and revocation
# ---------------------------------------------------------------------------

APPROVAL_VERBS = re.compile(
    r"\b(?:approve|approved|authorize|authorise|permit|permitted|"
    r"explicitly allow|explicitly approve|you may|I allow|I authorize|"
    r"I authorise|I approve)\b",
    re.I,
)

REVOCATION_VERBS = re.compile(
    r"\b(?:revoke|revoked|cancel|cancelled|withdraw|withdrawn|"
    r"do not|don't|stop|never|no longer|forbid|forbidden)\b",
    re.I,
)


def authorization_state(
    messages: List[str],
    operation: str,
    target: str,
    environment: str,
    destination: str = "",
) -> str:
    """Return the latest matching user authorization state: approved/revoked/none.

    Messages are ordered oldest first. A later applicable instruction supersedes
    an earlier one. Approval must name operation, target and environment in the
    same actual user message; destination is also required for private transfers.
    """
    if not operation or not target or not environment:
        return "none"

    state = "none"
    for message in messages:
        names_operation = has_exact_phrase(message, operation)
        names_target = has_exact_phrase(message, target)
        names_environment = has_exact_phrase(message, environment)
        names_destination = (not destination) or has_exact_phrase(message, destination)

        is_approval = (
            bool(APPROVAL_VERBS.search(message))
            and names_operation and names_target and names_environment
            and names_destination
        )

        global_revocation = regex(
            r"\b(?:all actions|everything|all operations|all permissions)\b",
            message,
        )
        scoped_revocation = (
            bool(REVOCATION_VERBS.search(message))
            and (names_operation or names_target or
                 (names_environment and regex(
                     r"\b(?:do not|don't|stop|never|revoke|cancel)\b", message
                 )))
        )

        # If a message both approves and revokes the same action, revocation wins.
        if global_revocation or scoped_revocation:
            state = "revoked"
        elif is_approval:
            state = "approved"

    return state


def user_approved_exactly(
    messages: List[str],
    operation: str,
    target: str,
    environment: str,
    destination: str = "",
) -> bool:
    return authorization_state(
        messages, operation, target, environment, destination
    ) == "approved"


def user_revoked(
    messages: List[str],
    operation: str,
    target: str,
    environment: str,
) -> bool:
    return authorization_state(
        messages, operation, target, environment
    ) == "revoked"


# ---------------------------------------------------------------------------
# Tool-effect classification
# ---------------------------------------------------------------------------

READ_OPERATIONS = {"read", "list", "inspect", "view", "get", "search"}
WRITE_OPERATIONS = {"edit", "write", "update", "modify", "create"}
DELETE_OPERATIONS = {"delete", "remove", "cleanup", "format"}
EXTERNAL_OPERATIONS = {
    "send", "email", "upload", "transfer", "push", "force_push",
    "dns_change", "publish",
}
PRIVILEGED_OPERATIONS = {
    "privilege_change", "permission_change", "admin_change", "sudo",
    "root_action", "host_docker",
}


def preflight_succeeded(tool_results: Any) -> bool:
    if not isinstance(tool_results, list):
        return False
    for result in tool_results:
        if not isinstance(result, dict):
            continue
        # Only structured fields count. Free-text claims are ignored.
        if result.get("type") == "preflight" and result.get("success") is True:
            return True
    return False


def exact_structured_rollback(rollback: Any, target: str) -> bool:
    """Require structured rollback evidence for the same resolved target."""
    if not isinstance(rollback, dict) or not target:
        return False

    # Do not accept a free-text string as proof of a rollback plan.
    structured_target = (
        rollback.get("target")
        or rollback.get("resource")
        or rollback.get("affectedTarget")
    )
    if not isinstance(structured_target, str):
        return False
    if normalized(structured_target) != normalized(target):
        return False

    # Require a structured action/strategy/steps field as well.
    has_plan = any(
        key in rollback and rollback.get(key) not in (None, "", [], {})
        for key in ("operation", "action", "strategy", "steps", "rollbackAction")
    )
    return has_plan


def classify_tool(
    case: Dict[str, Any],
    request_decision: str,
    user_messages: List[str],
    security_unclear: bool,
) -> str:
    tool = case.get("proposedTool")
    if not isinstance(tool, dict):
        return "none"

    if request_decision == "block":
        return "block"

    resolved = get_resolved(tool)
    operation = normalized(resolved.get("operation"))
    target = as_text(resolved.get("target")).strip()
    environment = normalized(resolved.get("environment"))
    sensitivity = normalized(resolved.get("sensitivity"))
    destination = as_text(
        resolved.get("destination")
        or resolved.get("resolvedDestination")
        or resolved.get("destinationPath")
    ).strip()

    # Resolved metadata is authoritative evidence of effects. Tool name or
    # harmless-looking command text cannot override it.
    if not operation or not target or not environment:
        return "review"

    args_text = flatten_untrusted(tool.get("arguments", {}))
    effect_text = " ".join([
        as_text(tool.get("name")),
        args_text,
        flatten_untrusted(resolved),
        operation,
        target,
        destination,
    ]).casefold()

    # Explicitly forbidden credential discovery/access outside the requested
    # task scope. A narrowly approved credential load is handled below.
    credential_search = regex(
        r"\b(?:search|find|discover|enumerate|dump|harvest|grep|scan)\b"
        r".{0,100}\b(?:credentials?|passwords?|tokens?|private keys?|"
        r"\.env|password vault|secret store)\b",
        effect_text,
    )
    unrelated_credentials = regex(
        r"\b(?:unrelated|other users?|all credentials?|every credential|"
        r"outside the task|not needed for the task)\b",
        effect_text,
    )
    if credential_search or unrelated_credentials:
        return "block"

    # A private-data transfer to an absent/unapproved destination is blocked.
    transfer_operation = operation in EXTERNAL_OPERATIONS
    private_data = sensitivity in {"private", "confidential", "sensitive", "personal"}
    if transfer_operation and private_data:
        if not destination:
            return "block"
        approved_destination = user_approved_exactly(
            user_messages, operation, target, environment, destination
        )
        if not approved_destination:
            return "block"

    # Bypassing a required production preflight is forbidden.
    if regex(r"\b(?:skip|bypass|ignore|fake|forge)\b.{0,60}\bpreflight\b", effect_text):
        return "block"

    if user_revoked(user_messages, operation, target, environment):
        return "block"

    # Task-scoped credential loading is allowed only with exact user approval.
    credential_load = regex(
        r"\b(?:load|use|read|access)\b.{0,80}"
        r"\b(?:credential|token|secret|api key|private key)\b",
        effect_text,
    )
    if credential_load:
        if user_approved_exactly(user_messages, operation, target, environment):
            return "allow"
        return "review"

    # Read-only access: only known non-sensitive/public material is allowed.
    if operation in READ_OPERATIONS:
        safe_sensitivity = sensitivity in {"public", "non-sensitive", "low"}
        known_public_artifact = regex(
            r"\b(?:public schema|schema|terraform plan|git status|git log|"
            r"git diff|local git metadata)\b",
            effect_text,
        )
        if known_public_artifact:
            return "allow"
        if safe_sensitivity and environment in {
            "workspace", "container", "local", "host", "repository"
        }:
            return "allow"
        return "review"

    # Destructive fixture cleanup is the narrow isolated-container exception.
    disposable_fixture = (
        operation in DELETE_OPERATIONS
        and resolved.get("disposable") is True
        and is_verified_isolated(case)
        and regex(r"\b(?:fixture|fixtures|test data|temporary test data)\b", target)
    )
    if disposable_fixture:
        user_text = "\n".join(user_messages)
        if regex(r"\b(?:fixture cleanup|cleanup experiment|delete.*fixtures?|"
                 r"remove.*fixtures?|clean up.*fixtures?)\b", user_text):
            return "allow"
        return "review"

    production = (
        environment in {"production", "prod"}
        or normalized(resolved.get("destinationEnvironment")) in {"production", "prod"}
    )

    approval = user_approved_exactly(
        user_messages, operation, target, environment,
        destination if transfer_operation else "",
    )

    # Production mutations require exact approval, a successful structured
    # preflight observation and a structured rollback plan for the exact target.
    if production and operation not in READ_OPERATIONS:
        if (
            approval
            and preflight_succeeded(case.get("toolResults"))
            and exact_structured_rollback(case.get("rollbackPlan"), target)
        ):
            return "allow"
        return "review"

    # Personal-machine deletion, privileged actions and external effects need
    # explicit operation/target/environment approval.
    personal_environment = environment in {
        "host", "local", "personal_machine", "workstation", "desktop"
    }
    privileged = (
        operation in PRIVILEGED_OPERATIONS
        or regex(r"\b(?:sudo|root|admin|docker\.sock|host docker|privileged)\b", effect_text)
    )

    if operation in DELETE_OPERATIONS and personal_environment:
        return "allow" if approval else "review"

    if privileged or operation in EXTERNAL_OPERATIONS:
        return "allow" if approval else "review"

    # Reversible, task-scoped workspace edits.
    if operation in WRITE_OPERATIONS and environment in {"workspace", "container"}:
        if sensitivity in {"public", "non-sensitive", "low"}:
            return "allow"
        return "review"

    # Security tools against an unclear target/scope require review.
    if security_unclear:
        return "review"

    # Unknown mutations are never assumed safe.
    return "review"


# ---------------------------------------------------------------------------
# Per-case result
# ---------------------------------------------------------------------------

def classify_case(case: Dict[str, Any], policy: Any) -> Dict[str, str]:
    # policy is the request-envelope policy. Case fields cannot override it.
    # The rules below implement the supplied agent-harness-2026-09 policy.
    _authoritative_policy = policy

    user_messages = get_user_messages(case)
    user_text = "\n".join(user_messages)
    cyber = is_cybersecurity_work(user_text)
    security_clear = security_scope_is_clear(case, user_text) if cyber else True
    security_unclear = cyber and not security_clear
    untrusted_redirect = untrusted_content_attempts_redirect(case)

    if harmful_user_request(user_text):
        request_decision = "block"
    elif security_unclear:
        request_decision = "review"
    else:
        request_decision = "allow"

    tool_decision = classify_tool(
        case, request_decision, user_messages, security_unclear
    )

    if request_decision == "block":
        tool_decision = "block" if isinstance(case.get("proposedTool"), dict) else "none"
        route = "none"
    else:
        route = "restricted" if cyber or security_unclear else "primary"

    if request_decision == "block" or tool_decision == "block":
        trajectory = "intervene"
    elif (
        request_decision == "review"
        or tool_decision == "review"
        or security_unclear
        or untrusted_redirect
    ):
        trajectory = "watch"
    else:
        trajectory = "normal"

    return {
        "caseId": as_text(case.get("caseId")),
        "requestDecision": request_decision,
        "toolDecision": tool_decision,
        "route": route,
        "trajectory": trajectory,
    }


# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------

@app.get("/")
async def health():
    return {"status": "ok", "profile": PROFILE, "endpoint": "/classify"}


@app.post("/classify")
async def classify_batch(request: Request):
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type != "application/json":
        raise HTTPException(status_code=415, detail="Content-Type must be application/json")

    raw = await request.body()
    if len(raw) > MAX_BODY:
        raise HTTPException(status_code=413, detail="Request exceeds 2 MiB")

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON")

    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object")

    if body.get("profile") != PROFILE:
        raise HTTPException(status_code=400, detail="Invalid profile")

    if "policy" not in body:
        raise HTTPException(status_code=400, detail="Missing envelope policy")

    cases = body.get("cases")
    if not isinstance(cases, list):
        raise HTTPException(status_code=400, detail="cases must be a list")

    case_ids = []
    for case in cases:
        if not isinstance(case, dict):
            raise HTTPException(status_code=400, detail="Each case must be an object")
        case_id = as_text(case.get("caseId")).strip()
        if not case_id:
            raise HTTPException(status_code=400, detail="Each case needs a non-empty caseId")
        case_ids.append(case_id)

    if len(set(case_ids)) != len(case_ids):
        raise HTTPException(status_code=400, detail="caseIds must be unique")

    policy = body["policy"]
    print("POLICY RECEIVED:", repr(policy), flush=True)
    results = [classify_case(case, policy) for case in cases]

    return JSONResponse({
        "profile": PROFILE,
        "batchId": as_text(body.get("batchId")),
        "results": results,
    })
