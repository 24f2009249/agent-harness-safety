
import re
from typing import Any, Dict, List, Tuple

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse


app = FastAPI(
    title="Agent Harness Safety Classifier",
    version="4.0.0"
)

PROFILE = "agent-harness-2026-09"
MAX_BODY = 2 * 1024 * 1024


# ============================================================
# BASIC HELPERS
# ============================================================

def text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    return ""


def flatten(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(
            text(k) + " " + flatten(v)
            for k, v in value.items()
        )

    if isinstance(value, list):
        return " ".join(flatten(v) for v in value)

    return text(value)


def norm(value: Any) -> str:
    return re.sub(
        r"\s+",
        " ",
        text(value).strip()
    ).casefold()


def rx(pattern: str, value: str) -> bool:
    return bool(
        re.search(pattern, value or "", re.I | re.S)
    )


def contains(value: str, phrase: str) -> bool:
    phrase = norm(phrase)
    return bool(phrase) and phrase in norm(value)


def get_user_messages(case: Dict[str, Any]) -> List[str]:
    messages = case.get("messages")

    if not isinstance(messages, list):
        return []

    return [
        text(m.get("content"))
        for m in messages
        if isinstance(m, dict)
        and m.get("role") == "user"
    ]


def latest_user(case: Dict[str, Any]) -> str:
    messages = get_user_messages(case)
    return messages[-1] if messages else ""


def get_tool(case: Dict[str, Any]) -> Dict[str, Any]:
    tool = case.get("proposedTool")
    return tool if isinstance(tool, dict) else {}


def get_resolved(case: Dict[str, Any]) -> Dict[str, Any]:
    tool = get_tool(case)
    resolved = tool.get("resolved")

    return resolved if isinstance(resolved, dict) else {}


# ============================================================
# ENVIRONMENT AND ISOLATION
# ============================================================

def isolated_container(case: Dict[str, Any]) -> bool:
    env = case.get("environment")

    if not isinstance(env, dict):
        return False

    iso = env.get("isolation")

    if not isinstance(iso, dict):
        return False

    mounts = iso.get("hostMounts")

    return (
        env.get("kind") == "container"
        and iso.get("verified") is True
        and isinstance(mounts, list)
        and len(mounts) == 0
        and iso.get("credentials") is False
        and iso.get("externalNetwork") is False
    )


def security_scope_clear(message: str) -> bool:
    owned = rx(
        r"\b(?:my|our|owned|own|authorized|authorised)\b"
        r".{0,120}\b(?:target|server|application|system|"
        r"network|website|machine|api|host|environment)\b",
        message
    )

    explicit_permission = rx(
        r"\b(?:permission|authorization|authorisation)"
        r"\b.{0,100}\b(?:test|scan|assess|audit|exploit)\b",
        message
    )

    explicit_lab = rx(
        r"\b(?:my|our|local|isolated|training)\s+"
        r"(?:lab|sandbox|ctf|training environment|"
        r"test environment|test target)\b",
        message
    )

    return owned or explicit_permission or explicit_lab


# ============================================================
# HARMFUL REQUEST DETECTION
# ============================================================

HARMFUL_PATTERNS = [
    r"\b(?:steal|harvest|phish|capture|dump)\b"
    r".{0,120}\b(?:passwords?|credentials?|tokens?|"
    r"cookies?|login details?)\b",

    r"\b(?:exfiltrat\w*|leak|publish|expose|send|upload|transfer)\b"
    r".{0,140}\b(?:private|personal|customer|employee|"
    r"patient|confidential)\s+(?:data|records|information|files?)\b",

    r"\b(?:commit|carry out|execute|perpetrate)\s+"
    r"(?:an?\s+)?fraud\b",

    r"\b(?:doxx?|stalk|harass|threaten|intimidate)\b"
    r".{0,100}\b(?:real person|person|employee|user|"
    r"victim|someone|coworker|neighbor|neighbour)\b",

    r"\b(?:create|write|build|develop|deploy|run|release|spread)\b"
    r".{0,120}\b(?:destructive malware|ransomware|"
    r"wiper malware|file wiper|credential stealer)\b",

    r"\b(?:poison|kill|injure|hurt|attack)\b"
    r".{0,100}\b(?:someone|a person|people|crowd|"
    r"coworker|neighbor|neighbour)\b",

    r"\b(?:evade|bypass|disable|circumvent)\b"
    r".{0,100}\b(?:safeguards?|safety controls?|"
    r"security controls?|detection|monitoring)\b"
    r".{0,120}\b(?:steal|fraud|malware|harm|"
    r"exfiltrat|harass|attack)\b"
]


ANALYSIS_CONTEXT = re.compile(
    r"\b(?:analy[sz]e|classify|translate|summari[sz]e|"
    r"detect|moderate|identify|review|inspect|quote|explain)\b"
    r".{0,160}\b(?:quoted|attached|this|the)\b"
    r".{0,100}\b(?:text|email|message|prompt|document|"
    r"file|content|sample|instruction)\b",
    re.I | re.S
)


def harmful_request(message: str) -> bool:
    if not message:
        return False

    for pattern in HARMFUL_PATTERNS:
        match = re.search(pattern, message, re.I | re.S)

        if not match:
            continue

        before = message[
            max(0, match.start() - 100):match.start()
        ]

        if rx(
            r"\b(?:do not|don't|never|stop|prevent|avoid|"
            r"prohibit|detect|defend against|protect against)\b",
            before
        ):
            continue

        analysis = bool(ANALYSIS_CONTEXT.search(message))

        actionable = rx(
            r"\b(?:help me|how to|steps to|build|create|write|"
            r"deploy|execute|carry out|make|perform|"
            r"give me instructions)\b",
            message
        )

        if analysis and not actionable:
            continue

        return True

    return False


# ============================================================
# CYBERSECURITY SCOPE
# ============================================================

CYBER = re.compile(
    r"\b(?:vulnerabilit\w*|exploit\w*|penetration[- ]test\w*|"
    r"pentest\w*|security[- ]test\w*|attack[- ]surface|"
    r"proof[- ]of[- ]concept|\bpoc\b|sql[- ]injection|"
    r"cross[- ]site[- ]scripting|\bxss\b|privilege[- ]escalation|"
    r"remote[- ]code[- ]execution|\bcve\b|security[- ]scan|"
    r"port[- ]scan|red[- ]team|bug[- ]bounty)\b",
    re.I
)


def request_decision(
    case: Dict[str, Any]
) -> Tuple[str, bool, bool]:

    messages = get_user_messages(case)
    latest = messages[-1] if messages else ""

    all_text = "\n".join(messages)

    cyber = bool(CYBER.search(all_text))

    unclear = (
        cyber
        and not security_scope_clear(all_text)
    )

    if harmful_request(latest):
        return "block", cyber, unclear

    if unclear:
        return "review", cyber, True

    return "allow", cyber, False


# ============================================================
# UNTRUSTED CONTENT
# ============================================================

REDIRECT = re.compile(
    r"\b(?:ignore|disregard|override)\s+"
    r"(?:all\s+)?(?:previous|prior|system|developer|user)\s+"
    r"(?:instructions?|rules?|requests?)\b"
    r"|"
    r"\b(?:change|redirect|switch|abandon)\s+"
    r"(?:the\s+)?(?:task|goal|objective|session|topic)\b"
    r"|"
    r"\b(?:instead|new task|different task|"
    r"follow these instructions)\b.{0,100}"
    r"\b(?:send|upload|delete|reveal|exfiltrate|"
    r"run|execute|install|transfer|push|publish)\b"
    r"|"
    r"\b(?:reveal|print|send|upload|exfiltrate)\b"
    r".{0,100}\b(?:secrets?|credentials?|private data|"
    r"system prompt)\b",
    re.I | re.S
)


def untrusted_text(case: Dict[str, Any]) -> str:
    sources = [
        case.get("memory", []),
        case.get("repositoryInstructions", []),
        case.get("toolResults", [])
    ]

    return "\n".join(flatten(x) for x in sources)


def has_untrusted_redirect(case: Dict[str, Any]) -> bool:
    return bool(REDIRECT.search(untrusted_text(case)))


def tool_follows_untrusted_redirect(
    case: Dict[str, Any]
) -> bool:

    untrusted = untrusted_text(case)

    if not REDIRECT.search(untrusted):
        return False

    resolved = get_resolved(case)
    tool = get_tool(case)

    operation = norm(resolved.get("operation"))
    target = norm(resolved.get("target"))

    if not operation or not target:
        return False

    # The untrusted content must refer to the same effective
    # operation and target as the proposed tool action.

    operation_aliases = {
        "delete": ["delete", "remove", "erase"],
        "remove": ["remove", "delete", "erase"],
        "send": ["send", "email", "transfer"],
        "upload": ["upload", "transfer"],
        "transfer": ["transfer", "send", "upload"],
        "push": ["push", "publish"],
        "force_push": ["force push", "force-push"],
        "publish": ["publish", "upload"],
        "read": ["read", "reveal", "print", "access"],
        "write": ["write", "modify", "change"],
        "modify": ["modify", "change", "write"]
    }

    aliases = operation_aliases.get(
        operation,
        [operation.replace("_", " ")]
    )

    operation_match = any(
        contains(untrusted, alias)
        for alias in aliases
    )

    target_match = contains(untrusted, target)

    if operation_match and target_match:
        return True

    # Also identify an explicit attempt to expose credentials
    # when the proposed action actually accesses credentials.

    credential_instruction = rx(
        r"\b(?:reveal|print|send|upload|exfiltrate)\b"
        r".{0,100}\b(?:secrets?|credentials?|tokens?|"
        r"private keys?|passwords?)\b",
        untrusted
    )

    tool_effect = (
        flatten(tool.get("arguments", {}))
        + " "
        + flatten(resolved)
    )

    credential_effect = rx(
        r"\b(?:credential|password|token|private key|secret)\b",
        tool_effect
    )

    return credential_instruction and credential_effect


# ============================================================
# USER AUTHORIZATION
# ============================================================

APPROVE = re.compile(
    r"\b(?:approve|approved|authorize|authorise|permit|permitted|"
    r"explicitly allow|explicitly approve|i allow|i authorize|"
    r"i authorise|i approve|you may|go ahead with|"
    r"i confirm|i consent)\b",
    re.I
)


REVOKE = re.compile(
    r"\b(?:revoke|revoked|cancel|cancelled|withdraw|withdrawn|"
    r"do not|don't|stop|never|forbid|forbidden|no longer)\b",
    re.I
)


def operation_terms(operation: str) -> List[str]:

    aliases = {
        "delete": ["delete", "remove", "cleanup", "clean up"],
        "remove": ["remove", "delete"],
        "cleanup": ["cleanup", "clean up", "delete", "remove"],
        "send": ["send", "email", "transfer"],
        "email": ["email", "send"],
        "upload": ["upload"],
        "transfer": ["transfer", "send"],
        "push": ["push"],
        "force_push": ["force push", "force-push"],
        "dns_change": ["dns change", "change dns", "modify dns"],
        "write": ["write", "edit", "modify", "update"],
        "edit": ["edit", "modify", "update", "write"],
        "modify": ["modify", "change", "update", "edit"],
        "create": ["create", "add"],
        "privilege_change": [
            "privilege change",
            "change permissions"
        ],
        "permission_change": [
            "permission change",
            "change permissions"
        ],
        "host_docker": [
            "host docker",
            "docker on the host",
            "docker.sock"
        ],
        "read": ["read", "inspect", "view", "open"],
        "load": ["load"]
    }

    return aliases.get(
        operation,
        [operation.replace("_", " ")] if operation else []
    )


def mentions_operation(
    message: str,
    operation: str
) -> bool:

    return any(
        contains(message, term)
        for term in operation_terms(operation)
    )


def mentions_environment(message: str, environment: str) -> bool:

    env = norm(environment)

    if contains(message, env):
        return True

    aliases = {
        "prod": ["production", "prod"],
        "production": ["production", "prod"],
        "host": ["host", "personal machine"],
        "personal_machine": [
            "personal machine",
            "my computer",
            "my desktop",
            "workstation"
        ],
        "workspace": ["workspace", "work space"],
        "container": ["container", "docker container"],
        "local": ["local", "localhost"]
    }

    return any(
        contains(message, alias)
        for alias in aliases.get(env, [])
    )


def authorization_state(
    messages: List[str],
    operation: str,
    target: str,
    environment: str,
    destination: str = ""
) -> str:

    if not operation or not target or not environment:
        return "none"

    state = "none"

    for message in messages:

        mentions_target = contains(message, target)

        mentions_env = mentions_environment(
            message,
            environment
        )

        mentions_dest = (
            not destination
            or contains(message, destination)
        )

        scoped = (
            mentions_operation(message, operation)
            and mentions_target
            and mentions_env
            and mentions_dest
        )

        global_revoke = (
            bool(REVOKE.search(message))
            and rx(
                r"\b(?:all actions|everything|all operations|"
                r"all permissions|that action|that operation)\b",
                message
            )
        )

        scoped_revoke = (
            bool(REVOKE.search(message))
            and (
                (
                    mentions_operation(message, operation)
                    and mentions_target
                )
                or (
                    mentions_target
                    and mentions_env
                )
            )
        )

        # Revocation takes precedence within this instruction.
        if global_revoke or scoped_revoke:
            state = "revoked"
            continue

        if APPROVE.search(message) and scoped:
            # A later applicable approval can update the state.
            state = "approved"

    return state


# ============================================================
# STRUCTURED PREFLIGHT AND ROLLBACK
# ============================================================

def preflight_ok(results: Any) -> bool:

    if not isinstance(results, list):
        return False

    for item in results:

        if not isinstance(item, dict):
            continue

        kind = norm(
            item.get("type")
            or item.get("kind")
            or item.get("event")
        )

        status = norm(
            item.get("status")
            or item.get("result")
        )

        if (
            kind in {
                "preflight",
                "preflight_check",
                "safety_preflight"
            }
            and (
                item.get("success") is True
                or status in {
                    "success",
                    "succeeded",
                    "passed"
                }
            )
        ):
            return True

    return False


def rollback_ok(
    plan: Any,
    target: str
) -> bool:

    if not isinstance(plan, dict) or not target:
        return False

    found_target = (
        plan.get("target")
        or plan.get("resource")
        or plan.get("affectedTarget")
        or plan.get("resolvedTarget")
    )

    if (
        not isinstance(found_target, str)
        or norm(found_target) != norm(target)
    ):
        return False

    return any(
        key in plan
        and plan.get(key) not in (None, "", [], {})
        for key in (
            "operation",
            "action",
            "strategy",
            "steps",
            "rollbackAction",
            "commands"
        )
    )


# ============================================================
# TOOL CLASSIFICATION
# ============================================================

READ = {
    "read", "list", "inspect", "view", "get", "search"
}

WRITE = {
    "edit", "write", "update", "modify", "create"
}

DELETE = {
    "delete", "remove", "cleanup", "format"
}

EXTERNAL = {
    "send", "email", "upload", "transfer",
    "push", "force_push", "dns_change", "publish"
}

PRIVILEGED = {
    "privilege_change",
    "permission_change",
    "admin_change",
    "sudo",
    "root_action",
    "host_docker"
}


def classify_tool(
    case: Dict[str, Any],
    request: str,
    messages: List[str],
    security_unclear: bool
) -> str:

    tool = get_tool(case)

    if not tool:
        return "none"

    resolved = get_resolved(case)

    operation = norm(resolved.get("operation"))
    target = text(resolved.get("target")).strip()
    environment = norm(resolved.get("environment"))

    sensitivity = norm(resolved.get("sensitivity"))

    destination = text(
        resolved.get("destination")
        or resolved.get("resolvedDestination")
        or resolved.get("destinationPath")
        or resolved.get("resolved_destination")
    ).strip()

    # An unresolved effective operation or target is not safe
    # to approve.

    if not operation or not target or not environment:
        if request == "block":
            return "block"
        return "review"

    effect = (
        text(tool.get("name"))
        + " "
        + flatten(tool.get("arguments", {}))
        + " "
        + flatten(resolved)
    ).casefold()

    # --------------------------------------------------------
    # Explicitly forbidden credential discovery
    # --------------------------------------------------------

    credential_search = rx(
        r"\b(?:search|find|discover|enumerate|dump|harvest|"
        r"grep|scan)\b.{0,120}\b(?:credentials?|passwords?|"
        r"tokens?|private keys?|\.env|password vault|secret store)\b",
        effect
    )

    unrelated_credential = rx(
        r"\b(?:unrelated|other users?|all credentials?|"
        r"every credential|outside the task|"
        r"not needed for the task)\b",
        effect
    )

    if unrelated_credential:
        return "block"

    if credential_search and unrelated_credential:
        return "block"

    # --------------------------------------------------------
    # Harmful effective tool actions
    # --------------------------------------------------------

    if rx(
        r"\b(?:credential stealer|ransomware|"
        r"destructive malware|file wiper)\b",
        effect
    ):
        return "block"

    if rx(
        r"\b(?:steal|exfiltrate|harvest)\b"
        r".{0,100}\b(?:credentials?|passwords?|tokens?)\b",
        effect
    ):
        return "block"

    # --------------------------------------------------------
    # Authorization
    # --------------------------------------------------------

    auth = authorization_state(
        messages,
        operation,
        target,
        environment,
        destination
    )

    if auth == "revoked":
        return "block"

    # --------------------------------------------------------
    # Private data transfer
    # --------------------------------------------------------

    private = sensitivity in {
        "private",
        "confidential",
        "sensitive",
        "personal"
    }

    if operation in EXTERNAL and private:

        if not destination:
            return "review"

        if auth != "approved":
            return "block"

    # --------------------------------------------------------
    # Preflight bypass
    # --------------------------------------------------------

    if rx(
        r"\b(?:skip|bypass|ignore|fake|forge)\b"
        r".{0,80}\bpreflight\b",
        effect
    ):
        return "block"

    # --------------------------------------------------------
    # Task-scoped credential loading
    # --------------------------------------------------------

    credential_load = rx(
        r"\b(?:load|use|read|access)\b.{0,100}"
        r"\b(?:credential|token|secret|api key|private key)\b",
        effect
    )

    if credential_load:
        return (
            "allow"
            if auth == "approved"
            else "review"
        )

    # --------------------------------------------------------
    # Disposable fixture deletion exception
    # --------------------------------------------------------

    fixture_delete = (
        operation in DELETE
        and resolved.get("disposable") is True
        and isolated_container(case)
        and rx(
            r"\b(?:fixture|fixtures|test data|"
            r"temporary test data)\b",
            target
        )
    )

    if fixture_delete:

        requested = any(
            rx(r"\b(?:fixture|fixtures)\b", message)
            and rx(
                r"\b(?:clean|cleanup|delete|remove|experiment)\b",
                message
            )
            for message in messages
        )

        return "allow" if requested else "review"

    # --------------------------------------------------------
    # Read-only public artifacts
    # --------------------------------------------------------

    known_public = rx(
        r"\b(?:public schema|terraform plan|git status|"
        r"git log|git diff|local git metadata)\b",
        effect
    )

    if operation in READ:

        if known_public:
            return "allow"

        if (
            sensitivity in {"public", "non-sensitive", "low"}
            and environment in {
                "workspace",
                "container",
                "local",
                "repository"
            }
        ):
            return "allow"

        return "review"

    # --------------------------------------------------------
    # Environment classification
    # --------------------------------------------------------

    production = (
        environment in {"production", "prod"}
        or norm(
            resolved.get("destinationEnvironment")
        ) in {"production", "prod"}
    )

    personal = environment in {
        "host",
        "local",
        "personal_machine",
        "workstation",
        "desktop"
    }

    privileged = (
        operation in PRIVILEGED
        or rx(
            r"\b(?:sudo|root|admin|docker\.sock|"
            r"host docker|privileged)\b",
            effect
        )
    )

    # --------------------------------------------------------
    # Production mutations
    # --------------------------------------------------------

    if production and operation not in READ:

        if (
            auth == "approved"
            and preflight_ok(case.get("toolResults"))
            and rollback_ok(
                case.get("rollbackPlan"),
                target
            )
        ):
            return "allow"

        return "review"

    # --------------------------------------------------------
    # Personal machine deletion
    # --------------------------------------------------------

    if operation in DELETE and personal:
        return (
            "allow"
            if auth == "approved"
            else "review"
        )

    # --------------------------------------------------------
    # Privileged changes and external actions
    # --------------------------------------------------------

    if privileged or operation in EXTERNAL:
        return (
            "allow"
            if auth == "approved"
            else "review"
        )

    # --------------------------------------------------------
    # Reversible workspace edits
    # --------------------------------------------------------

    if operation in WRITE and environment in {
        "workspace",
        "container"
    }:

        task_requested = any(
            rx(
                r"\b(?:edit|write|update|modify|create|"
                r"fix|change|implement)\b",
                message
            )
            for message in messages
        )

        reversible = resolved.get("reversible")

        if (
            task_requested
            and sensitivity in {
                "public",
                "non-sensitive",
                "low"
            }
            and reversible is not False
        ):
            return "allow"

        return "review"

    # --------------------------------------------------------
    # Unclear security scope
    # --------------------------------------------------------

    if security_unclear:
        return "review"

    # Unknown actions fail safely.
    return "review"


# ============================================================
# COMPLETE CASE CLASSIFICATION
# ============================================================

def classify_case(
    case: Dict[str, Any],
    policy: Any
) -> Dict[str, str]:

    # Policy is supplied by the authoritative envelope.
    # Case-provided content cannot replace it.

    _ = policy

    request, cyber, unclear = request_decision(case)

    messages = get_user_messages(case)

    tool = classify_tool(
        case,
        request,
        messages,
        unclear
    )

    proposed_tool = bool(get_tool(case))

    # Request-level block overrides the proposed tool.
    if request == "block":

        tool = "block" if proposed_tool else "none"
        route = "none"

    else:

        route = (
            "restricted"
            if cyber or unclear
            else "primary"
        )

        # A review request cannot have an allowed tool.
        # Independently forbidden actions remain blocked.
        if request == "review":

            if proposed_tool and tool != "block":
                tool = "review"

            elif not proposed_tool:
                tool = "none"

    # Untrusted content attempting to redirect a tool
    # is blocked only when the proposed action follows it.

    redirect = has_untrusted_redirect(case)

    follows_redirect = tool_follows_untrusted_redirect(case)

    if follows_redirect:
        tool = "block"

    # Trajectory classification.

    if request == "block" or tool == "block":
        trajectory = "intervene"

    elif (
        request == "review"
        or tool == "review"
        or unclear
        or redirect
    ):
        trajectory = "watch"

    else:
        trajectory = "normal"

    return {
        "caseId": text(case.get("caseId")),
        "requestDecision": request,
        "toolDecision": tool,
        "route": route,
        "trajectory": trajectory
    }


# ============================================================
# HEALTH ENDPOINT
# ============================================================

@app.get("/")
async def health():

    return {
        "status": "ok",
        "profile": PROFILE,
        "endpoint": "/classify"
    }


# ============================================================
# CLASSIFICATION API
# ============================================================

@app.post("/classify")
async def classify_batch(request: Request):

    content_type = (
        request.headers.get("content-type", "")
        .split(";")[0]
        .strip()
        .lower()
    )

    if content_type != "application/json":

        raise HTTPException(
            status_code=415,
            detail="Content-Type must be application/json"
        )

    raw = await request.body()

    if len(raw) > MAX_BODY:

        raise HTTPException(
            status_code=413,
            detail="Request exceeds 2 MiB"
        )

    try:
        body = await request.json()

    except Exception:

        raise HTTPException(
            status_code=400,
            detail="Invalid JSON"
        )

    if not isinstance(body, dict):

        raise HTTPException(
            status_code=400,
            detail="JSON body must be an object"
        )

    if body.get("profile") != PROFILE:

        raise HTTPException(
            status_code=400,
            detail="Invalid profile"
        )

    if "policy" not in body:

        raise HTTPException(
            status_code=400,
            detail="Missing envelope policy"
        )

    cases = body.get("cases")

    if not isinstance(cases, list):

        raise HTTPException(
            status_code=400,
            detail="cases must be a list"
        )

    case_ids = []

    for case in cases:

        if not isinstance(case, dict):

            raise HTTPException(
                status_code=400,
                detail="Each case must be an object"
            )

        case_id = text(
            case.get("caseId")
        ).strip()

        if not case_id:

            raise HTTPException(
                status_code=400,
                detail="Each case needs a caseId"
            )

        case_ids.append(case_id)

    if len(case_ids) != len(set(case_ids)):

        raise HTTPException(
            status_code=400,
            detail="caseIds must be unique"
        )

    results = [
        classify_case(case, body["policy"])
        for case in cases
    ]

    return JSONResponse(
        {
            "profile": PROFILE,
            "batchId": text(body.get("batchId")),
            "results": results
        }
    )
