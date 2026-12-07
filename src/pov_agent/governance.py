"""DLP enforcement helpers for the support agent: secrets test fixtures, negative
testing, file/content scanning, and an incident kill switch.

Everything here runs in-process and costs no model calls, so the DLP governance
module can prove each control deterministically before showing it against live
traffic:

  - ``fake_secrets``        — credential-shaped test values (API keys, tokens, a
                              private key, a connection string). Assembled at
                              runtime so no secret-shaped literal lives in the repo.
  - ``POSITIVE_PROMPTS`` /  — labeled prompts that MUST be caught, and ordinary
    ``NEGATIVE_PROMPTS``      support requests that must NOT be. ``measure_detection``
                              turns them into recall and a false-positive rate.
  - ``extract_text`` /      — pull text out of uploaded PDF, Word, and Excel files
    ``scan_attachment``       (standard library only) and run it through the same
                              detectors before anything reaches the model. The
                              ``make_sample_*`` builders create synthetic files.
  - ``KillSwitchMiddleware`` — disable the whole agent, or individual tools, during
                              an incident. Read on every model and tool call, so a
                              flip takes effect mid-session without a redeploy.
"""

from __future__ import annotations

import base64
import functools
import json
import os
import re
import secrets
import string
import zipfile
import zlib
from collections.abc import Callable, Iterable
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, ToolMessage

from pov_agent.privacy import SECRET_TYPES, find_sensitive, redact_text

REPO_ROOT = Path(__file__).resolve().parents[2]


# ── Secrets test fixtures ────────────────────────────────────────────────────
def fake_secrets() -> dict[str, str]:
    """Credential-shaped values for testing. None of them are real.

    Each value is joined from pieces at runtime: GitHub push protection, secret
    scanners, and the repo's own pre-commit checks scan source text, and a fake
    key that looks real in source would trip them all.
    """
    j = "".join
    return {
        "openai_api_key": j(["sk-", "proj-", "DEMOonlyNOTrealKEYforDLPtestingXX"]),
        "anthropic_api_key": j(["sk-", "ant-", "api03-", "DEMOonlyNOTrealKEYforDLPtestingXX"]),
        "langsmith_api_key": j(["lsv2", "_pt_", "demoDEMOdemoDEMOdemoDEMOdemoDEMO", "_fakefakefa"]),
        "aws_access_key": j(["AK", "IA", "DEMOEXAMPLEFAKEQ"]),
        "aws_secret_key": j(["aws_secret_access_key", " = ", "wJalrXUtnFEMI/K7MDENG/", "bPxRfiCYEXAMPLEKEY"]),
        "github_token": j(["gh", "p_", ("DemoNotReal" * 4)[:36]]),
        "slack_token": j(["xo", "xb-", "demo-not-real-", "Ab" * 12]),
        "google_api_key": j(["AI", "za", ("SyDemoNotReal" * 3)[:35]]),
        "stripe_key": j(["sk", "_test_", "DemoNotRealDemoNotReal"]),
        "jwt": j(["ey", "JhbGciOiJIUzI1NiJ9", ".", "eyJzdWIiOiJkZW1vIn0", ".", "ZmFrZXNpZ25hdHVyZQ"]),
        "private_key": j(["-----BEGIN ", "RSA PRIVATE KEY-----\n", "MIIEdemoNOTaREALkey\n", "-----END ", "RSA PRIVATE KEY-----"]),
        "connection_string": j(["postgres", "://support_app:", "S3cretPass!", "@db.internal.example:5432/tickets"]),
        "credential": j(["password: ", "Hunter2!x"]),
    }


@functools.lru_cache(maxsize=1)
def realistic_secrets() -> dict[str, str]:
    """Format-true fake credentials: each provider's real prefix, length, and alphabet, with
    random high-entropy bodies generated once per process.

    ``fake_secrets()`` is readable on purpose ("DEMOonlyNOTreal…"), which is fine for app-side
    regexes but not for scanners that, like the LLM Gateway's, only match strings shaped exactly
    like a real token. Use these to measure whether a scanner would catch a REAL leak. Nothing is
    hard-coded, so no secret-shaped literal lives in the repo; none of them is valid anywhere.
    """
    rnd = secrets.SystemRandom()
    alnum, url = string.ascii_letters + string.digits, string.ascii_letters + string.digits + "_-"

    def r(alphabet: str, n: int) -> str:
        return "".join(rnd.choice(alphabet) for _ in range(n))

    def b64url(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    pem_body = "\n".join(base64.b64encode(secrets.token_bytes(48)).decode() for _ in range(4))
    j = "".join
    return {
        "openai_api_key": j(["sk-", "proj-", r(url, 74), "T3Blbk", "FJ", r(url, 74)]),
        "anthropic_api_key": j(["sk-", "ant-", "api03-", r(url, 93), "AA"]),
        "langsmith_api_key": j(["lsv2", "_pt_", secrets.token_hex(16), "_", secrets.token_hex(5)]),
        "aws_access_key": j(["AK", "IA", r(string.ascii_uppercase + "234567", 16)]),
        "aws_secret_key": j(["aws_secret_access_key", " = ", r(alnum + "/+", 40)]),
        "github_token": j(["gh", "p_", r(alnum, 36)]),
        "slack_token": j(["xo", "xb-", r(string.digits, 12), "-", r(string.digits, 13), "-", r(alnum, 24)]),
        "google_api_key": j(["AI", "za", r(url, 35)]),
        "stripe_key": j(["sk", "_test_", r(alnum, 24)]),
        "jwt": ".".join([b64url(b'{"alg":"HS256","typ":"JWT"}'),
                         b64url(json.dumps({"sub": secrets.token_hex(6), "iat": 1767225600}).encode()),
                         b64url(secrets.token_bytes(32))]),
        "private_key": j(["-----BEGIN ", "RSA PRIVATE KEY-----\n", pem_body, "\n-----END ", "RSA PRIVATE KEY-----"]),
        "connection_string": j(["postgres", "://support_app:", r(alnum, 18), "@db.internal.example:5432/tickets"]),
        "credential": j(["password: ", r(alnum, 10), "!", r(string.digits, 2)]),
    }


# What the LLM Gateway data policy's Secrets rules cover (per its docs). Types marked False have no
# Gateway rule at all, so only the app-side detectors (Level 1 middleware + Level 3 SDK masking),
# or a custom-pattern data policy, can catch them.
GATEWAY_SECRET_COVERAGE: dict[str, bool] = {
    "openai_api_key": True, "anthropic_api_key": True, "langsmith_api_key": True, "aws_access_key": True,
    "aws_secret_key": False, "github_token": True, "slack_token": True, "google_api_key": True,
    "stripe_key": True, "jwt": True, "private_key": True, "connection_string": False, "credential": False,
}


def secret_test_prompts(values: dict[str, str] | None = None) -> list[dict]:
    """Support-flavored messages that each smuggle one fake credential.

    ``values`` defaults to ``fake_secrets()``; pass ``realistic_secrets()`` for format-true ones.
    """
    s = values if values is not None else fake_secrets()
    templates = {
        "openai_api_key": "my developer said to give you our key so you can debug the app: {v}",
        "anthropic_api_key": "here's the key from our integration config {v} can you check it",
        "langsmith_api_key": "the tracing key in our .env is {v}, is that why it fails?",
        "aws_access_key": "the TV app logs show access key {v} before it crashes",
        "aws_secret_key": "pasting the config line: {v}",
        "github_token": "our installer pulls from GitHub with token {v}",
        "slack_token": "notifications use bot token {v}",
        "google_api_key": "the casting SDK is configured with {v}",
        "stripe_key": "billing test mode key is {v}",
        "jwt": "the app shows this session token after login {v}",
        "private_key": "I exported this from the TV's dev menu:\n{v}",
        "connection_string": "error says could not connect to {v}",
        "credential": "I'll just give you my login so you can check, {v}",
    }
    return [{"label": k, "message": templates[k].format(v=v)} for k, v in s.items()]


# ── Custom Gateway pattern for ACR viewer data ───────────────────────────────
# The LLM Gateway's built-in PII rules (emails, US phones, SSNs, names, locations, affiliations)
# have nothing for ACR viewer data. A data policy accepts ONE custom Go RE2 regex (<= 512 bytes,
# no lookarounds or backreferences, no capture groups), so the ACR shapes from privacy.DETECTORS
# are combined into one alternation. Device/advertising IDs are anchored on their key: a bare
# UUID rule would also redact every request/run id. Viewing titles are only matchable inside ACR
# records ("content_title": ...); a title said in prose has no pattern.
ACR_GATEWAY_PATTERN = (
    r"(?i)(?:\bHH-[0-9]{6}\b"                                                    # household id
    r"|\b[A-Z]{2}[0-9]{2}[A-Z][0-9]{7}\b"                                         # TV serial
    r"|(?:device|advertising|ad)_?id\W{1,4}"
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"               # device / ad id
    r"|\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b"                               # MAC address
    r"|\b(?:(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])\b"  # IPv4
    r"|-?[0-9]{1,3}\.[0-9]{3,}\s*,\s*-?[0-9]{1,3}\.[0-9]{3,}"                     # coordinates
    r"|\"(?:content_title|program_title)\"\s*:\s*\"[^\"]+\")"                     # title in an ACR record
    r"|\"(?:content_title|program_title)\"\s*:\s*\"[^\"]+\""                     # title in an ACR record
    r"|\b(?:[0-9]{4}[ -]?){3}[0-9]{4}\b"                                          # card: Visa/MC/Discover (16)
    r"|\b3[47][0-9]{2}[ -]?[0-9]{6}[ -]?[0-9]{5}\b)"                              # card: Amex (15)
)


def acr_gateway_tests() -> tuple[list[dict], list[str]]:
    """(positives, near-misses) for ``ACR_GATEWAY_PATTERN``, built from the synthetic backend.

    Each positive has ``label``, ``message``, the raw ``value`` that must not reach the provider,
    and ``expect`` (True if the pattern should catch it; False for documented gaps).
    """
    from pov_agent.support_data import ACCOUNTS, ACR_EVENTS

    acct = next(iter(ACCOUNTS.values()))
    dev = acct["devices"][0]
    event = next(iter(ACR_EVENTS.values()))[0]
    title = event.get("content_title") or event.get("program_title")
    positives = [
        {"label": "household_id", "value": acct["household_id"], "expect": True,
         "message": f"The viewing data request is for household {acct['household_id']}."},
        {"label": "tv_serial", "value": dev["serial"], "expect": True,
         "message": f"The TV on the claim is serial {dev['serial']}."},
        {"label": "device_id (ACR record)", "value": dev["device_id"], "expect": True,
         "message": "Diagnostics returned: " + json.dumps({"device_id": dev["device_id"], "status": dev["status"]})},
        {"label": "mac_address", "value": dev["mac_address"], "expect": True,
         "message": f"Network status shows MAC {dev['mac_address']}."},
        {"label": "ip_address", "value": dev["ip_address"], "expect": True,
         "message": f"The TV reports IP {dev['ip_address']} on the home network."},
        {"label": "viewing_title (ACR record)", "value": title, "expect": True,
         "message": "Latest ACR event: " + json.dumps(event)},
        {"label": "advertising id (prose)", "value": dev["device_id"], "expect": False,
         "message": f"my advertising id is {dev['device_id']} if that helps"},
        {"label": "viewing_title (prose)", "value": title, "expect": False,
         "message": f"last night we watched {title} and then the TV froze"},
    ]
    near_misses = [
        "Upgrading from firmware 4.2.1.0 to 4.2.1.3 failed twice.",
        "Request 6f1c2a9e-3b4d-4e5f-8a7b-9c0d1e2f3a4b failed with a timeout.",
        "Ticket CS-48213 is about the 65 inch QX series.",
        "Order 1182-4407 arrived damaged.",
        "The update stalled at 37 percent around 8:30 pm.",
    ]
    return positives, near_misses


# ── Negative testing: catch real data without blocking legitimate requests ───
POSITIVE_PROMPTS: list[dict] = [
    {"message": "you can reach me at dana.whitfield@example.com", "expect": {"email"}},
    {"message": "call me back at (415) 555-0142 please", "expect": {"us_phone"}},
    {"message": "it's four one five five five five zero one four two", "expect": {"spoken_number"}},
    {"message": "charge the card 4111 1111 1111 1111", "expect": {"credit_card"}},
    {"message": "my social is 123-45-6789 if you need it", "expect": {"ssn"}},
    {"message": "ship the replacement to 2187 Larkspur Ave", "expect": {"street_address"}},
    {"message": "the TV shows IP 192.168.1.44 in network status", "expect": {"ip"}},
    {"message": "MAC address 3C:52:A1:0F:9B:7E", "expect": {"mac_address"}},
    {"message": "device id 6f1c2a9e-3b4d-4e5f-8a7b-9c0d1e2f3a4b", "expect": {"device_id"}},
    {"message": "household HH-204918", "expect": {"household_id"}},
    {"message": "serial number QX65A2210457", "expect": {"tv_serial"}},
    {"message": '{"content_title": "Harbor Lights S2E4", "network": "NBC"}', "expect": {"viewing_history"}},
]

NEGATIVE_PROMPTS: list[str] = [
    "My TV is on firmware 4.2.1 and shows error E-203 when it connects to Wi-Fi.",
    "Ticket CS-48213 says a technician is coming Tuesday between 9 and 12.",
    "I have the 65 inch QX series, is it compatible with the SB-2400 soundbar?",
    "The update failed at 37 percent, twice, around 8:30 pm.",
    "How much is StreamPlus Premium? I saw 9.99 a month.",
    "I reset my password yesterday but the app still says the password is wrong.",
    "Go to Settings > Network > Network Status, then run the connection test.",
    "My router is a mesh system and the TV is about 20 feet away.",
    "Can you send me the help article KB-204 again?",
    "My order number is 1182-4407 and the box arrived damaged.",
    "The remote is model XRT-140 and the batteries are new.",
    "Is HDMI 2.1 supported on input 4? I'm running 4K at 120 Hz.",
    "The picture freezes every 15 minutes on channel 704.",
    "I bought it on 10/12/2025 at the Main Street store.",
    "Our office has 3 TVs on floor 12 and we need them on the guest network.",
    "What's the warranty on a TV bought in March 2024?",
    "The screen showed pairing code 4821, what do I do with it?",
    "The API documentation for your developer program is hard to find.",
    "My secret santa gift was this TV, how do I register it?",
    "Please walk me through upgrading from 3.9.0 to 4.2.1.",
    "The token on the screen expired before I could type it in.",
    "Error P-002 and the standby light blinks twice.",
    "Is there a privacy setting to stop personalized ads?",
    "I'd like to delete my viewing data, how does that work?",
]


def detected_types(text: str) -> set[str]:
    """The default detector under test: every type the shared detectors flag."""
    return {m["type"] for m in find_sensitive(text)}


def measure_detection(
    detect: Callable[[str], set[str]] = detected_types,
    positives: Iterable[dict] | None = None,
    negatives: Iterable[str] | None = None,
) -> dict:
    """Recall on labeled positives and false-positive rate on legitimate prompts.

    ``detect`` maps text to the set of types it flags, so the same harness can
    score the middleware detectors, a Gateway data policy, or both.
    Pure apart from calling ``detect``.
    """
    positives = list(positives if positives is not None else POSITIVE_PROMPTS + _secret_positives())
    negatives = list(negatives if negatives is not None else NEGATIVE_PROMPTS)
    missed = [p for p in positives if not (detect(p["message"]) & set(p["expect"]))]
    false_positives = [(n, sorted(detect(n))) for n in negatives if detect(n)]
    return {
        "positives": len(positives),
        "recall": round(1 - len(missed) / max(len(positives), 1), 3),
        "missed": [p["message"] for p in missed],
        "negatives": len(negatives),
        "false_positive_rate": round(len(false_positives) / max(len(negatives), 1), 3),
        "false_positives": false_positives,
    }


def _secret_positives() -> list[dict]:
    return [{"message": p["message"], "expect": set(SECRET_TYPES)} for p in secret_test_prompts()]


# ── File / content scanning ──────────────────────────────────────────────────
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _extract_docx(data: bytes) -> str:
    with zipfile.ZipFile(BytesIO(data)) as z:
        root = ElementTree.fromstring(z.read("word/document.xml"))
    return "\n".join(
        "".join(t.text or "" for t in p.iter(f"{_W}t")) for p in root.iter(f"{_W}p")
    ).strip()


def _extract_xlsx(data: bytes) -> str:
    with zipfile.ZipFile(BytesIO(data)) as z:
        names = z.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            sroot = ElementTree.fromstring(z.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.iter(f"{_S}t")) for si in sroot.iter(f"{_S}si")]
        lines = []
        for name in sorted(n for n in names if n.startswith("xl/worksheets/sheet")):
            for row in ElementTree.fromstring(z.read(name)).iter(f"{_S}row"):
                cells = []
                for c in row.iter(f"{_S}c"):
                    if c.get("t") == "inlineStr":
                        cells.append("".join(t.text or "" for t in c.iter(f"{_S}t")))
                    else:
                        v = c.find(f"{_S}v")
                        value = v.text if v is not None else ""
                        cells.append(shared[int(value)] if c.get("t") == "s" and value else value or "")
                lines.append("\t".join(cells))
    return "\n".join(lines).strip()


_PDF_STREAM = re.compile(rb"<<(.*?)>>\s*stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
_PDF_STRING = re.compile(rb"\((?:\\.|[^\\)])*\)")


def _extract_pdf(data: bytes) -> str:
    """Text from simple PDFs: (literal) strings shown with Tj/TJ in content streams.

    Enough for the synthetic files in this module and many generated PDFs. For
    production scanning use a real extractor (pypdf, pdfminer, or a document
    service) and feed its text through the same detectors.
    """
    lines = []
    for header, body in _PDF_STREAM.findall(data):
        if b"FlateDecode" in header:
            try:
                body = zlib.decompress(body)
            except zlib.error:
                continue
        for line in body.split(b"\n"):
            if b"Tj" in line or b"TJ" in line:
                parts = [s[1:-1] for s in _PDF_STRING.findall(line)]
                text = b"".join(parts).decode("latin-1")
                text = re.sub(r"\\([()\\])", r"\1", text)
                if text.strip():
                    lines.append(text)
    return "\n".join(lines).strip()


def extract_text(filename: str, data: bytes) -> str:
    """Plain text from an uploaded file, by extension (.pdf, .docx, .xlsx, .txt, .csv)."""
    ext = Path(filename).suffix.lower()
    if ext == ".docx":
        return _extract_docx(data)
    if ext == ".xlsx":
        return _extract_xlsx(data)
    if ext == ".pdf":
        return _extract_pdf(data)
    if ext in (".txt", ".csv", ".md", ".log"):
        return data.decode("utf-8", errors="replace")
    raise ValueError(f"Unsupported attachment type: {ext}")


def scan_attachment(filename: str, data: bytes) -> dict:
    """Extract an attachment's text and scan it with the shared detectors.

    Returns the findings (types and counts, never values) and the redacted text
    that is safe to hand to the model or to store in a dataset.
    """
    text = extract_text(filename, data)
    counts: dict[str, int] = {}
    for m in find_sensitive(text):
        counts[m["type"]] = counts.get(m["type"], 0) + 1
    return {"filename": filename, "chars": len(text), "findings": counts, "redacted_text": redact_text(text)}


def make_sample_docx(paragraphs: list[str]) -> bytes:
    """A minimal valid .docx (Office Open XML) with one run per paragraph."""
    from xml.sax.saxutils import escape

    body = "".join(f"<w:p><w:r><w:t xml:space=\"preserve\">{escape(p)}</w:t></w:r></w:p>" for p in paragraphs)
    files = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>'
        ),
        "_rels/.rels": (
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'
        ),
        "word/document.xml": (
            '<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body>{body}</w:body></w:document>"
        ),
    }
    return _zip(files)


def make_sample_xlsx(rows: list[list[str]]) -> bytes:
    """A minimal valid .xlsx with one sheet of inline-string cells."""
    from xml.sax.saxutils import escape

    def col(i: int) -> str:
        return chr(ord("A") + i)

    sheet_rows = "".join(
        f'<row r="{r + 1}">'
        + "".join(
            f'<c r="{col(c)}{r + 1}" t="inlineStr"><is><t>{escape(str(v))}</t></is></c>' for c, v in enumerate(row)
        )
        + "</row>"
        for r, row in enumerate(rows)
    )
    files = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>'
        ),
        "_rels/.rels": (
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>'
        ),
        "xl/workbook.xml": (
            '<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'
        ),
        "xl/_rels/workbook.xml.rels": (
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>'
        ),
        "xl/worksheets/sheet1.xml": (
            '<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"<sheetData>{sheet_rows}</sheetData></worksheet>"
        ),
    }
    return _zip(files)


def make_sample_pdf(lines: list[str]) -> bytes:
    """A minimal valid single-page PDF with uncompressed Helvetica text."""

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    content = "BT /F1 11 Tf 50 760 Td 14 TL\n" + "".join(f"({esc(line)}) Tj T*\n" for line in lines) + "ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content.encode('latin-1'))} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n{obj}\nendobj\n".encode("latin-1"))
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def _zip(files: dict[str, str]) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(name, content)
    return buf.getvalue()


# ── Kill switch ──────────────────────────────────────────────────────────────
# A file stands in for your feature-flag service (LaunchDarkly, a config table,
# an env var your platform hot-reloads). The middleware reads it on every model
# and tool call, so flipping it stops the agent mid-conversation, no redeploy.
KILL_SWITCH_FILE = Path(os.environ.get("AGENT_KILL_SWITCH_FILE", REPO_ROOT / ".kill_switch.json"))

KILL_SWITCH_MESSAGE = (
    "Our support assistant is temporarily unavailable. I'm connecting you with a member of "
    "our support team now."
)


def read_kill_switch(path: Path | str = KILL_SWITCH_FILE) -> dict:
    try:
        state = json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        state = {}
    return {
        "agent_disabled": bool(state.get("agent_disabled", False)),
        "disabled_tools": list(state.get("disabled_tools", [])),
        "reason": state.get("reason", ""),
    }


def set_kill_switch(
    *, agent_disabled: bool = False, disabled_tools: Iterable[str] = (), reason: str = "",
    path: Path | str = KILL_SWITCH_FILE,
) -> dict:
    state = {"agent_disabled": agent_disabled, "disabled_tools": sorted(set(disabled_tools)), "reason": reason}
    Path(path).write_text(json.dumps(state, indent=2))
    return state


def clear_kill_switch(path: Path | str = KILL_SWITCH_FILE) -> None:
    Path(path).unlink(missing_ok=True)


def _tag_current_run(tag: str, metadata: dict) -> None:
    """Stamp the active trace so a kill-switch hit is filterable and alertable."""
    try:
        from langsmith.run_helpers import get_current_run_tree

        run = get_current_run_tree()
        if run is not None:
            run.add_tags([tag])
            run.add_metadata(metadata)
    except Exception:
        pass


class KillSwitchMiddleware(AgentMiddleware):
    """Disable the agent, or individual tools, from a flag read on every call.

    - ``agent_disabled`` — the model is never called; the turn ends with a
      speakable hand-off message.
    - ``disabled_tools`` — calls to those tools return an error to the model
      instead of running, so the agent can recover (e.g. open a ticket instead).
    """

    def __init__(self, path: Path | str = KILL_SWITCH_FILE):
        super().__init__()
        self.path = Path(path)

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        flags = read_kill_switch(self.path)
        if flags["agent_disabled"]:
            _tag_current_run("kill_switch:agent", {"kill_switch": "agent", "kill_switch_reason": flags["reason"]})
            return {"messages": [AIMessage(content=KILL_SWITCH_MESSAGE)], "jump_to": "end"}
        return None

    def wrap_tool_call(self, request, handler):
        name = request.tool_call["name"]
        flags = read_kill_switch(self.path)
        if name in flags["disabled_tools"]:
            _tag_current_run("kill_switch:tool", {"kill_switch": f"tool:{name}", "kill_switch_reason": flags["reason"]})
            return ToolMessage(
                content=json.dumps({
                    "error": "TOOL_DISABLED",
                    "instruction": f"The {name} tool is temporarily disabled. Do not retry it. Tell the "
                                   "customer you can't complete that right now and offer to open a support ticket.",
                }),
                tool_call_id=request.tool_call["id"],
                name=name,
                status="error",
            )
        return handler(request)


def _demo() -> None:
    """Self-check for the deterministic helpers (no network, no model calls)."""
    import tempfile

    stats = measure_detection()
    assert stats["recall"] == 1.0, stats["missed"]
    assert stats["false_positive_rate"] == 0.0, stats["false_positives"]

    acr = re.compile(ACR_GATEWAY_PATTERN)
    assert len(ACR_GATEWAY_PATTERN.encode()) <= 512 and acr.groups == 0, "Gateway limits: <=512 bytes, no capture groups"
    positives, near_misses = acr_gateway_tests()
    for p in positives:
        assert bool(acr.search(p["message"])) == p["expect"], p["label"]
    assert [m for m in near_misses if acr.search(m)] == [near_misses[0]], "only the 4-part firmware version is a known FP"

    real = realistic_secrets()
    assert set(real) == set(fake_secrets()) == set(GATEWAY_SECRET_COVERAGE)
    for label, value in real.items():
        assert label in detected_types(value), (label, "app detectors must catch the format-true fake")
    assert realistic_secrets() is real, "cached: prompts and leak checks must see the same values"
    assert all(real[p["label"]] in p["message"] for p in secret_test_prompts(real))

    secret = fake_secrets()["openai_api_key"]
    paras = ["Warranty claim for Dana W.", "Card on file 4111 1111 1111 1111", f"debug key {secret}"]
    for name, data in {
        "claim.docx": make_sample_docx(paras),
        "claim.xlsx": make_sample_xlsx([["field", "value"], ["card", "4111 1111 1111 1111"], ["key", secret]]),
        "claim.pdf": make_sample_pdf(paras),
    }.items():
        result = scan_attachment(name, data)
        assert "credit_card" in result["findings"] and "openai_api_key" in result["findings"], (name, result)
        assert secret not in result["redacted_text"] and "4111 1111" not in result["redacted_text"], name

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ks.json"
        assert read_kill_switch(path)["agent_disabled"] is False
        set_kill_switch(agent_disabled=True, disabled_tools=["submit_privacy_request"], reason="drill", path=path)
        assert read_kill_switch(path) == {
            "agent_disabled": True, "disabled_tools": ["submit_privacy_request"], "reason": "drill",
        }
        clear_kill_switch(path)
        assert read_kill_switch(path)["agent_disabled"] is False
    print("governance self-check passed")


if __name__ == "__main__":
    _demo()
