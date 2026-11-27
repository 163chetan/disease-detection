"""
Floating Health Assistant widget
================================
A chat bubble pinned to the bottom-right corner of every page.  Clicking it opens a
small chat panel; the assistant only answers health questions (see health_chatbot.py).

Why a *fragment*?  The prediction pages only show their result while the "Predict"
button is being processed.  A normal Streamlit widget would re-run the whole page on
every chat message and wipe that result.  Running the chat inside ``st.fragment``
re-runs just the chat, so the page underneath is left alone.
"""
import streamlit as st

from core.health_chatbot import ChatError, chat as health_chat

# st.fragment (Streamlit >= 1.37) or experimental_fragment (>= 1.33).  On older versions the
# widget still works, but every chat message re-runs the page underneath.
_fragment = (getattr(st, "fragment", None)
             or getattr(st, "experimental_fragment", None)
             or (lambda fn: fn))

MAX_INPUT_CHARS = 500   # longest message a visitor can send
HISTORY_TURNS = 8       # how many earlier question/answer pairs are sent to the model

GREETING = ("👋 Hi! I'm the **MedPredict Health Assistant**.\n\n"
            "Ask me anything about health, symptoms, nutrition, fitness or healthy habits. "
            "I only answer health-related questions.")

CSS = """
<style>
/* ── floating bubble (closed state) ── */
.st-key-mp_chat_fab { position: fixed; bottom: 24px; right: 24px; z-index: 1000001; width: auto !important; }
/* !important: the app's global button rules (core/ui.py) are more specific than these */
div.st-key-mp_chat_fab div.stButton > button {
    width: 62px !important; height: 62px !important; padding: 0 !important; border-radius: 50% !important;
    border: none !important; color: #fff !important;
    background: #000000 !important;
    box-shadow: 0 10px 28px rgba(0,0,0,.45) !important; }
div.st-key-mp_chat_fab div.stButton > button p { font-size: 28px; margin: 0; line-height: 1; color: #fff; }
div.st-key-mp_chat_fab div.stButton > button:hover {
    transform: scale(1.06) !important; color: #fff !important; box-shadow: 0 14px 34px rgba(0,0,0,.55) !important; }

/* ── chat panel (open state) ── */
.st-key-mp_chat_panel {
    position: fixed; bottom: 24px; right: 24px; z-index: 1000001;
    width: min(390px, calc(100vw - 32px)); max-height: calc(100vh - 48px);
    background: #fff; border: 1px solid #e3ebf6; border-radius: 18px;
    box-shadow: 0 24px 60px rgba(11,27,63,.30); padding: 14px 16px 12px; gap: .5rem; overflow: hidden; }
.st-key-mp_chat_panel [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; align-items: center; gap: .4rem; }
.st-key-mp_chat_panel [data-testid="column"], .st-key-mp_chat_panel [data-testid="stColumn"] { min-width: 0 !important; }
.st-key-mp_chat_panel .mp-head { font-weight: 800; color: #0b1b3f; font-size: 16px; line-height: 1.2; }
.st-key-mp_chat_panel .mp-head small { display: block; font-weight: 500; color: #5b6b86; font-size: 11.5px; margin-top: 2px; }
.st-key-mp_chat_panel div.stButton > button { padding: .25rem .5rem; min-height: 0; border-radius: 10px; }

/* message list: newest message is rendered first and column-reverse puts it at the bottom,
   so the list always stays scrolled to the latest message */
.st-key-mp_chat_log {
    display: flex; flex-direction: column-reverse; gap: .35rem;
    overflow-y: auto; min-height: 120px; max-height: min(360px, 46vh);
    background: #f4f7fb; border-radius: 12px; padding: 8px 10px; }
.st-key-mp_chat_log [data-testid="stChatMessage"] { padding: .35rem .2rem; background: transparent; }
.st-key-mp_chat_log [data-testid="stChatMessage"] p { font-size: 14px; line-height: 1.5; }
.mp-typing { color: #5b6b86; font-size: 13px; padding: 4px 8px; }

.st-key-mp_chat_panel [data-testid="stForm"] { border: 0; padding: 0; }
.st-key-mp_chat_panel .mp-foot { color: #7a879d; font-size: 11px; text-align: center; margin: 0; }
</style>
"""


# ─── state helpers ──────────────────────────────────────────────────────────────
def _init_state():
    ss = st.session_state
    ss.setdefault("chat_open", False)
    ss.setdefault("chat_messages", [])   # [{"role": "user"|"assistant", "content": str, "error": bool}]
    ss.setdefault("chat_pending", False)  # a user message is waiting for the model's reply
    ss.setdefault("chat_calls", 0)


def open_chat():
    """Callback used by the floating bubble (and the sidebar button) to open the panel."""
    st.session_state["chat_open"] = True


def _close_chat():
    st.session_state["chat_open"] = False


def _clear_chat():
    st.session_state["chat_messages"] = []
    st.session_state["chat_pending"] = False


def build_history(messages, max_turns: int = HISTORY_TURNS):
    """
    Turn the stored messages into the history sent to the model.
    Failed calls (error messages) and the question that caused them are dropped, and the
    history always starts with a user turn.
    """
    out = []
    for m in messages:
        if m.get("error"):
            if out and out[-1]["role"] == "user":
                out.pop()
            continue
        out.append({"role": m["role"], "content": m["content"]})
    out = out[-max_turns * 2:]
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out


def _bubble(role: str, content: str):
    with st.chat_message("user" if role == "user" else "assistant"):
        st.markdown(content)


def _container(key: str):
    """st.container with a CSS-targetable key (Streamlit >= 1.39); plain container otherwise."""
    try:
        return st.container(key=key)
    except TypeError:
        return st.container()


# ─── the chat itself (runs as a fragment) ───────────────────────────────────────
@_fragment
def _chat_ui(api_key: str, model, limit: int):
    ss = st.session_state

    # Closed: just the floating bubble
    if not ss.chat_open:
        with _container("mp_chat_fab"):
            st.button("💬", key="mp_chat_open_btn", on_click=open_chat,
                      help="Ask the Health Assistant")
        return

    with _container("mp_chat_panel"):
        # header
        c1, c2, c3 = st.columns([6, 1, 1])
        c1.markdown("<div class='mp-head'>🩺 Health Assistant"
                    "<small>Health questions only · not a substitute for a doctor</small></div>",
                    unsafe_allow_html=True)
        c2.button("🗑️", key="mp_chat_clear_btn", on_click=_clear_chat, help="Clear conversation")
        c3.button("✕", key="mp_chat_close_btn", on_click=_close_chat, help="Close")

        # message list (created now so replies can be added to it after the form below is processed)
        log = _container("mp_chat_log")

        # input
        configured = bool(api_key)
        with st.form("mp_chat_form", clear_on_submit=True):
            f1, f2 = st.columns([5, 1.6])
            text = f1.text_input("Your question", key="mp_chat_input", max_chars=MAX_INPUT_CHARS,
                                 placeholder="Ask a health question…" if configured else "Assistant not configured",
                                 label_visibility="collapsed", disabled=not configured)
            sent = f2.form_submit_button("Send", use_container_width=True, disabled=not configured)
        st.markdown("<p class='mp-foot'>AI answers are for education only. In an emergency call 112.</p>",
                    unsafe_allow_html=True)

        # accept a new question
        text = (text or "").strip()
        if sent and text and not ss.chat_pending:
            if ss.chat_calls >= limit:
                ss.chat_messages.append({"role": "user", "content": text, "error": True})
                ss.chat_messages.append({"role": "assistant", "error": True, "content": (
                    "You've reached the chat limit for this session. Refresh the page to start a new session.")})
            else:
                ss.chat_messages.append({"role": "user", "content": text, "error": False})
                ss.chat_pending = True

        # draw the list. Newest first in the page (column-reverse shows it at the bottom).
        with log:
            slot = st.empty()  # holds the "thinking…" line and then the fresh reply
            for m in reversed(ss.chat_messages):
                _bubble(m["role"], m["content"])
            if not ss.chat_messages:
                _bubble("assistant", GREETING)
            if not configured:
                st.warning("The assistant isn't configured yet. Add `GEMINI_API_KEY` to the `.env` file "
                           "and restart the app.")

        # get the answer
        if ss.chat_pending:
            question = ss.chat_messages[-1]["content"]
            with slot.container():
                st.markdown("<div class='mp-typing'>🩺 Thinking…</div>", unsafe_allow_html=True)
            history = build_history(ss.chat_messages[:-1])
            reply = health_chat(api_key, history, question, preferred_model=model)
            ss.chat_calls += 1
            ss.chat_pending = False
            ss.chat_messages.append({"role": "assistant", "content": str(reply),
                                     "error": isinstance(reply, ChatError)})
            with slot.container():
                _bubble("assistant", str(reply))


def render_chat_widget(api_key: str, model=None, limit: int = 30):
    """Call once per run, after the page content. Shows the bubble/panel bottom-right on every page."""
    _init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    _chat_ui(api_key, model, limit)
