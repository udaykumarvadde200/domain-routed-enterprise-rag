"""Streamlit UI for Domain-Routed Enterprise RAG + Authenticated User Document RAG."""

import os
import httpx
import streamlit as st

API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")

ROLE_OPTIONS = {
    "Simple RAG User (Your Documents)": "simple_user",
    "Healthcare Analyst (covidqa)": "healthcare_analyst",
    "Manager (Both Modes)": "manager",
}

MODEL_OPTIONS = ["qwen2.5:7b", "qwen3.5:9b", "gemma3:12b"]

st.set_page_config(page_title="Enterprise Domain RAG", page_icon="🔍", layout="wide")


def _auth_headers() -> dict[str, str]:
    user = st.session_state["user"]
    return {
        "Authorization": f"Bearer {user['access_token']}",
        "X-User-Role": user["role"],
    }


def render_login() -> None:
    st.title("Enterprise Domain-Routed RAG")
    st.caption("Sign in with your account (Supabase Auth when configured, or local dev mode).")

    with st.form("login_form"):
        email = st.text_input("Email", placeholder="e.g., uday@example.com")
        password = st.text_input("Password", type="password", placeholder="Required for Supabase Auth; optional in local dev")
        role_label = st.selectbox("Role (used when Supabase role metadata isn't set)", list(ROLE_OPTIONS.keys()))
        submitted = st.form_submit_button("Sign In", type="primary")

    if submitted:
        if not email.strip():
            st.warning("Please enter your email.")
            return
        try:
            resp = httpx.post(
                f"{API_URL}/login",
                json={"email": email.strip(), "password": password, "role": ROLE_OPTIONS[role_label]},
                timeout=15.0,
            )
            if resp.status_code == 401:
                st.error(resp.json().get("detail", "Invalid credentials."))
                return
            resp.raise_for_status()
            st.session_state["user"] = resp.json()
            st.session_state["messages"] = []
            st.rerun()
        except Exception as exc:
            st.error(f"Could not reach FastAPI backend at {API_URL}: {exc}")


def render_chat() -> None:
    user = st.session_state["user"]

    with st.sidebar:
        st.subheader(f"Signed in: {user['email']}")
        st.info(f"Role: **{user['label']}**\n\nAuth: `{user['auth_provider']}`")

        allowed = user["allowed_domains"]
        if len(allowed) == 1:
            domain = allowed[0]
            st.text_input("Active Mode", value=domain, disabled=True)
        else:
            domain = st.selectbox("Active Mode", allowed, index=allowed.index(user["default_domain"]))

        gen_model = st.selectbox("Generator Model", MODEL_OPTIONS, index=0)
        enable_retry = st.checkbox("Enable completeness retry (slower)", value=False) if domain == "covidqa" else False

        if domain == "simple_rag":
            st.divider()
            st.subheader("Your Document")
            uploaded = st.file_uploader("Upload (.pdf, .txt, .md, .csv)", type=["pdf", "txt", "md", "csv"])
            replace_existing = st.checkbox("Replace previous document", value=True)
            if uploaded is not None and st.button("Index Document", type="primary"):
                with st.spinner(f"Indexing {uploaded.name}..."):
                    try:
                        up_resp = httpx.post(
                            f"{API_URL}/upload",
                            headers=_auth_headers(),
                            files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")},
                            data={"reset": str(replace_existing).lower()},
                            timeout=120.0,
                        )
                        up_resp.raise_for_status()
                        info = up_resp.json()
                        st.success(
                            f"Indexed {info['chunks_indexed']} chunks from `{info['filename']}` "
                            f"via `{info['backend']}` (total: {info['total_chunks']})."
                        )
                    except Exception as exc:
                        st.error(f"Upload failed: {exc}")

        if st.button("Clear Chat"):
            st.session_state["messages"] = []
            st.rerun()

        if st.button("Logout"):
            st.session_state.pop("user", None)
            st.session_state.pop("messages", None)
            st.rerun()

    st.title("Enterprise Knowledge Assistant")
    st.caption(f"Authorized mode: `{domain}` | Backend: `{API_URL}`")

    for msg in st.session_state.get("messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                meta = msg["meta"]
                score_txt = (
                    f" | Score: `{meta['top_rerank_score']}`"
                    if meta.get("top_rerank_score") is not None
                    else ""
                )
                st.caption(
                    f"Mode: `{meta['domain']}` | Store: `{meta['collection']}` | "
                    f"Model: `{meta['gen_model']}` | Latency: `{meta['latency_s']}s` | "
                    f"Retried: `{meta['retried']}`{score_txt}"
                )
                if user.get("can_view_sources", True) and meta["contexts"]:
                    with st.expander(f"Retrieved Passages ({len(meta['contexts'])})"):
                        for idx, (ctx, did) in enumerate(zip(meta["contexts"], meta["doc_ids"]), start=1):
                            st.markdown(f"**[Passage {idx}]** (`{did}`)")
                            st.text(ctx)

    query = st.chat_input(f"Ask a question in {domain}...")
    if not query:
        return

    st.session_state["messages"].append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving evidence and generating answer..."):
            try:
                resp = httpx.post(
                    f"{API_URL}/ask",
                    headers=_auth_headers(),
                    json={
                        "query": query,
                        "domain": domain,
                        "gen_model": gen_model,
                        "enable_retry": enable_retry,
                    },
                    timeout=360.0,
                )
                if resp.status_code in (401, 403):
                    st.error(resp.json().get("detail", "Unauthorized or access denied."))
                    return
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                st.error(f"Request failed: {exc}")
                return

        if data.get("blocked"):
            st.warning(f"**Guardrail (`{data.get('guardrail_rule')}`):** {data['answer']}")
        else:
            st.markdown(data["answer"])
            for w in data.get("guardrail_warnings", []):
                st.warning(w)
        score_txt = (
            f" | Score: `{data['top_rerank_score']}`"
            if data.get("top_rerank_score") is not None
            else ""
        )
        st.caption(
            f"Mode: `{data['domain']}` | Store: `{data['collection']}` | "
            f"Model: `{data['gen_model']}` | Latency: `{data['latency_s']}s` | "
            f"Retried: `{data['retried']}`{score_txt}"
        )
        if user.get("can_view_sources", True) and data["contexts"]:
            with st.expander(f"Retrieved Passages ({len(data['contexts'])})"):
                for idx, (ctx, did) in enumerate(zip(data["contexts"], data["doc_ids"]), start=1):
                    st.markdown(f"**[Passage {idx}]** (`{did}`)")
                    st.text(ctx)

        st.session_state["messages"].append(
            {"role": "assistant", "content": data["answer"], "meta": data}
        )


if "user" not in st.session_state:
    render_login()
else:
    render_chat()
