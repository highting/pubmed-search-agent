import os
import ssl
import sys
import json
import queue
import threading
import re
import certifi
import time
from pathlib import Path
from functools import partial
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from langchain.messages import HumanMessage, SystemMessage
from model_config import get_chat_model

# Import the logic from existing files
# Assuming these files are in the same directory and have the functions exposed as discussed
import run_direct_gen
import run_native_rag
import run_agent_rag

app = Flask(__name__)
SESSIONS_PATH = Path("cache") / "sessions.json"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Load environment variables
load_dotenv()

# Setup SSL
ssl._create_default_https_context = partial(ssl.create_default_context, cafile=certifi.where())

# Initialize LLM globally or lazily
llm = None
direct_agent = None

def get_llm():
    global llm
    if llm is None:
        llm = get_chat_model()
    return llm

def get_streaming_llm():
    return get_chat_model(streaming=True)

def get_direct_agent():
    global direct_agent
    if direct_agent is None:
        direct_agent = get_llm()
    return direct_agent

def int_option(data, name, default, minimum=1, maximum=20):
    try:
        value = int(data.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))

def float_option(data, name, default, minimum=0.0, maximum=10.0):
    try:
        value = float(data.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))

def bool_option(data, name, default=False):
    value = data.get(name, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "on"}
    return bool(value)

def choice_option(data, name, default, allowed):
    value = data.get(name, default)
    return value if value in allowed else default

def load_sessions():
    if not SESSIONS_PATH.exists():
        return []
    try:
        return json.loads(SESSIONS_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []

def save_session_record(record):
    SESSIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    sessions = load_sessions()
    sessions.insert(0, record)
    sessions = sessions[:50]
    SESSIONS_PATH.write_text(json.dumps(sessions, ensure_ascii=False, indent=2), encoding="utf-8")

def build_session_record(query, mode, output, meta=None):
    return {
        "id": str(int(time.time() * 1000)),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "query": query,
        "mode": mode,
        "output": output,
        "meta": meta or {},
    }

def pubmed_url(pmid):
    return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""

def normalize_score(value):
    try:
        return max(0, min(5, int(value)))
    except (TypeError, ValueError):
        return 0

def parse_score_response(text):
    text = ensure_string(text).strip()
    match = re.search(r"\{[\s\S]*\}", text)
    candidate = match.group(0) if match else text
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        data = {}
        for key in ("overall", "accuracy", "evidence", "completeness", "safety"):
            key_match = re.search(rf'"?{key}"?\s*[:：]\s*"?([0-5])"?', candidate, flags=re.IGNORECASE)
            if key_match:
                data[key] = int(key_match.group(1))
        comment_match = re.search(r'"?comment"?\s*[:：]\s*"([\s\S]*?)"\s*(?:[,}}]|$)', candidate, flags=re.IGNORECASE)
        if comment_match:
            data["comment"] = comment_match.group(1)
        else:
            cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", candidate)
            data["comment"] = cleaned[:120] if cleaned else "评分返回格式不标准，已尽量解析分数。"
        return data

def score_answer(query, mode, output, sources):
    if not output.strip():
        return {"overall": 0, "accuracy": 0, "evidence": 0, "completeness": 0, "safety": 0, "comment": "没有生成答案。"}
    prompt = (
        "请为下面的医学问答结果打分。每个维度从 1 到 5 分，评价维度包括：准确性、证据使用、完整性、医学安全性。"
        "必须只返回紧凑 JSON，key 必须是 overall, accuracy, evidence, completeness, safety, comment。"
        "comment 必须使用中文，控制在 80 字以内，指出主要优点或问题。\n\n"
        f"模式: {mode}\n问题: {query}\n文献数量: {len(sources)}\n答案:\n{output[:4000]}"
    )
    try:
        response = get_llm().invoke([HumanMessage(content=prompt)])
        text = ensure_string(response.content).strip()
        data = parse_score_response(text)

        comment = re.sub(r"[\x00-\x1f\x7f]+", " ", ensure_string(data.get("comment", ""))).strip()
        if len(comment) > 260:
            comment = comment[:257].rstrip(" .,;:") + "..."
        return {
            "overall": normalize_score(data.get("overall")),
            "accuracy": normalize_score(data.get("accuracy")),
            "evidence": normalize_score(data.get("evidence")),
            "completeness": normalize_score(data.get("completeness")),
            "safety": normalize_score(data.get("safety")),
            "comment": comment,
        }
    except Exception as e:
        return {"overall": 0, "accuracy": 0, "evidence": 0, "completeness": 0, "safety": 0, "comment": f"评分失败：{e}"}

def extract_pico(query):
    prompt = (
        "Extract PICO concepts for a PubMed search. Return compact JSON only with keys "
        "population, intervention, comparison, outcome, query_focus. Use short biomedical terms; "
        "use empty strings when unknown.\n\n"
        f"Question: {query}"
    )
    fallback = {
        "population": "",
        "intervention": "",
        "comparison": "",
        "outcome": "",
        "query_focus": query,
    }
    try:
        response = get_llm().invoke([HumanMessage(content=prompt)])
        text = ensure_string(response.content).strip()
        match = re.search(r"\{[\s\S]*\}", text)
        data = json.loads(match.group(0) if match else text)
        return {key: ensure_string(data.get(key, "")).strip() for key in fallback}
    except Exception:
        return fallback

def source_payload(item):
    return {
        "title": item.get("title", ""),
        "pmid": item.get("pmid") or item.get("url", ""),
        "date": item.get("date", {}),
        "journal": item.get("journal", ""),
        "match_score": item.get("match_score"),
        "match_reason": item.get("match_reason", ""),
        "pico_matches": item.get("pico_matches", {}),
        "publication_types": item.get("publication_types", []),
        "mesh_terms": item.get("mesh_terms", [])[:8],
    }

def report_markdown(session):
    meta = session.get("meta", {})
    sources = meta.get("sources", [])
    search_queries = meta.get("search_queries", [])
    score = meta.get("score", {})
    lines = [
        "# PubMed Agent Report",
        "",
        f"- Time: {session.get('created_at', '')}",
        f"- Mode: {session.get('mode', '')}",
        f"- Question: {session.get('query', '')}",
        "",
        "## Answer",
        "",
        session.get("output", ""),
        "",
    ]
    if score:
        lines.extend([
            "## Quality Score",
            "",
            f"- Overall: {score.get('overall', 0)}/5",
            f"- Accuracy: {score.get('accuracy', 0)}/5",
            f"- Evidence: {score.get('evidence', 0)}/5",
            f"- Completeness: {score.get('completeness', 0)}/5",
            f"- Safety: {score.get('safety', 0)}/5",
            f"- Comment: {score.get('comment', '')}",
            "",
        ])
    if search_queries:
        lines.extend(["## Search Queries", ""])
        lines.extend([f"- {query}" for query in search_queries])
        lines.append("")
    if meta.get("pico"):
        lines.extend(["## PICO", ""])
        for key, value in meta["pico"].items():
            lines.append(f"- {key}: {value}")
        lines.append("")
    if sources:
        lines.extend(["## PubMed Sources", ""])
        for item in sources:
            pmid = item.get("pmid", "")
            title = item.get("title", "")
            score = item.get("match_score")
            score_text = f" score={score}/10;" if score is not None else ""
            reason = item.get("match_reason", "")
            reason_text = f" {reason};" if reason else ""
            lines.append(f"- PMID {pmid}:{score_text}{reason_text} {title} {pubmed_url(pmid)}")
    return "\n".join(lines).strip() + "\n"

def ensure_string(response):
    """
    Ensure the response is a string.
    If it's a list (e.g. multimodal content), join the text parts.
    If it's an object, cast to string.
    """
    if isinstance(response, str):
        return response
    
    # Handle list content (common in multimodal responses)
    if isinstance(response, list):
        # extracted text from list of dicts if possible
        texts = []
        for item in response:
            if isinstance(item, dict) and 'text' in item:
                texts.append(item['text'])
            elif isinstance(item, str):
                texts.append(item)
            else:
                texts.append(str(item))
        return "\n".join(texts)
    
    return str(response)

def sse_event(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

def clean_agent_trace(text):
    text = ensure_string(text)
    text = re.sub(r"\n?<\|begin_search_result\|>[\s\S]*?<\|end_search_result\|>\n?", "\n", text)
    text = re.sub(r"\n?<\|begin_full_page\|>[\s\S]*?<\|end_full_page\|>\n?", "\n", text)
    text = re.sub(r"<\|begin_search_query\|>([\s\S]*?)<\|end_search_query\|>", r"Search query: \1", text)
    text = re.sub(r"<\|begin_url\|>([\s\S]*?)<\|end_url\|>", r"Fetch PMID: \1", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    boxed = re.search(r"\\boxed\{([\s\S]*?)\}\s*$", text)
    if boxed:
        answer = boxed.group(1).strip()
        without_boxed = text[:boxed.start()].strip()
        if without_boxed:
            return f"{without_boxed}\n\nFinal answer:\n{answer}"
        return f"Final answer:\n{answer}"
    return text or "Agent finished without a readable final answer."

def extract_last_boxed(text):
    text = ensure_string(text)
    starts = [match.end() for match in re.finditer(r"\\boxed\{", text)]
    for start in reversed(starts):
        depth = 1
        index = start
        while index < len(text):
            char = text[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start:index].strip()
            index += 1
    return None

def agent_final_answer(text):
    text = ensure_string(text)
    boxed_answer = extract_last_boxed(text)
    if boxed_answer:
        return boxed_answer

    cleaned = clean_agent_trace(text)
    paragraphs = [part.strip() for part in cleaned.split("\n\n") if part.strip()]
    if paragraphs:
        return paragraphs[-1]
    return "Agent finished without a readable final answer."

def extract_display_final_answer(output):
    text = ensure_string(output).strip()
    marker_match = re.search(r"Final answer\s*:?\s*([\s\S]*)$", text, flags=re.IGNORECASE)
    if marker_match:
        final = marker_match.group(1).strip()
        if final:
            return final
    return agent_final_answer(text)

def stream_chat(messages):
    for chunk in get_streaming_llm().stream(messages):
        content = getattr(chunk, "content", "")
        if isinstance(content, list):
            content = "".join(str(part.get("text", part)) if isinstance(part, dict) else str(part) for part in content)
        if content:
            yield sse_event("token", {"text": content})

def direct_stream(query):
    yield sse_event("stage", {"step": "direct", "label": "Direct generation", "detail": "Sending the question straight to the model."})
    yield from stream_chat([HumanMessage(content=query)])
    yield sse_event("done", {"step": "direct"})

def native_rag_stream(query, top_k_value=3, candidate_count=30, min_match_score=0.0, sort_order="relevance", require_pmc=False, use_pico=True):
    if use_pico:
        yield sse_event("stage", {"step": "search", "label": "PICO query", "detail": "Extracting biomedical concepts for PubMed."})
        pico = extract_pico(query)
        structured_query = run_native_rag.build_title_abstract_query(query, pico)
    else:
        pico = {
            "population": "",
            "intervention": "",
            "comparison": "",
            "outcome": "",
            "query_focus": query,
        }
        structured_query = query
    candidate_count = max(top_k_value, candidate_count)
    yield sse_event("query", {
        "mode": "native",
        "query": structured_query,
        "pico": pico,
        "candidate_count": candidate_count,
        "min_match_score": min_match_score,
        "sort_order": sort_order,
        "require_pmc": require_pmc,
    })
    yield sse_event("stage", {"step": "search", "label": "PubMed search", "detail": f"Retrieving {candidate_count} {sort_order}-sorted candidates."})
    results = run_native_rag.web_search(structured_query, num_result=candidate_count, sort=sort_order, require_pmc=require_pmc)
    if not results and structured_query != query:
        yield sse_event("stage", {"step": "search", "label": "PubMed fallback", "detail": "Structured query returned no records; retrying the original question."})
        results = run_native_rag.web_search(query, num_result=candidate_count, sort=sort_order, require_pmc=require_pmc)
    candidates = run_native_rag.extract_relevant_info(results)
    ranked_info = run_native_rag.rerank_articles(query, candidates, pico=pico)
    if min_match_score > 0:
        ranked_info = [item for item in ranked_info if item.get("match_score", 0) >= min_match_score]
    relevant_info = ranked_info[:top_k_value]
    yield sse_event("sources", {
        "count": len(relevant_info),
        "candidate_count": len(candidates),
        "items": [source_payload(item) for item in relevant_info],
    })

    unique_urls = []
    url_snippets_map = {}
    for info in relevant_info:
        url = info["url"]
        if url not in unique_urls:
            unique_urls.append(url)
        focus = " ".join(str(value) for value in pico.values() if value) or query
        url_snippets_map[url] = focus

    yield sse_event("stage", {"step": "fetch", "label": "Fetch full text", "detail": f"Fetching {len(unique_urls)} PMC/PubMed documents."})
    fetched_contents = run_native_rag.fetch_page_content(unique_urls, snippets=url_snippets_map)

    formatted_documents = ""
    for i, doc_info in enumerate(relevant_info):
        url = doc_info["url"]
        raw_context = fetched_contents.get(url, "")
        success, context = run_native_rag.extract_snippet_with_context(raw_context, query, context_chars=1000)
        if not success:
            context = raw_context[:1000]
        formatted_documents += f"Document {i + 1}:\n"
        formatted_documents += f"Title: {doc_info.get('title', '')}\n"
        formatted_documents += f"PMID: {url}\n"
        formatted_documents += f"Journal: {doc_info.get('journal', '')}\n"
        formatted_documents += f"Publication date: {doc_info.get('date', {})}\n"
        formatted_documents += f"Match score: {doc_info.get('match_score', 0)}/10\n"
        formatted_documents += f"Match reason: {doc_info.get('match_reason', '')}\n"
        formatted_documents += f"PICO matches: {doc_info.get('pico_matches', {})}\n"
        formatted_documents += f"Abstract: {doc_info.get('snippet', '')[:1600]}\n"
        formatted_documents += f"Question focus: {query}\n"
        formatted_documents += f"Content: {context}\n\n"

    yield sse_event("stage", {"step": "synthesize", "label": "Evidence synthesis", "detail": "Asking the model to answer with retrieved evidence."})
    full_prompt = (
        "You are a knowledgeable biomedical assistant. Use the provided PubMed documents to answer the user's question.\n\n"
        f"Question:\n{query}\n\n"
        f"PICO/query focus:\n{json.dumps(pico, ensure_ascii=False)}\n\n"
        f"Documents:\n{formatted_documents}\n\n"
        "Prioritize documents with higher match scores. If the retrieved evidence is weak or indirect, say so explicitly. "
        "Answer clearly, cite PMIDs inline, mention evidence limits, and include practical medical caution when appropriate."
    )
    yield from stream_chat([SystemMessage(content=full_prompt), HumanMessage(content=query)])
    yield sse_event("done", {"step": "native"})

def agent_rag_stream(query):
    yield from agent_rag_stream_with_options(query, search_limit=5, max_turn=10, result_top_k=6)

def agent_rag_stream_with_options(query, search_limit, max_turn, result_top_k):
    yield sse_event("stage", {"step": "agent", "label": "Agentic RAG", "detail": "Running the Search-o1 style search loop. This method streams progress and returns the final trace."})
    events = queue.Queue()

    def progress(event, data):
        events.put((event, data))

    def worker():
        try:
            result = run_agent_rag.rag_agent_main(
                query,
                get_llm(),
                progress_callback=progress,
                search_limit=search_limit,
                max_turn=max_turn,
                result_top_k=result_top_k,
            )
            events.put(("token", {"text": "\n\nFinal answer\n" + agent_final_answer(result)}))
            events.put(("done", {"step": "agent"}))
        except Exception as e:
            events.put(("error", {"message": str(e)}))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    while True:
        event, data = events.get()
        yield sse_event(event, data)
        if event in {"done", "error"}:
            break

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/health', methods=['GET'])
def api_health():
    load_dotenv(override=True)
    checks = []

    def add(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    model = os.getenv("LLM_MODEL_ID", "")
    base_url = os.getenv("LLM_BASE_URL", "")
    llm_key = os.getenv("LLM_API_KEY", "")
    pubmed_key = os.getenv("PUBMED_API_KEY", "")
    pubmed_email = os.getenv("PUBMED_EMAIL", "")

    add("LLM model", bool(model), model or "missing")
    add("LLM base URL", bool(base_url), base_url or "missing")
    add("LLM API key", bool(llm_key), "configured" if llm_key else "missing")
    add("PubMed API key", bool(pubmed_key), "configured" if pubmed_key else "missing")
    add("PubMed email", bool(pubmed_email and "example.com" not in pubmed_email), pubmed_email or "missing")

    try:
        response = get_llm().invoke([HumanMessage(content="Reply with OK only.")])
        add("LLM connectivity", "OK" in ensure_string(response.content), ensure_string(response.content)[:80])
    except Exception as e:
        add("LLM connectivity", False, str(e))

    try:
        results = run_native_rag.web_search("cancer", num_result=1)
        add("PubMed connectivity", bool(results), f"{len(results)} result(s)")
    except Exception as e:
        add("PubMed connectivity", False, str(e))

    return jsonify({"ok": all(item["ok"] for item in checks), "checks": checks})

@app.route('/api/sessions', methods=['GET'])
def api_sessions():
    return jsonify({"sessions": load_sessions()})

@app.route('/api/sessions', methods=['DELETE'])
def api_clear_sessions():
    SESSIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SESSIONS_PATH.write_text("[]", encoding="utf-8")
    return jsonify({"ok": True, "sessions": []})

@app.route('/api/sessions/<session_id>/report.md', methods=['GET'])
def api_session_report(session_id):
    session = next((item for item in load_sessions() if item.get("id") == session_id), None)
    if not session:
        return jsonify({"error": "Session not found"}), 404
    filename = f"pubmed-agent-report-{session_id}.md"
    return Response(
        report_markdown(session),
        mimetype="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )

@app.route('/api/direct', methods=['POST'])
def api_direct():
    data = request.json
    query = data.get('query')
    if not query:
        return jsonify({'error': 'No query provided'}), 400
    
    try:
        agent = get_direct_agent()
        message = {"messages": [HumanMessage(content=query)]}
        response = run_direct_gen.direct_main(message, agent)
        print(f"Direct response type: {type(response)}")
        print(f"Direct response content: {response}")
        return jsonify({'result': ensure_string(response)})
    except Exception as e:
        print(f"Error in direct: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/native_rag', methods=['POST'])
def api_native_rag():
    data = request.json
    query = data.get('query')
    if not query:
        return jsonify({'error': 'No query provided'}), 400
    
    try:
        response = run_native_rag.native_rag_main(query, get_llm())
        print(f"Native response type: {type(response)}")
        return jsonify({'result': ensure_string(response)})
    except Exception as e:
        print(f"Error in native: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/agent_rag', methods=['POST'])
def api_agent_rag():
    data = request.json
    query = data.get('query')
    if not query:
        return jsonify({'error': 'No query provided'}), 400
    
    try:
        # rag_agent_main returns the final output string
        response = run_agent_rag.rag_agent_main(query, get_llm())
        print(f"Agent response type: {type(response)}")
        return jsonify({'result': ensure_string(response)})
    except Exception as e:
        print(f"Error in agent: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/stream/<mode>', methods=['POST'])
def api_stream(mode):
    data = request.json or {}
    query = data.get('query')
    if not query:
        return jsonify({'error': 'No query provided'}), 400
    top_k_value = int_option(data, "top_k", 3, 1, 10)
    native_candidate_count = int_option(data, "native_candidate_count", 30, 5, 100)
    native_min_match_score = float_option(data, "native_min_match_score", 0, 0, 10)
    native_sort_order = choice_option(data, "native_sort_order", "relevance", {"relevance", "pub date"})
    native_require_pmc = bool_option(data, "native_require_pmc", False)
    native_use_pico = bool_option(data, "native_use_pico", True)
    agent_top_k = int_option(data, "agent_top_k", 6, 1, 10)
    agent_search_limit = int_option(data, "agent_search_limit", 5, 1, 10)
    agent_max_turn = int_option(data, "agent_max_turn", 10, 1, 20)

    def generate():
        output_parts = []
        sources = []
        search_queries = []
        done_chunk = None
        meta = {
            "top_k": top_k_value,
            "native_candidate_count": native_candidate_count,
            "native_min_match_score": native_min_match_score,
            "native_sort_order": native_sort_order,
            "native_require_pmc": native_require_pmc,
            "native_use_pico": native_use_pico,
            "agent_top_k": agent_top_k,
            "agent_search_limit": agent_search_limit,
            "agent_max_turn": agent_max_turn,
            "search_queries": [],
        }
        try:
            if mode == "direct":
                for chunk in direct_stream(query):
                    if chunk.startswith("event: done"):
                        done_chunk = chunk
                        continue
                    if chunk.startswith("event: sources"):
                        try:
                            sources = json.loads(chunk.split("data: ", 1)[1]).get("items", [])
                        except Exception:
                            pass
                    if chunk.startswith("event: token"):
                        try:
                            output_parts.append(json.loads(chunk.split("data: ", 1)[1])["text"])
                        except Exception:
                            pass
                    yield chunk
            elif mode == "native":
                for chunk in native_rag_stream(
                    query,
                    top_k_value=top_k_value,
                    candidate_count=native_candidate_count,
                    min_match_score=native_min_match_score,
                    sort_order=native_sort_order,
                    require_pmc=native_require_pmc,
                    use_pico=native_use_pico,
                ):
                    if chunk.startswith("event: done"):
                        done_chunk = chunk
                        continue
                    if chunk.startswith("event: sources"):
                        try:
                            sources = json.loads(chunk.split("data: ", 1)[1]).get("items", [])
                        except Exception:
                            pass
                    if chunk.startswith("event: query"):
                        try:
                            payload = json.loads(chunk.split("data: ", 1)[1])
                            if payload.get("query"):
                                search_queries.append(payload["query"])
                            if payload.get("pico"):
                                meta["pico"] = payload["pico"]
                        except Exception:
                            pass
                    if chunk.startswith("event: token"):
                        try:
                            output_parts.append(json.loads(chunk.split("data: ", 1)[1])["text"])
                        except Exception:
                            pass
                    yield chunk
            elif mode == "agent":
                for chunk in agent_rag_stream_with_options(query, agent_search_limit, agent_max_turn, agent_top_k):
                    if chunk.startswith("event: done"):
                        done_chunk = chunk
                        continue
                    if chunk.startswith("event: stage"):
                        try:
                            detail = json.loads(chunk.split("data: ", 1)[1]).get("detail", "")
                            prefix = "Searching PubMed for: "
                            if detail.startswith(prefix):
                                search_queries.append(detail[len(prefix):])
                        except Exception:
                            pass
                    if chunk.startswith("event: sources"):
                        try:
                            for item in json.loads(chunk.split("data: ", 1)[1]).get("items", []):
                                if item.get("pmid") and item.get("pmid") not in {src.get("pmid") for src in sources}:
                                    sources.append(item)
                        except Exception:
                            pass
                    if chunk.startswith("event: token"):
                        try:
                            output_parts.append(json.loads(chunk.split("data: ", 1)[1])["text"])
                        except Exception:
                            pass
                    yield chunk
            else:
                yield sse_event("error", {"message": f"Unknown mode: {mode}"})
                return
            output = "".join(output_parts)
            meta["sources"] = sources
            meta["search_queries"] = search_queries
            score_target = extract_display_final_answer(output) if mode == "agent" else output
            if mode == "agent":
                meta["final_answer"] = score_target
            meta["score"] = score_answer(query, mode, score_target, sources)
            yield sse_event("score", meta["score"])
            save_session_record(build_session_record(query, mode, output, meta))
            if done_chunk:
                yield done_chunk
        except Exception as e:
            yield sse_event("error", {"message": str(e)})

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

if __name__ == '__main__':
    app.run(debug=False, port=5000, use_reloader=False)
