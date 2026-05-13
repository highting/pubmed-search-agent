import re
import string
import time
import jieba
import requests
import concurrent.futures
from datetime import datetime
from pubmed_utils.pubmed_search import PubMedSearch
from pubmed_utils.pubmed_fetch import PubMedFetch
from typing import Tuple, Optional, List, Dict, Any
import asyncio
from tqdm import tqdm
from concurrent.futures.thread import ThreadPoolExecutor


def web_search(query, num_result=10, sort="relevance", require_pmc=False) -> List[Dict[str, Any]]:
    """
    Perform a web search using PubMedSearch.
    :param query:
    :param num_result: return number of results
    :return: JSON response from the PubMedSearch API.
    """
    results = asyncio.run(PubMedSearch().search_articles(query, num_result, sort=sort, require_pmc=require_pmc))
    return results


def extract_relevant_info(search_results: List[Dict[str, Any]]):
    """
    Extract relevant information from Bing search results.

    Args:
        search_results (dict): JSON response from the Bing Web Search API.

    Returns:
        list: A list of dictionaries containing the extracted information.
    """
    useful_info = []

    for id, result in enumerate(search_results):
        info = {
            'id': id + 1,  # Increment id for easier subsequent operations
            'title': result.get('title', ''),
            'pmid': result.get('pmid', ''),
            'url': result['pmid'],
            'date': result.get('publication_date', {}),
            'snippet': result.get('abstract', ''),  # Remove HTML tags
            'journal': result.get('journal', ''),
            'mesh_terms': result.get('mesh_terms', []),
            'publication_types': result.get('publication_types', []),
            'doi': result.get('doi', ''),
            'pmc_id': result.get('pmc_id', ''),
            # Add context content to the information
            'context': ''  # Reserved field to be filled later
        }
        useful_info.append(info)

    return useful_info

BIOMED_STOPWORDS = {
    "about", "after", "against", "also", "among", "analysis", "analyse", "analyze", "and", "are", "article",
    "between", "brief", "can", "clinical", "compare", "does", "effect", "effects", "for", "from", "give",
    "has", "have", "how", "impact", "in", "into", "is", "latest", "literature", "meta", "of", "on", "or",
    "overview", "paper", "patients", "recent", "relationship", "research", "review", "risk", "study",
    "studies", "systematic", "the", "therapy", "treatment", "trial", "trials", "type", "vs", "what", "whether",
    "with", "without", "years",
}

LOW_VALUE_TYPES = {
    "retracted publication": 10.0,
    "published erratum": 3.0,
    "comment": 1.5,
    "editorial": 1.5,
    "letter": 1.2,
    "case reports": 0.8,
}

HIGH_VALUE_TYPES = {
    "meta-analysis": 1.0,
    "systematic review": 1.0,
    "randomized controlled trial": 0.9,
    "clinical trial": 0.7,
    "practice guideline": 0.7,
    "guideline": 0.7,
    "review": 0.35,
}


def normalize_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def tokenize_keywords(text: Any, limit: int = 14) -> List[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", normalize_text(text))
    seen = set()
    terms = []
    for word in words:
        word = word.strip("-")
        if word in BIOMED_STOPWORDS or word in seen:
            continue
        seen.add(word)
        terms.append(word)
        if len(terms) >= limit:
            break
    return terms


def publication_year(date_info: Any) -> Optional[int]:
    if isinstance(date_info, dict):
        year = date_info.get("year")
    else:
        year = date_info
    try:
        return int(year)
    except (TypeError, ValueError):
        return None


def build_title_abstract_query(user_query: str, pico: Optional[Dict[str, Any]] = None) -> str:
    """Build a PubMed-friendly query that favors Title/Abstract and MeSH matching."""
    groups = []
    pico = pico or {}
    for key in ("population", "intervention", "comparison", "outcome"):
        value = pico.get(key)
        if isinstance(value, list):
            terms = [str(v).strip() for v in value if str(v).strip()]
        elif value:
            terms = [str(value).strip()]
        else:
            terms = []
        if terms:
            quoted = []
            for term in terms[:3]:
                safe = term.replace('"', "")
                quoted.append(f'"{safe}"[Title/Abstract]')
                quoted.append(f'"{safe}"[MeSH Terms]')
            groups.append("(" + " OR ".join(quoted) + ")")

    if groups:
        return " AND ".join(groups[:4])

    terms = tokenize_keywords(user_query, limit=6)
    if not terms:
        return user_query
    return " AND ".join(f'("{term}"[Title/Abstract] OR "{term}"[MeSH Terms])' for term in terms[:5])


def score_article_relevance(query: str, item: Dict[str, Any], pico: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    title = normalize_text(item.get("title"))
    abstract = normalize_text(item.get("snippet"))
    mesh_terms = [normalize_text(term) for term in item.get("mesh_terms", [])]
    mesh_text = " ".join(mesh_terms)
    publication_types = [normalize_text(t) for t in item.get("publication_types", [])]
    type_text = " ".join(publication_types)
    query_terms = tokenize_keywords(query, limit=12)

    title_hits = [term for term in query_terms if term in title]
    abstract_hits = [term for term in query_terms if term in abstract]
    mesh_hits = [term for term in query_terms if term in mesh_text]

    score = 0.0
    score += min(3.0, len(title_hits) * 0.85)
    score += min(2.5, len(abstract_hits) * 0.35)
    score += min(2.0, len(mesh_hits) * 0.6)

    pico_matches = {}
    pico_score = 0.0
    pico = pico or {}
    for label, key in (("P", "population"), ("I", "intervention"), ("C", "comparison"), ("O", "outcome")):
        raw_value = pico.get(key)
        if not raw_value:
            continue
        values = raw_value if isinstance(raw_value, list) else [raw_value]
        matches = []
        for value in values:
            value_text = normalize_text(value)
            if not value_text:
                continue
            value_terms = tokenize_keywords(value_text, limit=5) or [value_text]
            if value_text in title or any(term in title for term in value_terms):
                matches.append(str(value))
                pico_score += 0.8
            elif value_text in abstract or value_text in mesh_text or any(term in abstract or term in mesh_text for term in value_terms):
                matches.append(str(value))
                pico_score += 0.45
        if matches:
            pico_matches[label] = matches[:3]
    score += min(2.0, pico_score)

    year = publication_year(item.get("date"))
    current_year = datetime.now().year
    if year:
        age = max(0, current_year - year)
        score += max(0.0, 1.0 - (age / 12.0))

    evidence_boost = 0.0
    evidence_type = ""
    for pub_type, boost in HIGH_VALUE_TYPES.items():
        if pub_type in type_text:
            evidence_boost = max(evidence_boost, boost)
            evidence_type = pub_type
    score += evidence_boost

    low_value_reason = ""
    for pub_type, penalty in LOW_VALUE_TYPES.items():
        if pub_type in type_text or pub_type in title:
            score -= penalty
            low_value_reason = pub_type
            break

    if query_terms and not title_hits and len(abstract_hits) < 2:
        score -= 1.2
    if "No abstract available".lower() in abstract:
        score -= 0.8

    reasons = []
    if title_hits:
        reasons.append("title: " + ", ".join(title_hits[:4]))
    if abstract_hits:
        reasons.append("abstract: " + ", ".join(abstract_hits[:4]))
    if mesh_hits:
        reasons.append("MeSH: " + ", ".join(mesh_hits[:4]))
    if pico_matches:
        reasons.append("PICO: " + ", ".join(sorted(pico_matches.keys())))
    if year:
        reasons.append(f"year: {year}")
    if evidence_type:
        reasons.append(f"type: {evidence_type}")
    if low_value_reason:
        reasons.insert(0, f"penalty: {low_value_reason}")
    if not reasons:
        reasons.append("weak lexical/PICO match")

    return {
        "match_score": round(max(0.0, min(10.0, score)), 2),
        "match_reason": "; ".join(reasons[:5]),
        "pico_matches": pico_matches,
        "year": year,
        "evidence_type": evidence_type,
    }


def rerank_articles(query: str, articles: List[Dict[str, Any]], pico: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    ranked = []
    for item in articles:
        scored = dict(item)
        scored.update(score_article_relevance(query, item, pico=pico))
        ranked.append(scored)
    ranked.sort(key=lambda x: (x.get("match_score", 0), x.get("year") or 0), reverse=True)
    for idx, item in enumerate(ranked, start=1):
        item["id"] = idx
    return ranked

def remove_punctuation(text: str) -> str:
    """Remove punctuation from the text."""
    return text.translate(str.maketrans("", "", string.punctuation))


def f1_score(true_set: set, pred_set: set) -> float:
    """Calculate the F1 score between two sets of words."""
    intersection = len(true_set.intersection(pred_set))
    if not intersection:
        return 0.0
    precision = intersection / float(len(pred_set))
    recall = intersection / float(len(true_set))
    return 2 * (precision * recall) / (precision + recall)


def extract_snippet_with_context(full_text: str, snippet: str, context_chars: int = 2500) -> Tuple[bool, str]:
    """
    Extract the sentence that best matches the snippet and its context from the full text.

    Args:
        full_text (str): The full text extracted from the webpage.
        snippet (str): The snippet to match.
        context_chars (int): Number of characters to include before and after the snippet.

    Returns:
        Tuple[bool, str]: The first element indicates whether extraction was successful, the second element is the extracted context.
    """
    try:
        full_text = full_text[:50000]

        snippet = snippet.lower()
        snippet = remove_punctuation(snippet)
        # snippet_words = set(snippet.split())
        snippet_words = set(jieba.lcut_for_search(snippet))

        best_sentence = None
        best_f1 = 0.2

        sentences = re.split(r'(?<=[。？！]) +', full_text)  # Split sentences using regex, supporting ., !, ? endings
        # sentences = sent_tokenize(full_text)  # Split sentences using nltk's sent_tokenize

        for sentence in sentences:
            key_sentence = sentence.lower()
            key_sentence = remove_punctuation(key_sentence)
            # sentence_words = set(key_sentence.split())
            sentence_words = set(jieba.lcut_for_search(key_sentence))
            f1 = f1_score(snippet_words, sentence_words)
            if f1 > best_f1:
                best_f1 = f1
                best_sentence = sentence

        if best_sentence:
            para_start = full_text.find(best_sentence)
            para_end = para_start + len(best_sentence)
            start_index = max(0, para_start - context_chars)
            end_index = min(len(full_text), para_end + context_chars)
            context = full_text[start_index:end_index]
            return True, context
        else:
            # If no matching sentence is found, return the first context_chars*2 characters of the full text
            return False, full_text[:context_chars * 2]
    except Exception as e:
        return False, f"Failed to extract snippet context due to {str(e)}"


def extract_text_from_pmid(pmid, snippet: Optional[str] = None):
    """
    Extract text from a pmid. If a snippet is provided, extract the context related to it.

    Args:
        pmid (str): pmid of a article.
        use_jina (bool): Whether to use Jina for extraction.
        snippet (Optional[str]): The snippet to search for.

    Returns:
        str: Extracted text or context.
    """
    try:
        text = asyncio.run(PubMedFetch().get_full_text(pmid=pmid))
        # 返回text包括摘要和正文，去掉摘要部分 ABSTRACT 为摘要标志  MAIN TEXT为正文标志
        # 去掉ABSTRACT开头到MAIN TEXT开头的部分
        main_text_index = text.find("MAIN TEXT")
        if main_text_index != -1:
            text = text[main_text_index + len("MAIN TEXT"):]

        # print(text)

        if snippet:
            success, context = extract_snippet_with_context(text, snippet)
            if success:
                return context
            else:
                return text
        else:
            # If no snippet is provided, return directly
            return text[:8000]
    except requests.exceptions.HTTPError as http_err:
        return f"HTTP error occurred: {http_err}"
    except requests.exceptions.ConnectionError:
        return "Error: Connection error occurred"
    except requests.exceptions.Timeout:
        return "Error: Request timed out after 20 seconds"
    except Exception as e:
        return f"Unexpected error: {str(e)}"

def fetch_page_content(urls, max_workers=4, snippets: Optional[dict] = None):
    """
    Concurrently fetch content from multiple URLs.

    Args:
        urls (list): List of URLs to scrape.
        max_workers (int): Maximum number of concurrent threads.
        use_jina (bool): Whether to use Jina for extraction.
        snippets (Optional[dict]): A dictionary mapping URLs to their respective snippets.

    Returns:
        dict: A dictionary mapping URLs to the extracted content or context.
    """
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Use tqdm to display a progress bar
        futures = {
            executor.submit(extract_text_from_pmid, url, snippets.get(url) if snippets else None): url
            for url in urls
        }
        for future in tqdm(concurrent.futures.as_completed(futures), desc="Fetching URLs", total=len(urls)):
            url = futures[future]
            try:
                data = future.result()
                results[url] = data
            except Exception as exc:
                results[url] = f"Error fetching {url}: {exc}"
            time.sleep(0.2)  # Simple rate limiting
    return results
