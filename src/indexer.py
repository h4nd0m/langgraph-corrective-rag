from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import requests
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

DEFAULT_DOCS_URL = "https://docs.langchain.com/llms-full.txt"
DEFAULT_LLMS_INDEX_URL = "https://docs.langchain.com/llms.txt"
DEFAULT_RAW_PATH = "data/llms-full.txt"
DEFAULT_INDEX_DIR = "faiss_langgraph_index"

_PAGE_RE = re.compile(r"(?m)^(?:# [^\n]+\n+)?(?:Source|URL):\s*(https?://\S+)")
_TITLE_RE = re.compile(r"(?m)^#\s+(.+)$")
_FOOTER_RE = re.compile(r"(?s)\n\*{3,}\s*\n+\[Connect these docs\].*$")
_EXCLUDED_URL_PARTS = ("/javascript/", "/js/", "typescript")


def _fetch_from_llms_txt(index_url: str = DEFAULT_LLMS_INDEX_URL) -> str:
    index_text = requests.get(index_url, timeout=30).text
    links = re.findall(r"\[([^\]]+)\]\((https?://[^\s\)]+)\)", index_text)

    seen: set[str] = set()
    targets: list[tuple[str, str, str]] = []
    for title, url in links:
        url_l = url.lower()
        if "langgraph" in url_l and not any(b in url_l for b in _EXCLUDED_URL_PARTS):
            if url not in seen:
                seen.add(url)
                md_url = url if url.endswith(".md") else f"{url.rstrip('/')}.md"
                targets.append((title.strip(), url, md_url))

    def _get_md(item: tuple[str, str, str]) -> str | None:
        title, url, md_url = item
        for candidate in (md_url, url):
            try:
                r = requests.get(candidate, timeout=20)
                if r.status_code == 200 and len(r.text.strip()) > 100:
                    body = r.text.strip()
                    header = "" if body.startswith("# ") else f"# {title}\n"
                    return f"{header}Source: {url}\n\n{body}"
            except Exception:
                continue
        return None

    with ThreadPoolExecutor(max_workers=10) as pool:
        pages = [p for p in pool.map(_get_md, targets) if p]

    if not pages:
        raise RuntimeError("Не удалось загрузить страницы LangGraph ни из llms-full.txt, ни из llms.txt")

    return "\n\n".join(pages)


def download_raw_docs(
    url: str = DEFAULT_DOCS_URL,
    save_path: str = DEFAULT_RAW_PATH,
    force: bool = False,
) -> str:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if force or not path.exists():
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with path.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        f.write(chunk)
            text = path.read_text(encoding="utf-8")
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 404:
                text = _fetch_from_llms_txt()
                path.write_text(text, encoding="utf-8")
            else:
                raise
    else:
        text = path.read_text(encoding="utf-8")

    return text


def extract_langgraph_pages(raw_text: str) -> list[dict[str, str]]:
    matches = list(_PAGE_RE.finditer(raw_text))
    pages: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for i, m in enumerate(matches):
        url = m.group(1).strip()
        url_l = url.lower()

        if "langgraph" not in url_l or url in seen_urls:
            continue
        if any(bad in url_l for bad in _EXCLUDED_URL_PARTS):
            continue

        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_text)
        content = _FOOTER_RE.sub("", raw_text[start:end]).strip()

        if len(content) <= 100:
            continue

        title_match = _TITLE_RE.search(content)
        title = title_match.group(1).strip() if title_match else url.rstrip("/").split("/")[-1]

        seen_urls.add(url)
        pages.append({"title": title, "source": url, "content": content})

    return pages


def chunk_documents(
    pages: list[dict[str, str]],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    min_chunk_len: int = 80,
) -> list[Document]:
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n#### ", "\n\n", "\n", " ", ""],
    )

    chunks: list[Document] = []
    for page in pages:
        md_splits = md_splitter.split_text(page["content"])
        for split in md_splits:
            header_path = " > ".join(
                split.metadata[h] for h in ("h1", "h2", "h3") if h in split.metadata
            )
            split.metadata.update({
                "title": page["title"],
                "source": page["source"],
                "section": header_path or page["title"],
            })
        chunks.extend(text_splitter.split_documents(md_splits))

    return [c for c in chunks if len(c.page_content.strip()) >= min_chunk_len]


def prepare_chunks(
    url: str = DEFAULT_DOCS_URL,
    raw_path: str = DEFAULT_RAW_PATH,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    force_download: bool = False,
) -> list[Document]:
    raw_text = download_raw_docs(url=url, save_path=raw_path, force=force_download)
    pages = extract_langgraph_pages(raw_text)
    return chunk_documents(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def build_faiss_index(
    chunks: list[Document],
    embeddings: Embeddings,
    index_dir: str = DEFAULT_INDEX_DIR,
) -> FAISS:
    vectorstore = FAISS.from_documents(chunks, embeddings)
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(index_dir)
    return vectorstore


def load_faiss_index(
    embeddings: Embeddings,
    index_dir: str = DEFAULT_INDEX_DIR,
) -> FAISS:
    return FAISS.load_local(
        index_dir,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def get_or_build_vectorstore(
    embeddings: Embeddings,
    index_dir: str = DEFAULT_INDEX_DIR,
    force_rebuild: bool = False,
    **chunk_kwargs,
) -> FAISS:
    index_file = Path(index_dir) / "index.faiss"
    if not force_rebuild and index_file.exists():
        return load_faiss_index(embeddings, index_dir)
    chunks = prepare_chunks(**chunk_kwargs)
    return build_faiss_index(chunks, embeddings, index_dir)