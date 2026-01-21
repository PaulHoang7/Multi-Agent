import arxiv

def arxiv_search(topic: str, k: int = 5) -> str:
    topic = (topic or "").strip()
    if not topic:
        return "No topic provided."

    client = arxiv.Client(page_size=k, delay_seconds=0.0, num_retries=2)
    search = arxiv.Search(query=topic, max_results=k, sort_by=arxiv.SortCriterion.Relevance)

    lines = []
    for i, res in enumerate(client.results(search), start=1):
        title = res.title.strip().replace("\n", " ")
        year = res.published.year if res.published else "n/a"
        authors = ", ".join(a.name for a in res.authors[:4])
        lines.append(
            f"{i}. **{title}** ({year})  \n"
            f"   Authors: {authors}  \n"
            f"   PDF: {res.pdf_url}  \n"
            f"   arXiv: {res.entry_id}"
        )
    return "\n\n".join(lines) if lines else "No results found."
